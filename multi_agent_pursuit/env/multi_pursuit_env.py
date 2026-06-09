"""
多智能体协作追逃 / 围捕环境
================================

设计要点
--------
- N 个追击者 (pursuer) + 1 个逃逸者 (evader)。
- 每个 pursuer 各自维护一个独立的底层 AUV 仿真 (`VelocityCappedDirectThrustEnv`)
  + 共享同一个 v5 直接推力底层 NN 策略。
- 高层动作: 每个 agent 独立输出 2D 子目标位移 ∈ [-1, 1]^2。
- 障碍物地形复用单智能体训练时的 `obstacles` 列表 (`PursuitEnvRealAUVFixed.obstacles`)。
- pursuer-pursuer 之间使用软碰撞 (penalty)，不做物理阻挡 (避免运动锁死)。
- evader 仍使用单智能体里的 unicycle + 势场策略，但 "威胁源" 取所有 pursuer
  中最近的那一个 (或加权)，简单可靠。

观测
----
每个 agent 接收 ego-centric 观测 (固定维度，与 N 无关)：
    own (6)        : vp(2) + ap(2) + boundary_dist(1) + own/world_size 位置(1, 用归一化的 ‖p‖)
    rel_evader(6)  : rel_pos(2) + rel_vel(2) + dist(1) + cos_align(1)
    rel_team(K*5)  : K 个最近队友, 每个 (rel_pos(2)+rel_vel(2)+dist(1)); 不足补 0
    lidar(8)       : 8 方向射线
共 6 + 6 + 5K + 8 = 20 + 5K  (默认 K=2 → 30)

集中式 Critic 观测 (state) 在 step 中直接返回，包含全部 agent 的 own+rel_evader 拼接。

奖励 (团队共享 + 个体小项)
----
team:
  + r_catch * I[min_d < r_catch]                        捕获
  + w_dist * (mean(last_d) - mean(cur_d))               距离改善 (团队均值)
  + w_uniform * (1 - |Σ e^{j*angle_i}| / N)             角度均匀度 (圆周均匀=1)
  - w_collide_pp * num_pursuer_pursuer_collisions       内部碰撞
  - w_oob * I[any out_of_bounds]                        出界
  - c_t                                                  时间惩罚
agent_individual (小):
  - w_collide_obs * I[collision_i]                      自己撞墙
  + w_personal * (last_d_i - cur_d_i) (小系数)          个体距离改善

接口
----
reset()                            → obs (N, obs_dim_per_agent), state (state_dim,), info
step(actions: (N, 2))              → obs, state, rewards (N,), done (bool),
                                       info (dict, includes per-agent flags & sub_traj)

不做 RNN，不做注意力；K 个最近队友足够稳定。
"""

from __future__ import annotations

import math
import os
import sys
from itertools import permutations
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_fixed import PursuitEnvRealAUVFixed
from high_tabular.hrl_v3_real_auv_direct_thrust import (
    VelocityCappedDirectThrustEnv,
    load_v5_nn,
)


# ---------------------------------------------------------------------------- #
#                       单 pursuer 的"瘦"子环境                                  #
# ---------------------------------------------------------------------------- #

class _PursuerAgentSim:
    """一个 pursuer 的底层 AUV 仿真 + 子目标缓存。

    使用 `VelocityCappedDirectThrustEnv` 作为底层；高层每步给一个 2D 子目标，
    内部循环 `low_steps` 步直接推力 NN 控制，由 multi-agent env 主循环驱动。
    """

    def __init__(self,
                 v_max_pursuer: float = 0.65,
                 a_max_pursuer: float = 0.5,
                 subgoal_range: float = 0.7,
                 thrust_scale: float = 40.0,
                 fixed_z: float = 2.0,
                 seed: int = 42):
        self.subgoal_range = subgoal_range
        self.fixed_z = fixed_z
        self.auv_env = VelocityCappedDirectThrustEnv(
            v_max_pursuer=v_max_pursuer,
            a_max_pursuer=a_max_pursuer,
            target_distance_max=subgoal_range,
            target_distance_min=0.1,
            reach_threshold=0.05,
            max_episode_seconds=60.0,
            thrust_scale=thrust_scale,
            init_velocity_range=0.0,
            seed=seed,
        )
        self.auv_env.reset()
        self.prev_vp = None
        self.current_subgoal = np.zeros(2)

    # ---------- 状态访问 ---------- #
    @property
    def position(self) -> np.ndarray:
        eta = self.auv_env.inner.dynamics.eta
        return np.array([eta[0], eta[1]])

    def get_velocity(self) -> np.ndarray:
        nu = self.auv_env.inner.dynamics.nu
        eta = self.auv_env.inner.dynamics.eta
        psi = eta[5]
        vx = nu[0] * math.cos(psi) - nu[1] * math.sin(psi)
        vy = nu[0] * math.sin(psi) + nu[1] * math.cos(psi)
        return np.array([vx, vy])

    def get_acceleration(self, dt: float) -> np.ndarray:
        if self.prev_vp is None:
            return np.zeros(2)
        return (self.get_velocity() - self.prev_vp) / dt

    # ---------- 设置 ---------- #
    def teleport(self, p: np.ndarray, psi: float):
        eta = self.auv_env.inner.dynamics.eta
        eta[0], eta[1] = float(p[0]), float(p[1])
        eta[2] = self.auv_env.fixed_z
        eta[5] = float(psi)
        self.auv_env.inner.dynamics.nu[:] = 0.0
        self.prev_vp = None
        self.current_subgoal = p.copy()
        self.auv_env.inner.target_state = np.array([
            p[0], p[1], self.auv_env.fixed_z,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])

    def set_subgoal(self, sg: np.ndarray):
        self.current_subgoal = sg.copy()
        self.auv_env.inner.target_state = np.array([
            sg[0], sg[1], self.auv_env.fixed_z,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ])

    def close(self):
        self.auv_env.close()


# ---------------------------------------------------------------------------- #
#                       Multi-Agent 围捕环境                                     #
# ---------------------------------------------------------------------------- #

class MultiPursuitEnv:
    """N 个 pursuer + 1 个 evader 的协作围捕环境。

    单智能体 PursuitEnvRealAUVFixed 中的障碍物列表 / evader 策略 / 边界 / 碰撞解算
    全部复用：通过持有一个"协调实例" `coord` 完成。

    每个 pursuer 有独立的 `_PursuerAgentSim`，但共享同一个 v5 NN 与同一个 evader。
    """

    OBS_DIM_OWN = 6
    OBS_DIM_REL_E = 8   # +2: formation guidance (cos/sin of angle error to desired sector)
    OBS_DIM_TEAM_PER = 5
    OBS_DIM_LIDAR = 8

    def __init__(
        self,
        nn_policy,
        device,
        n_pursuers: int = 3,
        team_obs_k: int = 2,                 # 观测中保留 K 个最近队友
        world_size: float = 30.0,
        catch_radius: float = 1.0,
        max_steps: int = 6000,
        subgoal_range: float = 0.7,
        low_steps: int = 50,
        seed: int = 42,
        evader_mode: str = "medium",
        thrust_scale: float = 40.0,
        v_max_pursuer: float = 0.65,
        a_max_pursuer: float = 0.5,
        v_max_evader: float = 0.85,
        a_max_evader: float = 0.25,
        # ---- 奖励权重 ----
        r_catch: float = 200.0,
        w_dist: float = 5.0,
        w_uniform: float = 0.5,    # 降低：formation reward 已提供分布激励
        w_compact: float = 0.5,
        w_collide_pp: float = 5.0,
        w_collide_obs: float = 2.0,
        w_oob: float = 100.0,
        w_personal: float = 1.0,
        w_formation: float = 2.0,  # 形成奖励权重 (Zhang 2022 风格)
        r_encircle: float = 2.5,   # 期望包围半径 (m)
        c_time: float = 0.2,
        pursuer_pursuer_collision_radius: float = 1.5,
        # ---- 初始化条件 ----
        init_evader_min_dist: float = 5.0,
        init_pursuer_pair_min_dist: float = 3.0,
    ):
        self.nn_policy = nn_policy
        self.device = device
        self.N = int(n_pursuers)
        self.K = max(0, min(int(team_obs_k), self.N - 1))
        self.world_size = world_size
        self.half = world_size / 2.0
        self.catch_radius = catch_radius
        self.max_steps = max_steps
        self.subgoal_range = subgoal_range
        self.low_steps = low_steps
        self.evader_mode = evader_mode

        self.r_catch = r_catch
        self.w_dist = w_dist
        self.w_uniform = w_uniform
        self.w_compact = w_compact
        self.w_collide_pp = w_collide_pp
        self.w_collide_obs = w_collide_obs
        self.w_oob = w_oob
        self.w_personal = w_personal
        self.w_formation = w_formation
        self.r_encircle = r_encircle
        self.c_time = c_time
        # 每个 agent 对应的期望扇区角度（在 reset 中计算并用匈牙利法分配）
        self.desired_angles: List[float] = [2 * math.pi * i / max(self.N, 1) for i in range(self.N)]
        self.pp_radius = pursuer_pursuer_collision_radius

        self.init_evader_min_dist = init_evader_min_dist
        self.init_pursuer_pair_min_dist = init_pursuer_pair_min_dist

        self.rng = np.random.default_rng(seed)

        # ---- 协调实例: 用于复用障碍物 / evader 动力学 / 碰撞解算 ----
        # 不直接使用其 auv_env (会与 N=0 时不一致)，仅借用其 obstacles / e / step_evader / _high_obs 的工具方法
        self.coord = PursuitEnvRealAUVFixed(
            nn_policy=nn_policy, device=device,
            world_size=world_size, catch_radius=catch_radius,
            max_steps=max_steps, subgoal_range=subgoal_range,
            low_steps=low_steps, seed=seed, evader_mode=evader_mode,
        )
        # 覆盖 evader 运动学
        self.coord.v_max_e = v_max_evader
        self.coord.a_max_e = a_max_evader

        # ---- N 个独立 pursuer 仿真 ----
        self.agents: List[_PursuerAgentSim] = [
            _PursuerAgentSim(
                v_max_pursuer=v_max_pursuer,
                a_max_pursuer=a_max_pursuer,
                subgoal_range=subgoal_range,
                thrust_scale=thrust_scale,
                fixed_z=2.0,
                seed=seed + i,
            )
            for i in range(self.N)
        ]

        # 共享的 evader 状态从 coord 中维持: self.coord.e / ve / ae / psi_e / speed_e
        self.t = 0
        self.last_team_dist = 0.0
        self.last_per_agent_dist = np.zeros(self.N)

        # 维度
        self.obs_dim_per_agent = (
            self.OBS_DIM_OWN + self.OBS_DIM_REL_E
            + self.OBS_DIM_TEAM_PER * self.K + self.OBS_DIM_LIDAR
        )
        # 全局状态（CTDE critic 用）：拼所有 agent 的 own + rel_evader (12 each)
        self.state_dim = self.N * (self.OBS_DIM_OWN + self.OBS_DIM_REL_E)

    # ------------------------------------------------------------------ #
    #                       通用工具：复用 coord 的方法                     #
    # ------------------------------------------------------------------ #

    def _in_obstacle(self, p):
        return self.coord._in_obstacle(p)

    def _resolve_collisions(self, p_old, p_new, v):
        return self.coord._resolve_collisions(p_old, p_new, v)

    def _ray_free_dist(self, p, direction, max_dist):
        return self.coord._ray_free_dist(p, direction, max_dist)

    # ------------------------------------------------------------------ #
    #                           Reset                                     #
    # ------------------------------------------------------------------ #

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0

        # ---- 初始化 evader ----
        for _ in range(500):
            e = self.rng.uniform(-self.half + 2, self.half - 2, 2)
            if not self._in_obstacle(e):
                break

        # ---- 初始化 pursuers (相互距离够远 + 不在障碍内 + 离 evader 够远) ----
        positions: List[np.ndarray] = []
        for _ in range(self.N):
            for _trial in range(500):
                p = self.rng.uniform(-self.half + 2, self.half - 2, 2)
                if self._in_obstacle(p):
                    continue
                if np.linalg.norm(p - e) < self.init_evader_min_dist:
                    continue
                if any(np.linalg.norm(p - q) < self.init_pursuer_pair_min_dist for q in positions):
                    continue
                positions.append(p)
                break
            else:
                # fallback: 随便给一个
                positions.append(self.rng.uniform(-self.half + 2, self.half - 2, 2))

        # 重置 coord 的 auv_env，使 dynamics.eta/nu 可用 (用作 evader 策略读取 pursuer 位置的 ref)
        self.coord.auv_env.reset()
        # 同步 coord 的 evader 状态
        flee_dir = e - positions[0]
        self.coord.e = e.copy()
        self.coord.ve = np.zeros(2)
        self.coord.ae = np.zeros(2)
        self.coord.psi_e = math.atan2(flee_dir[1], flee_dir[0])
        self.coord.speed_e = 0.0
        self.coord._cached_command = None
        self.coord._command_age = 0
        self.coord.evader_collision_hits = 0
        self.coord.prev_ve = np.zeros(2)

        # 同步 coord.auv_env 的位置 (因为 _step_evader 用到 eta[:2] 作为 pursuer ref)
        # 这里用第一个 pursuer 的位置。注意 evader 实际策略响应的是 "最近的 pursuer"，
        # 我们将在 step 中替换 _step_evader 调用前重写 coord.auv_env eta 为 "最近 pursuer 位置"。

        # ---- Teleport 各 pursuer ----
        for i, agent in enumerate(self.agents):
            psi_i = math.atan2(e[1] - positions[i][1], e[0] - positions[i][0])
            agent.teleport(positions[i], psi_i)

        # 距离记录
        dists = np.array([np.linalg.norm(positions[i] - e) for i in range(self.N)])
        self.last_team_dist = float(dists.mean())
        self.last_per_agent_dist = dists.copy()

        # ---- 分配期望角度 (Zhang 2022: 最优匈牙利指派，最小化初始角误差) ----
        # 带随机旋转偏移保证对称性破坏
        angle_offset = float(self.rng.uniform(0.0, 2 * math.pi))
        slot_angles = [2 * math.pi * k / self.N + angle_offset for k in range(self.N)]
        init_angles = [math.atan2(positions[i][1] - e[1], positions[i][0] - e[0])
                       for i in range(self.N)]
        # 穷举最优指派 (N≤6 时足够快)
        best_cost = float("inf")
        best_perm = list(range(self.N))
        for perm in permutations(range(self.N)):
            cost = sum(
                abs(math.atan2(math.sin(init_angles[i] - slot_angles[perm[i]]),
                               math.cos(init_angles[i] - slot_angles[perm[i]])))
                for i in range(self.N)
            )
            if cost < best_cost:
                best_cost = cost
                best_perm = list(perm)
        self.desired_angles = [slot_angles[best_perm[i]] for i in range(self.N)]

        return self._build_obs()

    # ------------------------------------------------------------------ #
    #                       Observation builder                           #
    # ------------------------------------------------------------------ #

    def _own_feat(self, agent: _PursuerAgentSim) -> np.ndarray:
        p = agent.position
        vp = agent.get_velocity()
        ap = agent.get_acceleration(self.coord.dt_evader)
        boundary_dists = [
            p[0] + self.half, self.half - p[0],
            p[1] + self.half, self.half - p[1],
        ]
        boundary_dist = min(boundary_dists) / self.half
        v_max_e = self.coord.v_max_e
        a_max_e = self.coord.a_max_e
        return np.array([
            vp[0] / v_max_e, vp[1] / v_max_e,
            ap[0] / a_max_e, ap[1] / a_max_e,
            boundary_dist,
            np.linalg.norm(p) / self.world_size,
        ], dtype=np.float32)

    def _rel_evader_feat(self, agent: _PursuerAgentSim, agent_idx: int) -> np.ndarray:
        p = agent.position
        e = self.coord.e
        rel = e - p
        ve = self.coord.ve
        vp = agent.get_velocity()
        rel_v = ve - vp
        d = np.linalg.norm(rel)
        rel_norm = rel / max(d, 1e-6)
        vp_n = vp / max(np.linalg.norm(vp), 1e-6)
        cos_align = float(np.dot(vp_n, rel_norm))
        v_max_e = self.coord.v_max_e

        # ---- formation guidance (Zhang 2022): 当前 bearing vs 期望扇区角 ----
        # rel_from_evader = p - e: 从 evader 到 pursuer 的向量
        rel_from_e = p - e
        bearing = math.atan2(rel_from_e[1], rel_from_e[0])
        phi_star = self.desired_angles[agent_idx]
        angle_err = math.atan2(math.sin(bearing - phi_star), math.cos(bearing - phi_star))
        form_cos = math.cos(angle_err)   # 1=在期望扇区; -1=在对面
        form_sin = math.sin(angle_err)   # 偏差方向 (顺/逆时针)

        return np.array([
            rel[0] / self.world_size, rel[1] / self.world_size,
            rel_v[0] / v_max_e, rel_v[1] / v_max_e,
            d / self.world_size,
            cos_align,
            form_cos,   # 新增: 与期望扇区的角度余弦
            form_sin,   # 新增: 与期望扇区的角度正弦
        ], dtype=np.float32)

    def _team_feat(self, idx: int) -> np.ndarray:
        if self.K == 0:
            return np.zeros(0, dtype=np.float32)
        me = self.agents[idx]
        p_me = me.position
        v_me = me.get_velocity()
        # 收集所有其他 agent 的相对量
        infos = []
        for j, ag in enumerate(self.agents):
            if j == idx:
                continue
            p_j = ag.position
            v_j = ag.get_velocity()
            rel = p_j - p_me
            rel_v = v_j - v_me
            d = float(np.linalg.norm(rel))
            infos.append((d, rel, rel_v))
        infos.sort(key=lambda x: x[0])
        v_max_e = self.coord.v_max_e
        feat = []
        for k in range(self.K):
            if k < len(infos):
                d, rel, rel_v = infos[k]
                feat.extend([
                    rel[0] / self.world_size, rel[1] / self.world_size,
                    rel_v[0] / v_max_e, rel_v[1] / v_max_e,
                    d / self.world_size,
                ])
            else:
                feat.extend([0.0] * self.OBS_DIM_TEAM_PER)
        return np.array(feat, dtype=np.float32)

    def _lidar_feat(self, agent: _PursuerAgentSim) -> np.ndarray:
        p = agent.position
        ray_range = 8.0
        rays = np.zeros(self.OBS_DIM_LIDAR, dtype=np.float32)
        for i in range(self.OBS_DIM_LIDAR):
            ang = i * (2 * math.pi / self.OBS_DIM_LIDAR)
            d = np.array([math.cos(ang), math.sin(ang)])
            rays[i] = self._ray_free_dist(p, d, ray_range) / ray_range
        return rays

    def _build_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        obs = np.zeros((self.N, self.obs_dim_per_agent), dtype=np.float32)
        own_re_blocks = []
        for i, ag in enumerate(self.agents):
            own = self._own_feat(ag)
            re = self._rel_evader_feat(ag, i)          # 传入 agent idx
            team = self._team_feat(i)
            lidar = self._lidar_feat(ag)
            obs[i] = np.concatenate([own, re, team, lidar])
            own_re_blocks.append(np.concatenate([own, re]))
        state = np.concatenate(own_re_blocks).astype(np.float32)
        return obs, state

    # ------------------------------------------------------------------ #
    #                              Step                                   #
    # ------------------------------------------------------------------ #

    def step(self, actions: np.ndarray):
        """actions: (N, 2) ∈ [-1, 1]^2"""
        actions = np.asarray(actions, dtype=np.float32).reshape(self.N, 2)
        actions = np.clip(actions, -1.0, 1.0)
        self.t += 1

        # 1. 设定每个 agent 的子目标
        positions_before = []
        for i, ag in enumerate(self.agents):
            p = ag.position
            positions_before.append(p.copy())
            sg = p + actions[i] * self.subgoal_range
            sg = np.clip(sg, -self.half + 0.5, self.half - 0.5)
            ag.set_subgoal(sg)
            ag.prev_vp = ag.get_velocity()

        # 距离记录 (开始)
        e0 = self.coord.e.copy()
        init_dists = np.array([np.linalg.norm(positions_before[i] - e0) for i in range(self.N)])

        # 2. low_steps 步底层循环
        captured = False
        out_of_bounds_any = False
        per_agent_collision = np.zeros(self.N, dtype=bool)
        per_agent_oob = np.zeros(self.N, dtype=bool)
        pp_collision_events = 0
        sub_traj_p = [[] for _ in range(self.N)]
        sub_traj_e: List[np.ndarray] = []
        sub_vp = [[] for _ in range(self.N)]

        for _ in range(self.low_steps):
            # ---- 每个 pursuer 走一个底层 step ----
            for i, ag in enumerate(self.agents):
                if per_agent_oob[i]:
                    continue
                low_obs = ag.auv_env._get_observation()
                low_obs_t = torch.tensor(low_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    low_action = self.nn_policy(low_obs_t).cpu().numpy().flatten()
                p_before = ag.position.copy()
                ag.auv_env.step(low_action)
                eta = ag.auv_env.inner.dynamics.eta
                p_after = np.array([eta[0], eta[1]])
                nu = ag.auv_env.inner.dynamics.nu
                psi = eta[5]
                vp_world = np.array([
                    nu[0]*math.cos(psi) - nu[1]*math.sin(psi),
                    nu[0]*math.sin(psi) + nu[1]*math.cos(psi),
                ])
                p_resolved, vp_resolved = self._resolve_collisions(p_before, p_after, vp_world)
                if not np.allclose(p_after, p_resolved):
                    eta[0], eta[1] = p_resolved[0], p_resolved[1]
                    nu[0] = vp_resolved[0]*math.cos(psi) + vp_resolved[1]*math.sin(psi)
                    nu[1] = -vp_resolved[0]*math.sin(psi) + vp_resolved[1]*math.cos(psi)
                    per_agent_collision[i] = True

            # ---- pursuer-pursuer 软碰撞计数 ----
            for i in range(self.N):
                pi = self.agents[i].position
                for j in range(i + 1, self.N):
                    pj = self.agents[j].position
                    if np.linalg.norm(pi - pj) < self.pp_radius:
                        pp_collision_events += 1

            # ---- 驱动 evader (用最近 pursuer 作为 ref，写入 coord.auv_env.eta) ----
            positions_now = np.array([ag.position for ag in self.agents])
            d_to_each = np.linalg.norm(positions_now - self.coord.e[None, :], axis=1)
            nearest_idx = int(np.argmin(d_to_each))
            ref_eta = self.coord.auv_env.inner.dynamics.eta
            ref_eta[0] = positions_now[nearest_idx][0]
            ref_eta[1] = positions_now[nearest_idx][1]
            self.coord._step_evader(num_steps=1)

            # 子轨迹记录
            for i, ag in enumerate(self.agents):
                sub_traj_p[i].append(ag.position.copy())
                sub_vp[i].append(ag.get_velocity().copy())
            sub_traj_e.append(self.coord.e.copy())

            # 捕获 / 出界判定
            for i, ag in enumerate(self.agents):
                p_i = ag.position
                if abs(p_i[0]) > self.half or abs(p_i[1]) > self.half:
                    per_agent_oob[i] = True
                    out_of_bounds_any = True
                if np.linalg.norm(p_i - self.coord.e) < self.catch_radius:
                    captured = True
            if captured:
                break

        # 3. 奖励
        positions_after = np.array([ag.position for ag in self.agents])
        e_now = self.coord.e
        cur_dists = np.linalg.norm(positions_after - e_now[None, :], axis=1)

        team_reward, info_rew = self._compute_team_reward(
            captured=captured,
            out_of_bounds_any=out_of_bounds_any,
            init_dists=init_dists,
            cur_dists=cur_dists,
            positions_after=positions_after,
            e_now=e_now,
            pp_collision_events=pp_collision_events,
        )

        # 个体奖励 = 共享 + 个体修正 + 形成奖励 (Zhang 2022)
        per_agent_personal = self.w_personal * (init_dists - cur_dists)
        per_agent_obs_pen = -self.w_collide_obs * per_agent_collision.astype(np.float32)
        per_agent_formation = np.array([
            self._formation_reward_i(i, positions_after, e_now)
            for i in range(self.N)
        ], dtype=np.float32)
        rewards = (team_reward + per_agent_personal + per_agent_obs_pen
                   + self.w_formation * per_agent_formation).astype(np.float32)

        # 4. 终止
        max_high = self.max_steps // self.low_steps
        done = bool(captured or out_of_bounds_any or self.t >= max_high)

        # 更新缓存
        self.last_team_dist = float(cur_dists.mean())
        self.last_per_agent_dist = cur_dists.copy()

        obs, state = self._build_obs()

        info: Dict[str, Any] = {
            "captured": captured,
            "out_of_bounds_any": out_of_bounds_any,
            "per_agent_collision": per_agent_collision.tolist(),
            "per_agent_oob": per_agent_oob.tolist(),
            "pp_collision_events": pp_collision_events,
            "min_dist": float(cur_dists.min()),
            "mean_dist": float(cur_dists.mean()),
            "uniformity": info_rew["uniformity"],
            "team_reward": float(team_reward),
            "sub_traj_p": sub_traj_p,
            "sub_traj_e": sub_traj_e,
            "sub_vp": sub_vp,
            "subgoals": [ag.current_subgoal.copy() for ag in self.agents],
            "steps": self.t,
        }
        return obs, state, rewards, done, info

    # ------------------------------------------------------------------ #
    #                          Reward                                     #
    # ------------------------------------------------------------------ #

    def _formation_reward_i(self, agent_idx: int, positions_after: np.ndarray,
                             e_now: np.ndarray) -> float:
        """Per-agent 形成奖励 (Zhang 2022 风格).

        奖励 agent i 处于其期望扇区方向 (角度奖励) + 靠近期望包围半径 (半径奖励)。
        每步返回 ∈ [-0.2, 1.0]，鼓励 N 个 agent 均匀分布在 evader 周围。
        """
        p_i = positions_after[agent_idx]
        rel = p_i - e_now   # 从 evader → pursuer 的向量
        d_i = float(np.linalg.norm(rel))
        bearing = math.atan2(rel[1], rel[0])
        phi_star = self.desired_angles[agent_idx]

        # 角度奖励: ∈ [0, 1]，在期望扇区时最大
        angle_err = abs(math.atan2(math.sin(bearing - phi_star),
                                   math.cos(bearing - phi_star)))
        r_angle = 1.0 - angle_err / math.pi

        # 半径奖励: Gaussian，在 r_encircle 处峰值，σ=r_encircle*0.4
        sigma = self.r_encircle * 0.4
        r_radius = math.exp(-0.5 * ((d_i - self.r_encircle) / sigma) ** 2)

        # 综合: 角度占主导 (鼓励分布), 半径辅助 (鼓励靠近包围圈)
        return 0.6 * r_angle + 0.4 * r_radius

    def _compute_team_reward(self, captured, out_of_bounds_any,
                             init_dists, cur_dists,
                             positions_after, e_now, pp_collision_events):
        info: Dict[str, float] = {}
        # 终止奖励
        if captured:
            time_bonus = max(0.0, (self.max_steps // self.low_steps - self.t) /
                             max(1.0, self.max_steps // self.low_steps))
            r = self.r_catch + 0.3 * self.r_catch * time_bonus
            info["uniformity"] = self._uniformity(positions_after, e_now)
            return float(r), info
        if out_of_bounds_any:
            info["uniformity"] = self._uniformity(positions_after, e_now)
            return float(-self.w_oob), info

        # 距离改善 (团队均值)
        d_imp = float(init_dists.mean() - cur_dists.mean())
        r = self.w_dist * d_imp

        # 角度均匀度 (圆周分布)
        u = self._uniformity(positions_after, e_now)
        info["uniformity"] = u
        # 仅在距离比较接近时鼓励包围 (远距离时 uniformity 没意义)
        max_d = float(cur_dists.max())
        proximity_gate = math.exp(-max(max_d - self.catch_radius * 5, 0.0) / 5.0)
        r += self.w_uniform * u * proximity_gate

        # 包围紧致度: 期望所有 agent 都在 evader 附近
        compactness = -float((cur_dists.mean() + cur_dists.max()) / 2.0) / self.world_size
        r += self.w_compact * compactness

        # 内部碰撞 / 时间
        r -= self.w_collide_pp * pp_collision_events
        r -= self.c_time

        return float(r), info

    @staticmethod
    def _uniformity(positions: np.ndarray, e: np.ndarray) -> float:
        """所有 pursuer 围绕 evader 的方位角均匀度 ∈ [0, 1]，1 = 完全均匀。"""
        rel = positions - e[None, :]
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        z = np.exp(1j * ang).mean()
        return float(1.0 - abs(z))  # |z|=0 均匀 → uniformity=1

    # ------------------------------------------------------------------ #
    def close(self):
        for ag in self.agents:
            ag.close()
        self.coord.auv_env.close()
