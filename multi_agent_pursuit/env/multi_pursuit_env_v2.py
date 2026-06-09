"""
多智能体围捕环境 v2 — 基于 Gou 2025 (MRA-RLEC) 重新建模
==========================================================

核心变化 (vs v1):
1. 成功条件 = Definition 2 同时满足: 所有 pursuer 与 evader 距离 ≈ dc，
   且相邻 pursuer 夹角误差 < Δα (课程线性衰减)
2. 奖励 = GERD: Rstep (Rf+Rd+Rl) / Rlocal (+5) / Rglobal (+10)，见 eq.(15-18)
3. evader 响应所有 pursuer 的加权压力，而非只响应最近的
4. desired_angles 每步跟随 evader 位置更新（不再在 reset 时固定）
5. subgoal_range 缩小到 0.3m（匹配 low_steps=10 的实际行程）
6. 课程参数: dc, delta_alpha_start/end, delta_d_start/end 通过 update_curriculum() 外部驱动

观测 (per-agent, 不含 formation_guidance):
    own        (6) : vp(2) + ap(2) + boundary_dist(1) + norm_pos(1)
    rel_evader (6) : rel_pos(2) + rel_vel(2) + dist_norm(1) + cos_align(1)
    rel_team   (K*5): 最近 K 队友 rel_pos(2)+rel_vel(2)+dist(1)
    lidar      (8) : 8 方向射线

obs_dim = 6 + 6 + 5K + 8 = 20 + 5K  (K=2 → 30)
state_dim = N * (6 + 6)              (CTDE critic 用)
"""

from __future__ import annotations

import math
import os
import sys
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
#                       单 pursuer 的底层 AUV 仿真                               #
# ---------------------------------------------------------------------------- #

class _PursuerAgentSim:
    """包装 VelocityCappedDirectThrustEnv，对外只暴露位置/速度/子目标接口。"""

    def __init__(
        self,
        v_max_pursuer: float = 0.65,
        a_max_pursuer: float = 0.5,
        subgoal_range: float = 0.3,
        thrust_scale: float = 40.0,
        fixed_z: float = 2.0,
        seed: int = 42,
    ):
        self.subgoal_range = subgoal_range
        self.fixed_z = fixed_z
        # target_distance_max 必须 > 0.5 (底层 env 采样约束)，subgoal_range 可以更小
        td_max = max(subgoal_range, 0.6)
        self.auv_env = VelocityCappedDirectThrustEnv(
            v_max_pursuer=v_max_pursuer,
            a_max_pursuer=a_max_pursuer,
            target_distance_max=td_max,
            target_distance_min=0.1,
            reach_threshold=0.05,
            max_episode_seconds=60.0,
            thrust_scale=thrust_scale,
            init_velocity_range=0.0,
            seed=seed,
        )
        self.auv_env.reset()
        self.prev_vp: Optional[np.ndarray] = None
        self.current_subgoal = np.zeros(2)

    # ---- 状态访问 ----

    @property
    def position(self) -> np.ndarray:
        eta = self.auv_env.inner.dynamics.eta
        return np.array([eta[0], eta[1]], dtype=np.float64)

    def get_velocity(self) -> np.ndarray:
        nu = self.auv_env.inner.dynamics.nu
        eta = self.auv_env.inner.dynamics.eta
        psi = eta[5]
        vx = nu[0] * math.cos(psi) - nu[1] * math.sin(psi)
        vy = nu[0] * math.sin(psi) + nu[1] * math.cos(psi)
        return np.array([vx, vy], dtype=np.float64)

    def get_acceleration(self, dt: float) -> np.ndarray:
        if self.prev_vp is None:
            return np.zeros(2)
        return (self.get_velocity() - self.prev_vp) / max(dt, 1e-6)

    # ---- 设置 ----

    def teleport(self, p: np.ndarray, psi: float):
        eta = self.auv_env.inner.dynamics.eta
        eta[0], eta[1] = float(p[0]), float(p[1])
        eta[2] = self.fixed_z
        eta[5] = float(psi)
        self.auv_env.inner.dynamics.nu[:] = 0.0
        self.prev_vp = None
        self.current_subgoal = p.copy()
        self.auv_env.inner.target_state = np.array([
            p[0], p[1], self.fixed_z,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])

    def set_subgoal(self, sg: np.ndarray):
        self.current_subgoal = sg.copy()
        self.auv_env.inner.target_state = np.array([
            sg[0], sg[1], self.fixed_z,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])

    def close(self):
        self.auv_env.close()


# ---------------------------------------------------------------------------- #
#                       MultiPursuitEnvV2 — 主环境类                            #
# ---------------------------------------------------------------------------- #

class MultiPursuitEnvV2:
    """N 个 pursuer + 1 个 evader 的协作围捕 (GERD 奖励 + Definition-2 成功条件)。"""

    OBS_DIM_OWN       = 6
    OBS_DIM_REL_E     = 6
    OBS_DIM_TEAM_PER  = 5
    OBS_DIM_LIDAR     = 8

    # GERD 固定奖励常数 (Gou 2025 eq.18 推荐值)
    R_LOCAL  = 5.0
    R_GLOBAL = 10.0
    R_COLL   = -3.0    # 碰撞惩罚

    def __init__(
        self,
        nn_policy,
        device,
        n_pursuers: int = 3,
        team_obs_k: int = 2,
        world_size: float = 30.0,
        max_steps: int = 3000,
        subgoal_range: float = 0.3,
        low_steps: int = 10,
        seed: int = 42,
        evader_mode: str = "medium",
        thrust_scale: float = 40.0,
        v_max_pursuer: float = 0.65,
        a_max_pursuer: float = 0.5,
        v_max_evader: float = 0.72,
        a_max_evader: float = 0.15,
        # ---- 围捕参数 (课程出发点) ----
        dc: float = 3.0,           # 目标包围半径 (m)
        delta_alpha_start: float = 1.2,   # 角度容限起始 (rad)
        delta_alpha_end: float   = 0.4,   # 角度容限终止
        delta_d_start: float = 2.0,       # 距离容限起始 (m)
        delta_d_end: float   = 0.8,       # 距离容限终止
        # ---- Rstep 奖励系数 (eq.18) ----
        w1: float = 1.0,   # 形成奖励 Rf 权重
        w2: float = 1.0,   # 距离奖励 Rd 权重
        w3: float = 1.0,   # 碰撞惩罚 Rl 权重
        w_angle: float = 1.0,  # per-agent 角度进度奖励权重
        k1: float = 0.5,   # Rf 衰减系数
        k2: float = 0.3,   # Rd 衰减系数
        c_time: float = 0.05,             # 时间步惩罚
        pp_collision_radius: float = 1.5,
        w_oob: float = 20.0,
        # ---- init ----
        init_evader_min_dist: float = 5.0,
        init_pursuer_pair_min_dist: float = 3.0,
    ):
        self.nn_policy = nn_policy
        self.device    = device
        self.N         = int(n_pursuers)
        self.K         = max(0, min(int(team_obs_k), self.N - 1))
        self.world_size = world_size
        self.half       = world_size / 2.0
        self.max_steps  = max_steps
        self.subgoal_range = subgoal_range
        self.low_steps  = low_steps
        self.evader_mode = evader_mode

        self.dc = dc
        # 课程当前值 (由外部 update_curriculum 驱动)
        self.delta_alpha = delta_alpha_start
        self.delta_d     = delta_d_start
        self._da_start, self._da_end = delta_alpha_start, delta_alpha_end
        self._dd_start, self._dd_end = delta_d_start, delta_d_end

        self.w1, self.w2, self.w3 = w1, w2, w3
        self.w_angle              = w_angle
        self.k1, self.k2          = k1, k2
        self.c_time     = c_time
        self.pp_radius  = pp_collision_radius
        self.w_oob      = w_oob
        self.init_evader_min_dist      = init_evader_min_dist
        self.init_pursuer_pair_min_dist = init_pursuer_pair_min_dist

        self.rng = np.random.default_rng(seed)

        # ---- coord: 复用单智能体 env 的障碍物/evader/碰撞工具 ----
        # coord 只用于障碍物/evader/碰撞 API，subgoal_range 固定 0.7 避免底层 env 采样越界
        self.coord = PursuitEnvRealAUVFixed(
            nn_policy=nn_policy, device=device,
            world_size=world_size, max_steps=max_steps,
            subgoal_range=0.7, low_steps=low_steps,
            seed=seed, evader_mode=evader_mode,
        )
        self.coord.v_max_e = v_max_evader
        self.coord.a_max_e = a_max_evader

        # ---- N 个独立 pursuer ----
        self.agents: List[_PursuerAgentSim] = [
            _PursuerAgentSim(
                v_max_pursuer=v_max_pursuer,
                a_max_pursuer=a_max_pursuer,
                subgoal_range=subgoal_range,
                thrust_scale=thrust_scale,
                seed=seed + i,
            )
            for i in range(self.N)
        ]

        # finished[i]=True: agent i 已满足 Definition-2，等待其余人
        self.finished = np.zeros(self.N, dtype=bool)

        self.t = 0
        self.last_per_agent_dist = np.zeros(self.N)

        # 维度
        self.obs_dim_per_agent = (
            self.OBS_DIM_OWN + self.OBS_DIM_REL_E
            + self.OBS_DIM_TEAM_PER * self.K + self.OBS_DIM_LIDAR
        )
        self.state_dim = self.N * (self.OBS_DIM_OWN + self.OBS_DIM_REL_E)

    # ------------------------------------------------------------------ #
    #                       课程更新（外部调用）                             #
    # ------------------------------------------------------------------ #

    def update_curriculum(self, progress: float):
        """progress ∈ [0, 1]: 训练进度，线性插值角度/距离容限。"""
        p = float(np.clip(progress, 0.0, 1.0))
        self.delta_alpha = self._da_start - (_da := self._da_start - self._da_end) * p
        self.delta_d     = self._dd_start - (_dd := self._dd_start - self._dd_end) * p

    # ------------------------------------------------------------------ #
    #                       工具：复用 coord 的方法                         #
    # ------------------------------------------------------------------ #

    def _in_obstacle(self, p): return self.coord._in_obstacle(p)
    def _resolve_collisions(self, p_old, p_new, v): return self.coord._resolve_collisions(p_old, p_new, v)
    def _ray_free_dist(self, p, d, max_d): return self.coord._ray_free_dist(p, d, max_d)

    # ------------------------------------------------------------------ #
    #                       Definition-2 检查                             #
    # ------------------------------------------------------------------ #

    def _angular_gap_errors(self, positions: np.ndarray, e: np.ndarray) -> np.ndarray:
        """Per-agent 角度间距误差: |左邻间距 - 2π/N| + |右邻间距 - 2π/N|。
        值域 [0, ~4π/N]。0 = 完美均匀分布。
        """
        N = self.N
        alphas = np.array([
            math.atan2(positions[k][1] - e[1], positions[k][0] - e[0])
            for k in range(N)
        ])
        order = np.argsort(alphas)
        ideal_gap = 2.0 * math.pi / N
        errors = np.zeros(N, dtype=np.float32)
        for rank in range(N):
            i      = order[rank]
            left_i  = order[(rank - 1) % N]
            right_i = order[(rank + 1) % N]
            left_gap  = (alphas[i] - alphas[left_i]) % (2.0 * math.pi)
            right_gap = (alphas[right_i] - alphas[i]) % (2.0 * math.pi)
            errors[i] = abs(left_gap - ideal_gap) + abs(right_gap - ideal_gap)
        return errors

    def _check_encirclement_i(self, i: int, positions: np.ndarray, e: np.ndarray) -> bool:
        """检查 pursuer i 是否满足 Definition-2 的局部条件。

        条件:
          1. |di,T - dc| < delta_d
          2. 与左/右邻居的夹角误差 < delta_alpha  (αexp = 2π/N)
        邻居按角度排序确定。
        """
        N = self.N
        # 距离条件
        d_i = np.linalg.norm(positions[i] - e)
        if abs(d_i - self.dc) >= self.delta_d:
            return False

        # 角度条件: 按每个 pursuer 相对 evader 的方位角排序
        alphas = np.array([
            math.atan2(positions[k][1] - e[1], positions[k][0] - e[0])
            for k in range(N)
        ])
        order = np.argsort(alphas)  # sorted indices by angle
        pos_in_order = list(order)
        my_rank = int(np.where(order == i)[0][0])

        left_rank  = (my_rank - 1) % N
        right_rank = (my_rank + 1) % N
        left_idx   = pos_in_order[left_rank]
        right_idx  = pos_in_order[right_rank]

        alpha_exp = 2.0 * math.pi / N

        # 夹角误差 (两侧)
        for nb_idx in (left_idx, right_idx):
            da = alphas[i] - alphas[nb_idx]
            # 归一化到 [-π, π]
            da = math.atan2(math.sin(da), math.cos(da))
            err = abs(abs(da) - alpha_exp)
            if err >= self.delta_alpha:
                return False

        return True

    def _check_global_encirclement(self, positions: np.ndarray, e: np.ndarray) -> bool:
        """全体 pursuer 同时满足 Definition-2。"""
        return all(self._check_encirclement_i(i, positions, e) for i in range(self.N))

    # ------------------------------------------------------------------ #
    #                           Reset                                     #
    # ------------------------------------------------------------------ #

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        self.finished[:] = False

        # evader 位置
        for _ in range(500):
            e = self.rng.uniform(-self.half + 2, self.half - 2, 2)
            if not self._in_obstacle(e):
                break

        # pursuer 位置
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
                positions.append(self.rng.uniform(-self.half + 2, self.half - 2, 2))

        # 重置 coord evader 状态
        self.coord.auv_env.reset()
        flee_dir = e - positions[0] if positions else np.array([1.0, 0.0])
        self.coord.e = e.copy()
        self.coord.ve = np.zeros(2)
        self.coord.ae = np.zeros(2)
        self.coord.psi_e = math.atan2(flee_dir[1], flee_dir[0])
        self.coord.speed_e = 0.0
        self.coord._cached_command = None
        self.coord._command_age = 0
        self.coord.evader_collision_hits = 0
        self.coord.prev_ve = np.zeros(2)

        # teleport pursuers
        for i, agent in enumerate(self.agents):
            psi_i = math.atan2(e[1] - positions[i][1], e[0] - positions[i][0])
            agent.teleport(positions[i], psi_i)

        dists = np.array([np.linalg.norm(positions[i] - e) for i in range(self.N)])
        self.last_per_agent_dist = dists.copy()

        return self._build_obs()

    # ------------------------------------------------------------------ #
    #                        Observation builder                          #
    # ------------------------------------------------------------------ #

    def _own_feat(self, agent: _PursuerAgentSim) -> np.ndarray:
        p  = agent.position
        vp = agent.get_velocity()
        ap = agent.get_acceleration(self.coord.dt_evader)
        bd = min(
            p[0] + self.half, self.half - p[0],
            p[1] + self.half, self.half - p[1],
        ) / self.half
        vref = self.coord.v_max_e
        aref = self.coord.a_max_e
        return np.array([
            vp[0] / vref, vp[1] / vref,
            ap[0] / aref, ap[1] / aref,
            bd,
            np.linalg.norm(p) / self.world_size,
        ], dtype=np.float32)

    def _rel_evader_feat(self, agent: _PursuerAgentSim) -> np.ndarray:
        p   = agent.position
        e   = self.coord.e
        rel = e - p
        d   = np.linalg.norm(rel)
        ve  = self.coord.ve
        vp  = agent.get_velocity()
        rel_v = ve - vp
        rel_n = rel / max(d, 1e-6)
        vp_n  = vp / max(np.linalg.norm(vp), 1e-6)
        cos_align = float(np.dot(vp_n, rel_n))
        vref = self.coord.v_max_e
        return np.array([
            rel[0] / self.world_size, rel[1] / self.world_size,
            rel_v[0] / vref, rel_v[1] / vref,
            d / self.world_size,
            cos_align,
        ], dtype=np.float32)

    def _team_feat(self, idx: int) -> np.ndarray:
        if self.K == 0:
            return np.zeros(0, dtype=np.float32)
        me   = self.agents[idx]
        p_me = me.position
        v_me = me.get_velocity()
        infos = []
        for j, ag in enumerate(self.agents):
            if j == idx:
                continue
            pj = ag.position
            vj = ag.get_velocity()
            rel   = pj - p_me
            rel_v = vj - v_me
            d     = float(np.linalg.norm(rel))
            infos.append((d, rel, rel_v))
        infos.sort(key=lambda x: x[0])
        vref = self.coord.v_max_e
        feat = []
        for k in range(self.K):
            if k < len(infos):
                d, rel, rel_v = infos[k]
                feat.extend([
                    rel[0] / self.world_size, rel[1] / self.world_size,
                    rel_v[0] / vref, rel_v[1] / vref,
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
            ang = i * (2.0 * math.pi / self.OBS_DIM_LIDAR)
            d_dir = np.array([math.cos(ang), math.sin(ang)])
            rays[i] = self._ray_free_dist(p, d_dir, ray_range) / ray_range
        return rays

    def _build_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        obs = np.zeros((self.N, self.obs_dim_per_agent), dtype=np.float32)
        own_re_blocks = []
        for i, ag in enumerate(self.agents):
            own   = self._own_feat(ag)
            re    = self._rel_evader_feat(ag)
            team  = self._team_feat(i)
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
        actions = np.clip(np.asarray(actions, dtype=np.float32).reshape(self.N, 2), -1.0, 1.0)
        self.t += 1

        # 1. 设子目标
        positions_before = []
        for i, ag in enumerate(self.agents):
            p = ag.position
            positions_before.append(p.copy())
            sg = np.clip(p + actions[i] * self.subgoal_range, -self.half + 0.5, self.half - 0.5)
            ag.set_subgoal(sg)
            ag.prev_vp = ag.get_velocity()

        e0 = self.coord.e.copy()
        init_dists = np.array([np.linalg.norm(positions_before[i] - e0) for i in range(self.N)])
        init_alpha_errs = self._angular_gap_errors(np.array(positions_before), e0)

        # 2. low_steps 底层循环
        per_agent_collision = np.zeros(self.N, dtype=bool)
        per_agent_oob       = np.zeros(self.N, dtype=bool)
        pp_collision_events = 0
        sub_traj_p = [[] for _ in range(self.N)]
        sub_traj_e: List[np.ndarray] = []
        global_success = False

        for _ in range(self.low_steps):
            # 每个 pursuer 走一步
            for i, ag in enumerate(self.agents):
                if per_agent_oob[i]:
                    continue
                low_obs = ag.auv_env._get_observation()
                low_t   = torch.tensor(low_obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                with torch.no_grad():
                    low_act = self.nn_policy(low_t).cpu().numpy().flatten()
                p_before_ll = ag.position.copy()
                ag.auv_env.step(low_act)
                eta = ag.auv_env.inner.dynamics.eta
                p_after_ll = np.array([eta[0], eta[1]])
                nu  = ag.auv_env.inner.dynamics.nu
                psi = eta[5]
                vp_world = np.array([
                    nu[0]*math.cos(psi) - nu[1]*math.sin(psi),
                    nu[0]*math.sin(psi) + nu[1]*math.cos(psi),
                ])
                p_res, v_res = self._resolve_collisions(p_before_ll, p_after_ll, vp_world)
                if not np.allclose(p_after_ll, p_res):
                    eta[0], eta[1] = p_res[0], p_res[1]
                    nu[0] = v_res[0]*math.cos(psi) + v_res[1]*math.sin(psi)
                    nu[1] = -v_res[0]*math.sin(psi) + v_res[1]*math.cos(psi)
                    per_agent_collision[i] = True

            # pursuer-pursuer 软碰撞
            for i in range(self.N):
                pi = self.agents[i].position
                for j in range(i + 1, self.N):
                    if np.linalg.norm(pi - self.agents[j].position) < self.pp_radius:
                        pp_collision_events += 1

            # 驱动 evader — 对所有 pursuer 加权平均压力
            positions_now = np.array([ag.position for ag in self.agents])
            d_to_each     = np.linalg.norm(positions_now - self.coord.e[None, :], axis=1)
            # 权重 ∝ 1/d^2 (近的 pursuer 威胁更大)
            weights = 1.0 / (d_to_each**2 + 1e-4)
            weights /= weights.sum()
            effective_pursuer = (positions_now * weights[:, None]).sum(axis=0)
            ref_eta = self.coord.auv_env.inner.dynamics.eta
            ref_eta[0] = effective_pursuer[0]
            ref_eta[1] = effective_pursuer[1]
            self.coord._step_evader(num_steps=1)

            for i, ag in enumerate(self.agents):
                sub_traj_p[i].append(ag.position.copy())
            sub_traj_e.append(self.coord.e.copy())

            # 出界检测
            for i, ag in enumerate(self.agents):
                p_i = ag.position
                if abs(p_i[0]) > self.half or abs(p_i[1]) > self.half:
                    per_agent_oob[i] = True

            # 全局围捕成功检测
            positions_ll = np.array([ag.position for ag in self.agents])
            if self._check_global_encirclement(positions_ll, self.coord.e):
                global_success = True
                break

        # 3. 计算奖励 (GERD)
        positions_after = np.array([ag.position for ag in self.agents])
        e_now = self.coord.e
        cur_dists = np.linalg.norm(positions_after - e_now[None, :], axis=1)
        cur_alpha_errs = self._angular_gap_errors(positions_after, e_now)

        rewards = self._compute_gerd_rewards(
            positions_after=positions_after,
            e_now=e_now,
            cur_dists=cur_dists,
            prev_dists=init_dists,
            prev_alpha_errs=init_alpha_errs,
            cur_alpha_errs=cur_alpha_errs,
            global_success=global_success,
            per_agent_collision=per_agent_collision,
            pp_collision_events=pp_collision_events,
            per_agent_oob=per_agent_oob,
        )

        # 4. 终止条件
        out_of_bounds_any = bool(per_agent_oob.any())
        max_high = self.max_steps // max(self.low_steps, 1)
        done = bool(global_success or out_of_bounds_any or self.t >= max_high)

        self.last_per_agent_dist = cur_dists.copy()
        obs, state = self._build_obs()

        # 计算 uniformity (用于日志兼容)
        rel = positions_after - e_now[None, :]
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        z   = np.exp(1j * ang).mean()
        uniformity = float(1.0 - abs(z))

        # n_in_ring: 当前满足距离条件的 pursuer 数量 (距离evader在dc±delta_d内)
        n_in_ring = int(np.sum(np.abs(cur_dists - self.dc) < self.delta_d))
        # mean_angle_err: 平均角度误差 (0=完美均匀)
        mean_angle_err = float(cur_alpha_errs.mean())

        info: Dict[str, Any] = {
            "captured": global_success,
            "out_of_bounds_any": out_of_bounds_any,
            "per_agent_collision": per_agent_collision.tolist(),
            "per_agent_oob": per_agent_oob.tolist(),
            "pp_collision_events": pp_collision_events,
            "min_dist": float(cur_dists.min()),
            "mean_dist": float(cur_dists.mean()),
            "uniformity": uniformity,
            "n_in_ring": n_in_ring,        # 在目标距离环内的 agent 数
            "mean_angle_err": mean_angle_err,  # 平均角度误差 (越小越好)
            "finished": self.finished.copy().tolist(),
            "delta_alpha": self.delta_alpha,
            "delta_d": self.delta_d,
            "sub_traj_p": sub_traj_p,
            "sub_traj_e": sub_traj_e,
            "steps": self.t,
        }
        return obs, state, rewards, done, info

    # ------------------------------------------------------------------ #
    #                     GERD 奖励函数 (Gou 2025 eq.15-18)               #
    # ------------------------------------------------------------------ #

    def _compute_gerd_rewards(
        self,
        positions_after: np.ndarray,
        e_now: np.ndarray,
        cur_dists: np.ndarray,
        prev_dists: np.ndarray,
        prev_alpha_errs: np.ndarray,
        cur_alpha_errs: np.ndarray,
        global_success: bool,
        per_agent_collision: np.ndarray,
        pp_collision_events: int,
        per_agent_oob: np.ndarray,
    ) -> np.ndarray:
        """返回 (N,) per-agent 奖励。

        eq.(15): Ri = Rglobal if all finished; Rlocal if agent i finished; else Rstep
        eq.(16): Rf = exp(-k1 * ||sum(pT - pi)||) - 1
        eq.(17): Rd = exp(-k2 * sum((di,T - dc)^2)) - 1
        eq.(18): Rstep = w1*Rf + w2*Rd + w3*Rl

        额外: per-agent 距离趋近奖励 R_approach (非论文原文，解决稀疏奖励问题):
          r_app_i = w_approach * (|d_prev_i - dc| - |d_cur_i - dc|)
          当 pursuer 向目标半径 dc 靠近时为正，提供密集学习信号。
        """
        rewards = np.zeros(self.N, dtype=np.float32)

        # -- 出界: 强惩罚，不再累加其他奖励 --
        for i in range(self.N):
            if per_agent_oob[i]:
                rewards[i] = -self.w_oob
                return rewards

        # -- 全局成功: 所有 agent 获 Rglobal --
        if global_success:
            rewards[:] = self.R_GLOBAL
            return rewards

        # -- 碰撞惩罚 --
        coll_pen = np.zeros(self.N, dtype=np.float32)
        for i in range(self.N):
            if per_agent_collision[i]:
                coll_pen[i] += self.R_COLL
        if pp_collision_events > 0:
            coll_pen += self.R_COLL * pp_collision_events / self.N

        # -- 更新 finished 状态 --
        for i in range(self.N):
            if not self.finished[i]:
                if self._check_encirclement_i(i, positions_after, e_now):
                    self.finished[i] = True

        # -- Rstep: 共享步奖励 (Gou 2025 eq.16-18) --
        vec_sum = np.sum(e_now[None, :] - positions_after, axis=0)
        Rf = math.exp(-self.k1 * np.linalg.norm(vec_sum)) - 1.0
        Rd = math.exp(-self.k2 * float(np.sum((cur_dists - self.dc)**2))) - 1.0
        Rstep = self.w1 * Rf + self.w2 * Rd

        # -- Per-agent 趋近奖励 (密集信号，补充论文 JSRL 的作用) --
        # 奖励每个 agent 靠近目标半径 dc；远离则惩罚
        prev_err = np.abs(prev_dists - self.dc)
        curr_err = np.abs(cur_dists  - self.dc)
        r_approach = 3.0 * (prev_err - curr_err)  # 正=靠近dc; 负=远离dc

        # -- Per-agent 角度进度奖励 (核心：给角度均匀分布提供个体梯度) --
        # angle_err 减小=角度分布向理想靠近 → 正奖励; 增大 → 负奖励
        # 与 r_approach 结构完全对称，解决共享 Rf 无法给个体角度信号的问题
        r_angle = self.w_angle * (prev_alpha_errs - cur_alpha_errs)

        # -- 逐 agent 分配奖励 (eq.15) --
        for i in range(self.N):
            if self.finished[i]:
                rewards[i] = self.R_LOCAL + coll_pen[i]
            else:
                rewards[i] = Rstep + r_approach[i] + r_angle[i] + self.w3 * coll_pen[i] - self.c_time

        return rewards

    # ------------------------------------------------------------------ #
    def close(self):
        for ag in self.agents:
            ag.close()
        self.coord.auv_env.close()
