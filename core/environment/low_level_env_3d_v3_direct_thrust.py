"""
三维环境 V3 直接推力版本（小目标到达 + 8 推进器直接控制）
================================================================

设计目标：
- 与 2D V3 直接推力环境（``low_level_env_2d_v3_direct_thrust.py``）保持一致的
  奖励/终止/接口结构，但状态、目标、动力学全部在三维空间中执行；
- 动作空间：8 维连续 [-1, 1]^8，直接映射到 8 个推进器的归一化推力，跳过速度
  闭环 PID 与姿态闭环 PID；
- 任务：近距离目标到达（默认 0.3 m – 1.0 m，可在 reset 时随机采样三维方向 +
  随机深度），到达半径默认 0.10 m；
- 观测：10 维（机体系下三维位置误差 + 航向/俯仰误差 + 三维体速 + 偏航角速度 +
  距离），与现有 3D 连续动作环境兼容，仅替换动作接口。
"""

from __future__ import annotations

from typing import Optional, Tuple, Dict, Any

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from core.environment.low_level_env import LowLevelAUVEnv


class LowLevelAUV3DEnvV3DirectThrust(gym.Env):
    """三维 V3 直接推力环境：RL 直接输出 8 推进器力。"""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 30}

    NUM_THRUSTERS = 8

    def __init__(
        self,
        config_path: Optional[str] = None,
        render_mode: Optional[str] = None,
        curriculum_stage: int = 0,
        enable_domain_randomization: bool = False,
        seed: Optional[int] = None,
        # ---------- 任务 ----------
        target_distance_max: float = 1.0,
        target_distance_min: float = 0.3,
        z_range: Tuple[float, float] = (1.5, 4.5),
        min_target_z_gap: float = 0.0,
        reach_threshold: float = 0.10,
        max_episode_seconds: float = 30.0,
        pitch_limit_deg: float = 25.0,
        # ---------- 奖励 ----------
        reward_reach: float = 100.0,
        reward_speed_bonus: float = 50.0,
        reward_improve_scale: float = 50.0,
        reward_heading_scale: float = 0.0,
        reward_heading_terminal: float = 0.0,
        reward_time_penalty: float = -0.2,
        reward_z_align_scale: float = 0.0,
        # ---------- 初始状态随机化 ----------
        init_velocity_range: float = 0.0,
        init_yaw_rate_range: float = 0.0,
        # ---------- 推力 ----------
        thrust_scale: float = 40.0,
        # ---------- 海流 ----------
        current_enabled: Optional[bool] = None,
        current_type: Optional[str] = None,
        current_speed_min: float = 0.0,
        current_speed_max: float = 0.0,
        current_random_direction: bool = True,
        current_angle: float = 0.0,
        current_variation_amplitude: Optional[float] = None,
        current_variation_frequency: Optional[float] = None,
    ):
        if config_path is None:
            config_path = os.path.join(PROJECT_ROOT, "configs/low_level_config_2d.yaml")
            if not os.path.exists(config_path):
                config_path = os.path.join(PROJECT_ROOT, "configs/low_level_config.yaml")

        self.inner = LowLevelAUVEnv(
            config_path=config_path,
            render_mode=render_mode,
            curriculum_stage=curriculum_stage,
            enable_domain_randomization=enable_domain_randomization,
            seed=seed,
        )

        # 任务
        self.target_distance_max = float(target_distance_max)
        self.target_distance_min = float(target_distance_min)
        self.z_range = (float(z_range[0]), float(z_range[1]))
        self.min_target_z_gap = float(max(0.0, min_target_z_gap))
        self.reach_threshold = float(reach_threshold)
        self.max_episode_seconds = float(max_episode_seconds)
        self.pitch_limit = float(np.deg2rad(max(1.0, pitch_limit_deg)))

        # 奖励
        self.reward_reach = float(reward_reach)
        self.reward_speed_bonus = float(reward_speed_bonus)
        self.reward_improve_scale = float(reward_improve_scale)
        self.reward_heading_scale = float(reward_heading_scale)
        self.reward_heading_terminal = float(reward_heading_terminal)
        self.reward_time_penalty = float(reward_time_penalty)
        self.reward_z_align_scale = float(reward_z_align_scale)

        # 初始状态随机化
        self.init_velocity_range = float(init_velocity_range)
        self.init_yaw_rate_range = float(init_yaw_rate_range) if init_yaw_rate_range > 0 else self.init_velocity_range * 0.5

        # 推力
        self.thrust_scale = float(thrust_scale)

        # 海流
        self.current_enabled = current_enabled
        self.current_type = current_type
        self.current_speed_min = float(current_speed_min)
        self.current_speed_max = float(current_speed_max)
        self.current_random_direction = bool(current_random_direction)
        self.current_angle = float(current_angle)
        self.current_variation_amplitude = current_variation_amplitude
        self.current_variation_frequency = current_variation_frequency
        self._apply_current_config(initial=True)

        # 空间
        self.action_space = spaces.Box(
            low=-np.ones(self.NUM_THRUSTERS, dtype=np.float32),
            high=np.ones(self.NUM_THRUSTERS, dtype=np.float32),
            dtype=np.float32,
        )
        self.obs_dim = 10
        obs_high = np.ones(self.obs_dim, dtype=np.float32) * 10.0
        self.observation_space = spaces.Box(low=-obs_high, high=obs_high, dtype=np.float32)

        # 统计
        self.episode_count = 0
        self.success_count = 0
        self.prev_pos_error: Optional[float] = None

    # ------------------------------------------------------------------ #
    def seed(self, seed: Optional[int] = None):
        return self.inner.seed(seed)

    # ------------------------------------------------------------------ #
    def _enforce_3d_constraints(self):
        try:
            eta = self.inner.dynamics.eta
            nu = self.inner.dynamics.nu
            # 限制 roll 为 0，pitch 在合理范围内
            eta[3] = 0.0
            eta[4] = float(np.clip(eta[4], -self.pitch_limit, self.pitch_limit))
            nu[3] = 0.0
            # z 不强制裁剪，但限定可行深度区间
            eta[2] = float(np.clip(eta[2], self.z_range[0], self.z_range[1]))
        except Exception:
            pass

    def _sample_3d_target(self):
        rng = self.inner.np_random
        # 方位 + 仰角 ⇒ 单位向量；仰角受 z_range 限制时再裁剪
        azimuth = rng.uniform(0.0, 2.0 * np.pi)
        elevation = rng.uniform(-np.pi / 4, np.pi / 4)  # ±45°
        distance = rng.uniform(self.target_distance_min, self.target_distance_max)

        init_pos = self.inner.dynamics.eta[:3].copy()
        dx = distance * np.cos(elevation) * np.cos(azimuth)
        dy = distance * np.cos(elevation) * np.sin(azimuth)
        dz = distance * np.sin(elevation)
        target_xyz = init_pos + np.array([dx, dy, dz])
        # 保证目标深度在合法区间
        target_xyz[2] = float(np.clip(target_xyz[2], self.z_range[0], self.z_range[1]))
        # 若强制最小深度差
        if self.min_target_z_gap > 0:
            for _ in range(8):
                if abs(float(target_xyz[2] - init_pos[2])) >= self.min_target_z_gap:
                    break
                target_xyz[2] = float(np.clip(
                    target_xyz[2] + rng.uniform(-1.0, 1.0) * self.min_target_z_gap,
                    self.z_range[0],
                    self.z_range[1],
                ))

        self.inner.target_state = np.array([
            target_xyz[0], target_xyz[1], target_xyz[2],
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ])

    def _apply_current_config(self, initial: bool = False):
        wc = self.inner.water_current
        has_random_current = self.current_speed_max > 0.0

        if self.current_enabled is not None:
            wc.enabled = bool(self.current_enabled)
        elif has_random_current:
            wc.enabled = True

        if self.current_type is not None:
            wc.type = self.current_type

        if self.current_variation_amplitude is not None:
            wc.variation_amplitude = float(self.current_variation_amplitude)
        if self.current_variation_frequency is not None:
            wc.variation_frequency = float(self.current_variation_frequency)

        if has_random_current:
            rng = self.inner.np_random
            speed_lo = min(self.current_speed_min, self.current_speed_max)
            speed_hi = max(self.current_speed_min, self.current_speed_max)
            speed = float(rng.uniform(speed_lo, speed_hi))
            if self.current_random_direction:
                angle = float(rng.uniform(-np.pi, np.pi))
            else:
                angle = self.current_angle
            wc.base_velocity = np.array([
                speed * np.cos(angle),
                speed * np.sin(angle),
                0.0,
            ], dtype=float)
        elif initial and self.current_enabled is False:
            wc.base_velocity = np.zeros(3, dtype=float)

    # ------------------------------------------------------------------ #
    def _get_observation(self) -> np.ndarray:
        eta = self.inner.dynamics.eta
        nu = self.inner.dynamics.nu
        target = self.inner.target_state

        pos_error_world = target[:3] - eta[:3]
        distance = float(np.linalg.norm(pos_error_world))
        yaw = float(eta[5])
        pitch = float(eta[4])
        target_yaw = float(np.arctan2(pos_error_world[1], pos_error_world[0]))
        heading_error = float(np.arctan2(np.sin(target_yaw - yaw), np.cos(target_yaw - yaw)))

        cos_yaw = np.cos(yaw)
        sin_yaw = np.sin(yaw)
        pos_error_body_x = cos_yaw * pos_error_world[0] + sin_yaw * pos_error_world[1]
        pos_error_body_y = -sin_yaw * pos_error_world[0] + cos_yaw * pos_error_world[1]
        pos_error_body_z = float(pos_error_world[2])

        vx, vy, vz = nu[0], nu[1], nu[2]
        yaw_rate = nu[5]

        obs = np.array([
            pos_error_body_x / 5.0,
            pos_error_body_y / 5.0,
            pos_error_body_z / 5.0,
            heading_error / np.pi,
            pitch / self.pitch_limit,
            vx / 2.0,
            vy / 2.0,
            vz / 2.0,
            yaw_rate / 2.0,
            distance / 5.0,
        ], dtype=np.float32)
        return np.clip(obs, -10.0, 10.0)

    # ------------------------------------------------------------------ #
    def _compute_reward(self) -> Tuple[float, Dict[str, Any]]:
        eta = self.inner.dynamics.eta
        nu = self.inner.dynamics.nu
        target = self.inner.target_state

        pos_error_vec = target[:3] - eta[:3]
        pos_error = float(np.linalg.norm(pos_error_vec))
        yaw = float(eta[5])
        target_yaw = float(np.arctan2(pos_error_vec[1], pos_error_vec[0]))
        heading_error = abs(float(np.arctan2(np.sin(target_yaw - yaw), np.cos(target_yaw - yaw))))

        info: Dict[str, Any] = {}

        # (a) 终端到达
        reached = pos_error < self.reach_threshold
        if reached:
            max_steps = int(self.max_episode_seconds / self.inner.dt)
            time_ratio = self.inner.current_step / max(max_steps, 1)
            raw_reach = self.reward_reach + self.reward_speed_bonus * (1.0 - time_ratio)
            if self.reward_heading_terminal > 0.0:
                alignment = 1.0 - heading_error / np.pi
                floor = 1.0 - self.reward_heading_terminal
                heading_factor = floor + self.reward_heading_terminal * alignment
                reward_reach = raw_reach * heading_factor
            else:
                reward_reach = raw_reach
        else:
            reward_reach = 0.0
        info["reward_reach"] = reward_reach
        info["reached"] = reached

        # (b) 距离改善（三维欧氏距离）
        improvement = 0.0
        if self.prev_pos_error is not None:
            improvement = self.prev_pos_error - pos_error
        self.prev_pos_error = pos_error
        reward_improve = self.reward_improve_scale * improvement
        info["reward_improve"] = reward_improve

        # (c) 航向对齐（速度足够时）
        speed_xy = float(np.sqrt(nu[0] ** 2 + nu[1] ** 2))
        speed_gate = min(1.0, speed_xy / 0.1)
        alignment = 1.0 - heading_error / np.pi
        reward_heading = self.reward_heading_scale * alignment * speed_gate
        info["reward_heading"] = reward_heading

        # (c2) z 方向接近的辅助奖励（鼓励主动调整深度）
        reward_z_align = 0.0
        if self.reward_z_align_scale != 0.0:
            z_err = pos_error_vec[2]
            if abs(z_err) > 0.05:
                reward_z_align = self.reward_z_align_scale * (np.sign(z_err) * np.tanh(nu[2]))
        info["reward_z_align"] = reward_z_align

        # (d) 时间惩罚
        reward_time = self.reward_time_penalty
        info["reward_time"] = reward_time

        total_reward = reward_reach + reward_improve + reward_heading + reward_z_align + reward_time
        info["total"] = total_reward
        info["pos_error"] = pos_error
        info["heading_error"] = heading_error
        info["z_error"] = float(pos_error_vec[2])

        return total_reward, info

    # ------------------------------------------------------------------ #
    def _check_termination(self) -> Tuple[bool, bool, Dict[str, Any]]:
        info: Dict[str, Any] = {}
        eta = self.inner.dynamics.eta
        target = self.inner.target_state

        pos_error = float(np.linalg.norm(eta[:3] - target[:3]))

        if pos_error < self.reach_threshold:
            info["termination_reason"] = "success"
            return True, False, info

        # 越界（保留较宽的工作区域）
        if abs(eta[0]) > 20.0 or abs(eta[1]) > 20.0:
            info["termination_reason"] = "out_of_bounds"
            return True, False, info
        if eta[2] < self.z_range[0] - 1.0 or eta[2] > self.z_range[1] + 1.0:
            info["termination_reason"] = "out_of_bounds_z"
            return True, False, info

        max_steps = int(self.max_episode_seconds / self.inner.dt)
        if self.inner.current_step >= max_steps:
            info["termination_reason"] = "timeout"
            return False, True, info

        return False, False, info

    # ------------------------------------------------------------------ #
    def reset(self, seed: Optional[int] = None, options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        _, _ = self.inner.reset(seed=seed, options=options)
        self._apply_current_config(initial=False)

        # 初始位置在 z 范围中部，姿态 yaw 随机
        rng = self.inner.np_random
        init_z = float(rng.uniform(self.z_range[0] + 0.2, self.z_range[1] - 0.2))
        self.inner.dynamics.eta[:3] = np.array([0.0, 0.0, init_z], dtype=np.float64)
        self.inner.dynamics.eta[3] = 0.0
        self.inner.dynamics.eta[4] = 0.0
        self.inner.dynamics.eta[5] = float(rng.uniform(-np.pi, np.pi))
        self.inner.dynamics.nu[:] = 0.0

        if self.init_velocity_range > 0:
            nu = self.inner.dynamics.nu
            nu[0] = rng.uniform(-self.init_velocity_range, self.init_velocity_range)
            nu[1] = rng.uniform(-self.init_velocity_range, self.init_velocity_range)
            nu[2] = rng.uniform(-self.init_velocity_range * 0.5, self.init_velocity_range * 0.5)
            nu[5] = rng.uniform(-self.init_yaw_rate_range, self.init_yaw_rate_range)

        self._sample_3d_target()
        self._enforce_3d_constraints()

        eta = self.inner.dynamics.eta
        target = self.inner.target_state
        self.prev_pos_error = float(np.linalg.norm(eta[:3] - target[:3]))

        obs = self._get_observation()
        info = {
            "simplified_mode": "3d_v3_direct_thrust",
            "target_distance": self.prev_pos_error,
            "target_pos": target[:3].tolist(),
            "init_pos": eta[:3].tolist(),
            "init_yaw": float(eta[5]),
            "current_enabled": bool(self.inner.water_current.enabled),
            "current_velocity": self.inner.water_current.base_velocity.tolist(),
        }
        self.episode_count += 1
        return obs, info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        action = np.asarray(action, dtype=np.float32).reshape(self.NUM_THRUSTERS)
        action = np.clip(action, -1.0, 1.0)

        thrust_command = action.astype(np.float64) * self.thrust_scale
        self.inner.last_thrust_command = thrust_command.copy()

        external_force = self.inner._compute_external_force()
        self.inner.dynamics.step(thrust_command, external_force)
        self.inner.water_current.step(self.inner.dt)
        self.inner.current_step += 1

        self._enforce_3d_constraints()

        reward, reward_info = self._compute_reward()
        terminated, truncated, term_info = self._check_termination()

        obs = self._get_observation()

        if terminated and term_info.get("termination_reason") == "success":
            self.success_count += 1

        info = {
            **reward_info,
            **term_info,
            "action_thrust": action.tolist(),
            "simplified_mode": "3d_v3_direct_thrust",
            "step": self.inner.current_step,
            "success_rate": self.success_count / max(1, self.episode_count),
        }
        return obs, reward, terminated, truncated, info

    def render(self, mode: Optional[str] = None):
        return self.inner.render()

    def close(self):
        return self.inner.close()


# --------------------------------------------------------------------------- #
class VecLowLevelAUV3DEnvV3DirectThrust:
    """向量化 3D V3 直接推力环境。"""

    def __init__(self, num_envs: int = 4, **kwargs):
        self.num_envs = num_envs
        self.envs = [LowLevelAUV3DEnvV3DirectThrust(**kwargs) for _ in range(num_envs)]
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space

    def reset(self, seed: Optional[int] = None):
        obs_list = []
        info_list = []
        for i, env in enumerate(self.envs):
            s = seed + i if seed is not None else None
            obs, info = env.reset(seed=s)
            obs_list.append(obs)
            info_list.append(info)
        return np.array(obs_list), info_list

    def step(self, actions: np.ndarray):
        obs_list, reward_list, term_list, trunc_list, info_list = [], [], [], [], []
        for env, action in zip(self.envs, actions):
            obs, reward, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                obs, _ = env.reset()
            obs_list.append(obs)
            reward_list.append(reward)
            term_list.append(terminated)
            trunc_list.append(truncated)
            info_list.append(info)
        return (
            np.array(obs_list),
            np.array(reward_list),
            np.array(term_list),
            np.array(trunc_list),
            info_list,
        )

    def close(self):
        for env in self.envs:
            env.close()
