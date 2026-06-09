"""
MAPPO 训练脚本
==============

- 单进程 rollout (parallel_envs=1)，简洁可靠。
- 共享参数 actor + 集中式 critic。
- 关键超参可命令行覆盖。

用法:
    python multi_agent_pursuit/training/train_mappo.py \\
        --low-ckpt low_near/v5_direct_thrust/best.pth \\
        --save-dir checkpoints/marl_n3_a \\
        --n-pursuers 3 --total-steps 1000000

冒烟测试 (10K step):
    python multi_agent_pursuit/training/train_mappo.py \\
        --low-ckpt low_near/v5_direct_thrust/best.pth \\
        --save-dir checkpoints/marl_smoke --total-steps 5000 \\
        --rollout-steps 64 --ppo-epochs 4
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections import deque
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from multi_agent_pursuit.env.multi_pursuit_env import MultiPursuitEnv
from multi_agent_pursuit.env.multi_pursuit_env_v2 import MultiPursuitEnvV2
from multi_agent_pursuit.networks.mappo_actor_critic import MAPPOActor, CentralCritic
from multi_agent_pursuit.training.guide_policy import APFGuidePolicy, RingAssignmentGuidePolicy, jsrl_guide_ratio
from high_tabular.hrl_v3_real_auv_direct_thrust import load_v5_nn


# --------------------------------------------------------------------------- #
#                         Running reward normalization                         #
# --------------------------------------------------------------------------- #

class RunningMeanStd:
    """Welford 在线均值/方差估计，用于奖励归一化。"""
    def __init__(self, epsilon=1e-4):
        self.mean = 0.0
        self.var = 1.0
        self.count = epsilon

    def update(self, x: np.ndarray):
        batch_mean = float(np.mean(x))
        batch_var = float(np.var(x))
        batch_count = x.size
        total = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * batch_count / total
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta**2 * self.count * batch_count / total
        self.var = m2 / total
        self.count = total

    def normalize(self, x: np.ndarray, clip: float = 10.0) -> np.ndarray:
        return np.clip((x - self.mean) / (np.sqrt(self.var) + 1e-8), -clip, clip)


# --------------------------------------------------------------------------- #
#                              Rollout buffer                                  #
# --------------------------------------------------------------------------- #

class RolloutBuffer:
    """收集 (T, N, ·) 形状的样本，用于 MAPPO 更新。"""

    def __init__(self, T: int, N: int, obs_dim: int, state_dim: int, act_dim: int, device):
        self.T, self.N = T, N
        self.device = device
        self.obs = np.zeros((T, N, obs_dim), dtype=np.float32)
        self.state = np.zeros((T, state_dim), dtype=np.float32)
        self.actions = np.zeros((T, N, act_dim), dtype=np.float32)         # tanh-后
        self.raw_actions = np.zeros((T, N, act_dim), dtype=np.float32)     # 原始 Gaussian 样本
        self.logp = np.zeros((T, N), dtype=np.float32)
        self.rewards = np.zeros((T, N), dtype=np.float32)
        self.dones = np.zeros(T, dtype=np.float32)                         # 全局终止
        self.values = np.zeros(T, dtype=np.float32)                        # 集中 critic
        self.guide_mask = np.zeros(T, dtype=np.bool_)                      # True = guide step
        self.ptr = 0

    def add(self, obs, state, actions, raw_actions, logp, rewards, done, value, is_guide=False):
        i = self.ptr
        self.obs[i] = obs
        self.state[i] = state
        self.actions[i] = actions
        self.raw_actions[i] = raw_actions
        self.logp[i] = logp
        self.rewards[i] = rewards
        self.dones[i] = float(done)
        self.values[i] = value
        self.guide_mask[i] = is_guide
        self.ptr += 1

    def reset(self):
        self.ptr = 0

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        """返回 advantages (T, N) 与 returns (T,)。

        关键修复：每个 agent 使用各自的 per-agent reward 计算独立 GAE，
        而非将 team-mean 广播给所有 agent。这是 MAPPO 个体信用分配的核心。
        集中式 critic V(s) 仍作为 baseline，但每个 agent 的 TD 误差来自其自身奖励。
        """
        T, N = self.T, self.N
        adv = np.zeros((T, N), dtype=np.float32)
        # 对每个 agent 单独计算 GAE
        for i in range(N):
            last_adv_i = 0.0
            for t in reversed(range(T)):
                if t == T - 1:
                    next_nt = 1.0 - self.dones[t]
                    next_v = last_value
                else:
                    next_nt = 1.0 - self.dones[t]
                    next_v = self.values[t + 1]
                # 使用 agent i 自身的奖励计算 TD 误差，而非团队均值
                delta = self.rewards[t, i] + gamma * next_v * next_nt - self.values[t]
                last_adv_i = delta + gamma * lam * next_nt * last_adv_i
                adv[t, i] = last_adv_i
        # Critic target = 团队平均 return (集中式 critic 估计团队整体价值)
        returns = adv.mean(axis=1) + self.values  # (T,)
        return adv, returns

    def get_flat(self):
        """返回 (T*N, ·) 展平后的张量，方便 minibatch."""
        T, N = self.T, self.N
        obs_flat = torch.tensor(self.obs.reshape(T * N, -1), device=self.device)
        raw_flat = torch.tensor(self.raw_actions.reshape(T * N, -1), device=self.device)
        logp_flat = torch.tensor(self.logp.reshape(T * N), device=self.device)
        # guide_mask: (T,) → (T*N,), True = guide step (skip in actor update)
        guide_flat = torch.tensor(
            np.repeat(self.guide_mask, N),   # (T*N,)
            device=self.device, dtype=torch.bool)
        return obs_flat, raw_flat, logp_flat, guide_flat


# --------------------------------------------------------------------------- #
#                              Training                                        #
# --------------------------------------------------------------------------- #

def evaluate(env: MultiPursuitEnv, actor: MAPPOActor, n_episodes: int, device, deterministic=True):
    succ = 0
    ep_lens = []
    uniformities = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        done = False
        ep_unis = []
        steps = 0
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                a, _, _ = actor.act(obs_t, deterministic=deterministic)
            actions = a.cpu().numpy()
            obs, _, _, done, info = env.step(actions)
            ep_unis.append(info["uniformity"])
            steps += 1
        if info.get("captured", False):
            succ += 1
        ep_lens.append(steps)
        uniformities.append(float(np.mean(ep_unis)) if ep_unis else 0.0)
    return {
        "success_rate": succ / max(1, n_episodes),
        "ep_len_mean": float(np.mean(ep_lens)),
        "uniformity_mean": float(np.mean(uniformities)),
    }


def train(args):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- v5 底层 ----
    if not os.path.exists(args.low_ckpt):
        raise FileNotFoundError(f"low-level v5 ckpt not found: {args.low_ckpt}")
    low_nn = load_v5_nn(args.low_ckpt, device)

    # ---- env ----
    use_v2 = args.env_version == 2
    if use_v2:
        env_kwargs = dict(
            nn_policy=low_nn, device=device,
            n_pursuers=args.n_pursuers,
            team_obs_k=args.team_obs_k,
            subgoal_range=args.subgoal_range,
            low_steps=args.low_steps,
            max_steps=args.max_steps,
            v_max_evader=args.v_max_evader,
            evader_mode=args.evader_mode,
            dc=args.dc,
            delta_alpha_start=args.delta_alpha_start,
            delta_alpha_end=args.delta_alpha_end,
            delta_d_start=args.delta_d_start,
            delta_d_end=args.delta_d_end,
            init_evader_min_dist=args.init_evader_min_dist,
        )
        env      = MultiPursuitEnvV2(**env_kwargs, seed=args.seed)
        eval_env = MultiPursuitEnvV2(**env_kwargs, seed=args.seed + 9999)
    else:
        env_kwargs = dict(
            nn_policy=low_nn, device=device,
            n_pursuers=args.n_pursuers,
            team_obs_k=args.team_obs_k,
            subgoal_range=args.subgoal_range,
            low_steps=args.low_steps,
            max_steps=args.max_steps,
            catch_radius=args.catch_radius,
            v_max_evader=args.v_max_evader,
            evader_mode=args.evader_mode,
        )
        env      = MultiPursuitEnv(**env_kwargs, seed=args.seed)
        eval_env = MultiPursuitEnv(**env_kwargs, seed=args.seed + 9999)

    obs_dim = env.obs_dim_per_agent
    state_dim = env.state_dim
    act_dim = 2

    # ---- networks ----
    actor = MAPPOActor(obs_dim, act_dim, hidden=tuple(args.hidden_actor)).to(device)
    critic = CentralCritic(state_dim, hidden=tuple(args.hidden_critic)).to(device)
    opt_a = optim.Adam(actor.parameters(), lr=args.lr_actor)
    opt_c = optim.Adam(critic.parameters(), lr=args.lr_critic)
    rew_rms = RunningMeanStd()   # 奖励归一化

    # ---- 续训 支持 ----
    resume_steps = 0
    resume_jsrl_ep_count = 0
    resume_best_eval_sr = -1.0
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device)
        actor.load_state_dict(ckpt["actor"])
        critic.load_state_dict(ckpt["critic"])
        if "opt_a" in ckpt and not args.reset_optim_on_resume:
            opt_a.load_state_dict(ckpt["opt_a"])
        if "opt_c" in ckpt and not args.reset_optim_on_resume:
            opt_c.load_state_dict(ckpt["opt_c"])
        if "rew_rms_mean" in ckpt:
            rew_rms.mean  = ckpt["rew_rms_mean"]
            rew_rms.var   = ckpt["rew_rms_var"]
            rew_rms.count = ckpt["rew_rms_count"]
        resume_steps = int(ckpt.get("total_steps") or 0)
        resume_jsrl_ep_count = int(ckpt.get("jsrl_ep_count") or 0)
        resume_best_eval_sr = float(ckpt.get("best_eval_sr") or -1.0)
        if args.reset_best_on_resume:
            resume_best_eval_sr = -1.0
        print(f"[resume] loaded {args.resume}, total_steps={resume_steps}, jsrl_ep_count={resume_jsrl_ep_count}, best_eval_sr={resume_best_eval_sr}", flush=True)

    # ---- buffer ----
    buf = RolloutBuffer(args.rollout_steps, args.n_pursuers, obs_dim, state_dim, act_dim, device)

    os.makedirs(args.save_dir, exist_ok=True)
    log_mode = "a" if (args.resume and resume_steps > 0) else "w"
    log_file = open(os.path.join(args.save_dir, "train.log"), log_mode)
    def log(msg):
        print(msg, flush=True)
        log_file.write(msg + "\n"); log_file.flush()

    # ---- JSRL guide policy ----
    guide_policy_obj = None
    if args.use_jsrl and use_v2:
        if args.guide_policy == "ring":
            guide_policy_obj = RingAssignmentGuidePolicy(
                n_pursuers=args.n_pursuers,
                dc=args.dc,
                subgoal_range=args.subgoal_range,
                n_offsets=args.ring_guide_offsets,
                damping=args.ring_guide_damping,
                spread_gain=args.ring_guide_spread_gain,
            )
        else:
            guide_policy_obj = APFGuidePolicy(
                n_pursuers=args.n_pursuers,
                dc=args.dc,
                subgoal_range=args.subgoal_range,
                kr=args.jsrl_kr, ka=args.jsrl_ka, kb=args.jsrl_kb,
            )
        log(f"[JSRL] enabled: policy={args.guide_policy}, rho0={args.jsrl_guide_ratio}, ks={args.jsrl_ks}, "
            f"jsrl_episodes={args.jsrl_episodes}")

    # ---- main loop ----
    total_steps = resume_steps
    n_updates = resume_steps // args.rollout_steps
    curriculum_total_steps = args.curriculum_total_steps or args.total_steps
    obs, state = env.reset()
    ep_succ_buf = deque(maxlen=50)
    ep_len_buf = deque(maxlen=50)
    ep_uni_buf = deque(maxlen=50)
    ep_rew_buf  = deque(maxlen=50)   # 每集原始回报 (未归一化)
    ep_ring_buf = deque(maxlen=50)   # 每集平均 n_in_ring
    ep_ang_buf  = deque(maxlen=50)   # 每集平均 mean_angle_err
    cur_ep_steps = 0
    cur_ep_uni   = []
    cur_ep_rew   = 0.0
    cur_ep_ring  = []
    cur_ep_ang   = []
    best_eval_sr = resume_best_eval_sr
    t_start = time.time()

    # JSRL 状态
    jsrl_ep_count    = resume_jsrl_ep_count   # 已完成的 episode 数
    jsrl_guide_cutoff = 0       # 本次 rollout 中 guide 步的截止时间步索引 (rollout 级别)
    jsrl_guide_frac  = 0.0      # 当前 guide 比例（用于日志）

    while total_steps < args.total_steps:
        # ---- 课程进度更新 (v2 专用) ----
        if use_v2:
            progress = total_steps / max(curriculum_total_steps, 1)
            env.update_curriculum(progress)
            eval_env.update_curriculum(progress)
        buf.reset()
        # ---- JSRL: 每次 rollout 开始时计算 guide 截止步 ----
        # 用 rollout 级别而非 episode 级别, 保证始终有 RL 步参与 actor 更新
        if guide_policy_obj is not None:
            jsrl_guide_frac = jsrl_guide_ratio(
                jsrl_ep_count / max(args.jsrl_episodes, 1),
                rho0=args.jsrl_guide_ratio,
                ks=args.jsrl_ks,
            )
            jsrl_guide_cutoff = int(args.rollout_steps * jsrl_guide_frac)
        for t in range(args.rollout_steps):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)

            # guide 仅在 rollout 前 jsrl_guide_cutoff 步使用
            use_guide = (guide_policy_obj is not None and (args.guide_bc_only or t < jsrl_guide_cutoff))

            with torch.no_grad():
                if use_guide:
                    # APF guide policy → action in [-1, 1]
                    positions  = np.array([ag.position      for ag in env.agents])
                    velocities = np.array([ag.get_velocity() for ag in env.agents])
                    evader_pos = env.coord.e.copy()
                    guide_acts = guide_policy_obj.get_actions(positions, evader_pos, velocities)
                    # atanh → pre-tanh raw (clamped for numerical safety)
                    guide_clamped = np.clip(guide_acts, -0.999, 0.999)
                    raw_np = np.arctanh(guide_clamped).astype(np.float32)
                    raw_t  = torch.tensor(raw_np, dtype=torch.float32, device=device)
                    logp, _ = actor.evaluate(obs_t, raw_t)
                    logp_np = logp.cpu().numpy()
                    actions = guide_acts
                else:
                    a, logp, raw = actor.act(obs_t, deterministic=False)
                    actions = a.cpu().numpy()
                    raw_np  = raw.cpu().numpy()
                    logp_np = logp.cpu().numpy()

                v = critic(state_t).item()

            next_obs, next_state, rewards, done, info = env.step(actions)
            rew_rms.update(rewards)
            rewards_norm = rew_rms.normalize(rewards)
            buf.add(obs, state, actions, raw_np, logp_np, rewards_norm, done, v, is_guide=use_guide)
            cur_ep_steps += 1
            cur_ep_uni.append(info["uniformity"])
            cur_ep_rew   += float(np.mean(rewards))          # 原始奖励均值
            cur_ep_ring.append(info.get("n_in_ring", 0))   # 在 dc 环内的 agent 数
            cur_ep_ang.append(info.get("mean_angle_err", 0.0))  # 角度误差
            total_steps += 1

            if done:
                ep_succ_buf.append(1.0 if info.get("captured", False) else 0.0)
                ep_len_buf.append(cur_ep_steps)
                ep_uni_buf.append(float(np.mean(cur_ep_uni)) if cur_ep_uni else 0.0)
                ep_rew_buf.append(cur_ep_rew)
                ep_ring_buf.append(float(np.mean(cur_ep_ring)) if cur_ep_ring else 0.0)
                ep_ang_buf.append(float(np.mean(cur_ep_ang))   if cur_ep_ang  else 0.0)
                cur_ep_steps = 0
                cur_ep_uni   = []
                cur_ep_rew   = 0.0
                cur_ep_ring  = []
                cur_ep_ang   = []
                # JSRL episode 计数
                jsrl_ep_count += 1
                next_obs, next_state = env.reset()

            obs, state = next_obs, next_state

        # ---- bootstrap value ----
        with torch.no_grad():
            state_t = torch.tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
            last_v = critic(state_t).item()
        adv, returns = buf.compute_gae(last_v, args.gamma, args.gae_lambda)
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # ---- flatten for MAPPO update ----
        obs_flat, raw_flat, oldlogp_flat, guide_flat = buf.get_flat()
        adv_flat = torch.tensor(adv_norm.reshape(-1), device=device, dtype=torch.float32)
        # RL-only mask: actor 只在非-guide步骤上更新，避免 off-policy guide actions 导致 KL 爆炸
        rl_mask_flat = ~guide_flat   # (T*N,), True = RL step
        if args.guide_bc_only:
            rl_mask_flat[:] = False
        # critic 训练用的 target & state 是 (T,) 维度
        T = args.rollout_steps
        state_seq = torch.tensor(buf.state, device=device, dtype=torch.float32)
        returns_seq = torch.tensor(returns, device=device, dtype=torch.float32)

        idx_actor = np.arange(T * args.n_pursuers)
        idx_critic = np.arange(T)

        actor_losses, critic_losses, entropies, kls, guide_bc_losses = [], [], [], [], []
        for _ in range(args.ppo_epochs):
            np.random.shuffle(idx_actor)
            for s in range(0, len(idx_actor), args.minibatch_size):
                mb = idx_actor[s:s + args.minibatch_size]
                # 将 guide steps 从 actor 更新中排除
                rl_mb = mb[rl_mask_flat[mb].cpu().numpy()]
                guide_mb = mb[guide_flat[mb].cpu().numpy()]
                loss_terms = []
                if len(rl_mb) > 0:
                    logp_new, ent = actor.evaluate(obs_flat[rl_mb], raw_flat[rl_mb])
                    ratio = torch.exp(logp_new - oldlogp_flat[rl_mb])
                    surr1 = ratio * adv_flat[rl_mb]
                    surr2 = torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps) * adv_flat[rl_mb]
                    ent_mean = ent.mean()
                    actor_loss = -torch.min(surr1, surr2).mean() - args.entropy_coef * ent_mean
                    loss_terms.append(actor_loss)
                    actor_losses.append(actor_loss.item())
                    entropies.append(ent_mean.item())
                    with torch.no_grad():
                        kls.append((oldlogp_flat[rl_mb] - logp_new).mean().item())
                if args.guide_bc_coef > 0.0 and len(guide_mb) > 0:
                    _, mu = actor(obs_flat[guide_mb])
                    pred_actions = torch.tanh(mu)
                    guide_actions = torch.tanh(raw_flat[guide_mb])
                    guide_bc_loss = nn.functional.mse_loss(pred_actions, guide_actions)
                    loss_terms.append(args.guide_bc_coef * guide_bc_loss)
                    guide_bc_losses.append(guide_bc_loss.item())
                if not loss_terms:
                    continue
                actor_loss = torch.stack(loss_terms).sum()
                opt_a.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                opt_a.step()
            if not args.guide_bc_only:
                np.random.shuffle(idx_critic)
                for s in range(0, T, args.minibatch_size):
                    mb = idx_critic[s:s + args.minibatch_size]
                    v_pred = critic(state_seq[mb])
                    v_target = returns_seq[mb]
                    # Huber 损失 (smooth_l1) 替代 clipped MSE，对异常大回报更鲁棒
                    critic_loss = nn.functional.smooth_l1_loss(v_pred, v_target)
                    opt_c.zero_grad()
                    critic_loss.backward()
                    nn.utils.clip_grad_norm_(critic.parameters(), args.max_grad_norm)
                    opt_c.step()
                    critic_losses.append(critic_loss.item())

        n_updates += 1

        # ---- logging ----
        if n_updates % args.log_interval == 0:
            sr   = float(np.mean(ep_succ_buf))  if ep_succ_buf  else 0.0
            elen = float(np.mean(ep_len_buf))   if ep_len_buf   else 0.0
            uni  = float(np.mean(ep_uni_buf))   if ep_uni_buf   else 0.0
            rew  = float(np.mean(ep_rew_buf))   if ep_rew_buf   else 0.0
            ring = float(np.mean(ep_ring_buf))  if ep_ring_buf  else 0.0
            ang  = float(np.mean(ep_ang_buf))   if ep_ang_buf   else 0.0
            elapsed = time.time() - t_start
            jsrl_info = f" guide={jsrl_guide_frac:.2f}" if guide_policy_obj is not None else ""
            log_msg = (
                f"[upd {n_updates:5d} step {total_steps:8d}] "
                f"sr={sr:.2f} rew={rew:.2f} ring={ring:.2f} ang_err={ang:.2f} ep_len={elen:.1f} uni={uni:.2f} "
                f"a_loss={np.mean(actor_losses) if actor_losses else 0.0:.4f} c_loss={np.mean(critic_losses) if critic_losses else 0.0:.4f} "
                f"ent={np.mean(entropies) if entropies else 0.0:.3f} kl={np.mean(kls) if kls else 0.0:.4f}"
            )
            if guide_bc_losses:
                log_msg += f" bc={np.mean(guide_bc_losses):.4f}"
            log(log_msg + f"{jsrl_info} ({elapsed:.0f}s)")

        # ---- eval & save ----
        if n_updates % args.eval_interval == 0:
            ev = evaluate(eval_env, actor, args.eval_episodes, device, deterministic=True)
            log(f"  [eval] sr={ev['success_rate']:.2f} "
                f"ep_len={ev['ep_len_mean']:.1f} uni={ev['uniformity_mean']:.2f}")
            if ev["success_rate"] > best_eval_sr:
                best_eval_sr = ev["success_rate"]
                _save(actor, critic, opt_a, opt_c, rew_rms, args, os.path.join(args.save_dir, "best.pth"), total_steps, best_eval_sr, jsrl_ep_count)
                log(f"  [save] new best -> sr={best_eval_sr:.2f}")

        if n_updates % args.save_interval == 0:
            _save(actor, critic, opt_a, opt_c, rew_rms, args, os.path.join(args.save_dir, "latest.pth"), total_steps, best_eval_sr, jsrl_ep_count)

    _save(actor, critic, opt_a, opt_c, rew_rms, args, os.path.join(args.save_dir, "final.pth"), total_steps, best_eval_sr, jsrl_ep_count)
    log(f"DONE. best_eval_sr={best_eval_sr:.2f}")
    log_file.close()


def _save(actor, critic, opt_a, opt_c, rew_rms, args, path, total_steps, best_sr, jsrl_ep_count=0):
    torch.save({
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "opt_a": opt_a.state_dict(),
        "opt_c": opt_c.state_dict(),
        "rew_rms_mean": rew_rms.mean,
        "rew_rms_var": rew_rms.var,
        "rew_rms_count": rew_rms.count,
        "args": vars(args),
        "total_steps": total_steps,
        "best_eval_sr": best_sr,
        "jsrl_ep_count": jsrl_ep_count,
    }, path)


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--low-ckpt", type=str, default="low_near/v5_direct_thrust/best.pth")
    p.add_argument("--resume", type=str, default=None,
                   help="path to checkpoint (.pth) to resume training from")
    p.add_argument("--reset-optim-on-resume", action="store_true",
                   help="load model weights from --resume but keep freshly initialized optimizers")
    p.add_argument("--reset-best-on-resume", action="store_true",
                   help="start best-eval tracking from scratch when saving into a new run directory")
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)

    # env
    p.add_argument("--env-version", type=int, default=2, choices=[1, 2],
                   help="1=MultiPursuitEnv(old), 2=MultiPursuitEnvV2(GERD)")
    p.add_argument("--n-pursuers", type=int, default=3)
    p.add_argument("--team-obs-k", type=int, default=2)
    p.add_argument("--subgoal-range", type=float, default=0.3)
    p.add_argument("--low-steps", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--catch-radius", type=float, default=2.5)   # v1 only
    p.add_argument("--v-max-evader", type=float, default=0.72)
    p.add_argument("--evader-mode", type=str, default="medium")
    # v2 围捕参数
    p.add_argument("--dc", type=float, default=3.0)
    p.add_argument("--delta-alpha-start", type=float, default=1.2)
    p.add_argument("--delta-alpha-end",   type=float, default=0.4)
    p.add_argument("--delta-d-start", type=float, default=2.0)
    p.add_argument("--delta-d-end",   type=float, default=0.8)
    p.add_argument("--init-evader-min-dist", type=float, default=5.0,
                   help="pursuer 初始离 evader 的最小距离 (m)")

    # mappo
    p.add_argument("--hidden-actor", type=int, nargs="+", default=[256, 128])
    p.add_argument("--hidden-critic", type=int, nargs="+", default=[256, 128])
    p.add_argument("--lr-actor", type=float, default=3e-4)
    p.add_argument("--lr-critic", type=float, default=2e-4)    # 降低：防止 critic loss 暴增
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-clip-eps", type=float, default=0.2)
    p.add_argument("--entropy-coef", type=float, default=0.005)  # 熵目标控制系数
    p.add_argument("--guide-bc-coef", type=float, default=0.0,
                   help="BC loss weight for fitting deterministic actor actions to JSRL guide actions")
    p.add_argument("--guide-bc-only", action="store_true",
                   help="use guide actions for every rollout step and update only the guide BC actor loss")
    p.add_argument("--target-ent", type=float, default=1.6)      # 目标熵值: 平衡探索与利用
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--ppo-epochs", type=int, default=5)          # 减少：降低过拟合风险
    p.add_argument("--minibatch-size", type=int, default=256)
    p.add_argument("--rollout-steps", type=int, default=1024)

    # JSRL (Jump-Start RL, Gou 2025 Section IV-A)
    p.add_argument("--use-jsrl", action="store_true",
                   help="启用 APF guide policy 引导的 JSRL")
    p.add_argument("--guide-policy", type=str, default="apf", choices=["apf", "ring"],
                   help="guide policy used by JSRL / guide BC")
    p.add_argument("--jsrl-guide-ratio", type=float, default=0.8,
                   help="初始 guide steps 占比 ρ0")
    p.add_argument("--jsrl-ks", type=float, default=2.0,
                   help="S 曲线陡度参数 ks")
    p.add_argument("--jsrl-episodes", type=int, default=2000,
                   help="JSRL 阶段持续的 episode 数量 Eg")
    p.add_argument("--jsrl-kr", type=float, default=4.5, help="APF 排斥力增益")
    p.add_argument("--jsrl-ka", type=float, default=2.0, help="APF 吸引力增益")
    p.add_argument("--jsrl-kb", type=float, default=1.5, help="APF 阻尼增益")
    p.add_argument("--ring-guide-offsets", type=int, default=24,
                   help="number of ring rotations searched by the ring assignment guide")
    p.add_argument("--ring-guide-damping", type=float, default=0.35,
                   help="velocity damping used by the ring assignment guide")
    p.add_argument("--ring-guide-spread-gain", type=float, default=0.2,
                   help="local anti-clumping gain used by the ring assignment guide")

    # train
    p.add_argument("--total-steps", type=int, default=1_000_000)
    p.add_argument("--curriculum-total-steps", type=int, default=None,
                   help="denominator for env curriculum progress; defaults to --total-steps")
    p.add_argument("--log-interval", type=int, default=1)
    p.add_argument("--eval-interval", type=int, default=20)
    p.add_argument("--eval-episodes", type=int, default=10)  # 更多评估集，减少方差
    p.add_argument("--save-interval", type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
