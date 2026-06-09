#!/usr/bin/env python3
"""Fast DAgger-style BC for multi-agent encirclement.

This script keeps the environment and low-level V5 dynamics unchanged. It
improves the high-level MAPPO actor by collecting states from the current actor
closed loop, querying RingAssignmentGuidePolicy on those states, and fitting the
actor mean action to the guide action.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import load_v5_nn
from multi_agent_pursuit.env.multi_pursuit_env_v2 import MultiPursuitEnvV2
from multi_agent_pursuit.networks.mappo_actor_critic import MAPPOActor, CentralCritic
from multi_agent_pursuit.training.guide_policy import RingAssignmentGuidePolicy


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _env_kwargs(args, ckpt_args: Dict, low_nn, device):
    return dict(
        nn_policy=low_nn,
        device=device,
        n_pursuers=int(ckpt_args.get("n_pursuers", args.n_pursuers)),
        team_obs_k=int(ckpt_args.get("team_obs_k", 2)),
        subgoal_range=float(ckpt_args.get("subgoal_range", 0.3)),
        low_steps=int(ckpt_args.get("low_steps", 10)),
        max_steps=int(ckpt_args.get("max_steps", 3000)),
        v_max_evader=float(ckpt_args.get("v_max_evader", args.v_max_evader)),
        evader_mode=str(ckpt_args.get("evader_mode", args.evader_mode)),
        dc=float(ckpt_args.get("dc", 3.0)),
        delta_alpha_start=float(ckpt_args.get("delta_alpha_start", 1.2)),
        delta_alpha_end=float(ckpt_args.get("delta_alpha_end", 0.4)),
        delta_d_start=float(ckpt_args.get("delta_d_start", 2.0)),
        delta_d_end=float(ckpt_args.get("delta_d_end", 0.8)),
        init_evader_min_dist=float(ckpt_args.get("init_evader_min_dist", 5.0)),
    )


def make_env(args, ckpt_args, low_nn, device, seed):
    env = MultiPursuitEnvV2(**_env_kwargs(args, ckpt_args, low_nn, device), seed=seed)
    env.update_curriculum(args.curriculum_progress)
    return env


def load_models(args, ckpt, env, device):
    ckpt_args = ckpt.get("args", {})
    actor = MAPPOActor(
        env.obs_dim_per_agent,
        2,
        hidden=tuple(ckpt_args.get("hidden_actor", [256, 128])),
    ).to(device)
    actor.load_state_dict(ckpt["actor"], strict=True)
    actor.train()

    critic = CentralCritic(
        env.state_dim,
        hidden=tuple(ckpt_args.get("hidden_critic", [256, 128])),
    ).to(device)
    if "critic" in ckpt:
        critic.load_state_dict(ckpt["critic"], strict=False)

    anchor_actor = MAPPOActor(
        env.obs_dim_per_agent,
        2,
        hidden=tuple(ckpt_args.get("hidden_actor", [256, 128])),
    ).to(device)
    anchor_actor.load_state_dict(ckpt["actor"], strict=True)
    anchor_actor.eval()
    for p in anchor_actor.parameters():
        p.requires_grad_(False)
    return actor, critic, anchor_actor


def guide_actions(env, guide):
    positions = np.array([ag.position for ag in env.agents])
    velocities = np.array([ag.get_velocity() for ag in env.agents])
    return guide.get_actions(positions, env.coord.e.copy(), velocities)


@torch.no_grad()
def actor_actions(actor, obs, device):
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    acts, _, _ = actor.act(obs_t, deterministic=True)
    return acts.cpu().numpy()


def collect_batch(env, actor, guide, args, device):
    obs_list, target_list = [], []
    obs, _state = env.reset()
    ep_success = []
    ep_len = []
    cur_len = 0
    rng = np.random.default_rng(args.seed + int(time.time()) % 100000)

    while len(obs_list) < args.batch_steps:
        label = guide_actions(env, guide)
        obs_list.append(obs.copy())
        target_list.append(label.copy())

        use_guide = rng.random() < args.behavior_guide_ratio
        if use_guide:
            action = label
        else:
            action = actor_actions(actor, obs, device)

        obs, _state, _rew, done, info = env.step(action)
        cur_len += 1
        if done:
            ep_success.append(float(info.get("captured", False)))
            ep_len.append(cur_len)
            cur_len = 0
            obs, _state = env.reset()

    obs_arr = np.asarray(obs_list, dtype=np.float32).reshape(-1, env.obs_dim_per_agent)
    target_arr = np.asarray(target_list, dtype=np.float32).reshape(-1, 2)
    stats = {
        "rollout_sr": float(np.mean(ep_success)) if ep_success else 0.0,
        "rollout_ep_len": float(np.mean(ep_len)) if ep_len else 0.0,
        "episodes": len(ep_success),
    }
    return obs_arr, target_arr, stats


@torch.no_grad()
def evaluate(env, actor, episodes, device):
    successes, lens, angle_errs, rings = [], [], [], []
    actor.eval()
    for ep in range(episodes):
        obs, _state = env.reset(seed=10000 + ep)
        done = False
        info = {}
        while not done:
            action = actor_actions(actor, obs, device)
            obs, _state, _rew, done, info = env.step(action)
        successes.append(float(info.get("captured", False)))
        lens.append(float(info.get("steps", 0)))
        angle_errs.append(float(info.get("mean_angle_err", 0.0)))
        rings.append(float(info.get("n_in_ring", 0)))
    actor.train()
    return {
        "success_rate": float(np.mean(successes)),
        "ep_len": float(np.mean(lens)),
        "angle_err": float(np.mean(angle_errs)),
        "n_in_ring": float(np.mean(rings)),
    }


def save_ckpt(path, actor, critic, opt, base_ckpt, args, best_sr, update):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({
        "actor": actor.state_dict(),
        "critic": critic.state_dict(),
        "opt_a": opt.state_dict(),
        "opt_c": base_ckpt.get("opt_c", {}),
        "rew_rms_mean": base_ckpt.get("rew_rms_mean", 0.0),
        "rew_rms_var": base_ckpt.get("rew_rms_var", 1.0),
        "rew_rms_count": base_ckpt.get("rew_rms_count", 1e-4),
        "args": {**base_ckpt.get("args", {}), **vars(args), "dagger_update": update},
        "total_steps": int(base_ckpt.get("total_steps", 0)),
        "best_eval_sr": float(best_sr),
        "jsrl_ep_count": int(base_ckpt.get("jsrl_ep_count", 0)),
    }, path)


def train(args):
    device = torch.device(args.device)
    os.makedirs(_resolve(args.save_dir), exist_ok=True)
    log_path = os.path.join(_resolve(args.save_dir), "train.log")
    log_f = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    base_ckpt = torch.load(_resolve(args.resume), map_location=device, weights_only=False)
    ckpt_args = base_ckpt.get("args", {})
    low_ckpt = args.low_ckpt or ckpt_args.get("low_ckpt") or "low_near/v5_direct_thrust/checkpoints/best.pth"
    low_nn = load_v5_nn(_resolve(low_ckpt), device)

    env = make_env(args, ckpt_args, low_nn, device, args.seed)
    eval_env = make_env(args, ckpt_args, low_nn, device, args.seed + 9999)
    actor, critic, anchor_actor = load_models(args, base_ckpt, env, device)
    opt = optim.Adam(actor.parameters(), lr=args.lr, eps=1e-5)

    guide = RingAssignmentGuidePolicy(
        env.N,
        env.dc,
        env.subgoal_range,
        n_offsets=int(ckpt_args.get("ring_guide_offsets", 24)),
        damping=float(ckpt_args.get("ring_guide_damping", 0.35)),
        spread_gain=float(ckpt_args.get("ring_guide_spread_gain", 0.2)),
    )

    best_sr = float(base_ckpt.get("best_eval_sr", 0.0))
    log(f"[init] resume={args.resume} base_best={best_sr:.2f} low={low_ckpt}")
    log(f"[env] progress={args.curriculum_progress:.3f} batch_steps={args.batch_steps} behavior_guide_ratio={args.behavior_guide_ratio}")

    for update in range(1, args.updates + 1):
        obs_np, target_np, rollout = collect_batch(env, actor, guide, args, device)
        obs_t = torch.tensor(obs_np, dtype=torch.float32, device=device)
        target_t = torch.tensor(target_np, dtype=torch.float32, device=device)

        idx = np.arange(obs_np.shape[0])
        losses = []
        for _ in range(args.epochs):
            np.random.shuffle(idx)
            for start in range(0, len(idx), args.minibatch_size):
                mb = idx[start:start + args.minibatch_size]
                _dist, mu = actor(obs_t[mb])
                pred = torch.tanh(mu)
                guide_loss = nn.functional.mse_loss(pred, target_t[mb])
                if args.anchor_coef > 0:
                    with torch.no_grad():
                        _anchor_dist, anchor_mu = anchor_actor(obs_t[mb])
                        anchor_pred = torch.tanh(anchor_mu)
                    anchor_loss = nn.functional.mse_loss(pred, anchor_pred)
                    loss = guide_loss + args.anchor_coef * anchor_loss
                else:
                    loss = guide_loss
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), args.max_grad_norm)
                opt.step()
                losses.append(float(loss.item()))

        if update % args.eval_interval == 0 or update == args.updates:
            ev = evaluate(eval_env, actor, args.eval_episodes, device)
            log(
                f"[upd {update:04d}] loss={np.mean(losses):.5f} "
                f"roll_sr={rollout['rollout_sr']:.2f} ev_sr={ev['success_rate']:.2f} "
                f"ev_len={ev['ep_len']:.1f} ring={ev['n_in_ring']:.2f} angle={ev['angle_err']:.2f}"
            )
            if ev["success_rate"] >= best_sr:
                best_sr = ev["success_rate"]
                save_ckpt(os.path.join(_resolve(args.save_dir), "best.pth"), actor, critic, opt, base_ckpt, args, best_sr, update)
                log(f"  [save] best sr={best_sr:.2f}")
        else:
            log(f"[upd {update:04d}] loss={np.mean(losses):.5f} roll_sr={rollout['rollout_sr']:.2f}")

        save_ckpt(os.path.join(_resolve(args.save_dir), "latest.pth"), actor, critic, opt, base_ckpt, args, best_sr, update)

    save_ckpt(os.path.join(_resolve(args.save_dir), "final.pth"), actor, critic, opt, base_ckpt, args, best_sr, args.updates)
    env.close()
    eval_env.close()
    log(f"DONE best_eval_sr={best_sr:.2f}")
    log_f.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", default="checkpoints/marl_n3_ring_bc_resume/best.pth")
    p.add_argument("--low-ckpt", default=None)
    p.add_argument("--save-dir", default="checkpoints/marl_n3_ring_dagger_fast")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--updates", type=int, default=40)
    p.add_argument("--batch-steps", type=int, default=512)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--behavior-guide-ratio", type=float, default=0.25)
    p.add_argument("--anchor-coef", type=float, default=0.0,
                   help="MSE regularization to the resume actor; useful for conservative DAgger")
    p.add_argument("--eval-interval", type=int, default=5)
    p.add_argument("--eval-episodes", type=int, default=20)
    p.add_argument("--curriculum-progress", type=float, default=0.2)
    p.add_argument("--n-pursuers", type=int, default=3)
    p.add_argument("--v-max-evader", type=float, default=0.72)
    p.add_argument("--evader-mode", default="simple")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
