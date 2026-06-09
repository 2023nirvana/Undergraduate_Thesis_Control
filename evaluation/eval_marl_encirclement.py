#!/usr/bin/env python3
"""Evaluate and visualize multi-agent encirclement policies.

The script compares a learned MAPPO actor against the APF and ring-assignment
guide policies in MultiPursuitEnvV2. It writes:
  - summary.json with aggregate metrics
  - training_curve.png parsed from train.log when available
  - one GIF + final-frame PNG per policy
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
from matplotlib.patches import Rectangle
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import load_v5_nn
from multi_agent_pursuit.env.multi_pursuit_env_v2 import MultiPursuitEnvV2
from multi_agent_pursuit.networks.mappo_actor_critic import MAPPOActor
from multi_agent_pursuit.training.guide_policy import (
    APFGuidePolicy,
    RingAssignmentGuidePolicy,
)


@dataclass
class EpisodeTrace:
    policy: str
    seed: int
    captured: bool
    steps: int
    total_reward: float
    final_min_dist: float
    final_mean_dist: float
    final_n_in_ring: int
    final_angle_err: float
    final_uniformity: float
    pursuers: np.ndarray  # (T, N, 2)
    evader: np.ndarray  # (T, 2)
    obstacles: List[Dict[str, float]]

    @property
    def score(self) -> float:
        return (
            (1000.0 if self.captured else 0.0)
            + 3.0 * self.final_n_in_ring
            + 2.0 * self.final_uniformity
            - self.final_angle_err
            - 0.05 * self.final_mean_dist
        )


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
        v_max_evader=float(ckpt_args.get("v_max_evader", 0.65)),
        evader_mode=str(ckpt_args.get("evader_mode", "simple")),
        dc=float(ckpt_args.get("dc", 3.0)),
        delta_alpha_start=float(ckpt_args.get("delta_alpha_start", 1.2)),
        delta_alpha_end=float(ckpt_args.get("delta_alpha_end", 0.4)),
        delta_d_start=float(ckpt_args.get("delta_d_start", 2.0)),
        delta_d_end=float(ckpt_args.get("delta_d_end", 0.8)),
        init_evader_min_dist=float(ckpt_args.get("init_evader_min_dist", 5.0)),
    )


def load_actor(ckpt, env, device) -> MAPPOActor:
    ckpt_args = ckpt.get("args", {})
    actor = MAPPOActor(
        env.obs_dim_per_agent,
        2,
        hidden=tuple(ckpt_args.get("hidden_actor", [256, 128])),
    ).to(device)
    actor.load_state_dict(ckpt["actor"], strict=True)
    actor.eval()
    return actor


def make_policy(policy: str, ckpt_args: Dict, env, actor: Optional[MAPPOActor], device, residual_alpha: float = 0.0):
    if policy == "learned":
        if actor is None:
            raise ValueError("learned policy requires an actor")

        def act(obs):
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                a, _, _ = actor.act(obs_t, deterministic=True)
            return a.cpu().numpy()

        return act

    if policy == "guided":
        if actor is None:
            raise ValueError("guided policy requires an actor")
        guide = RingAssignmentGuidePolicy(
            env.N,
            env.dc,
            env.subgoal_range,
            n_offsets=int(ckpt_args.get("ring_guide_offsets", 24)),
            damping=float(ckpt_args.get("ring_guide_damping", 0.35)),
            spread_gain=float(ckpt_args.get("ring_guide_spread_gain", 0.2)),
        )

        def act(obs):
            positions = np.array([ag.position for ag in env.agents])
            velocities = np.array([ag.get_velocity() for ag in env.agents])
            guide_action = guide.get_actions(positions, env.coord.e.copy(), velocities)
            if residual_alpha <= 0:
                return guide_action
            obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                learned_action, _, _ = actor.act(obs_t, deterministic=True)
            blended = (1.0 - residual_alpha) * guide_action + residual_alpha * learned_action.cpu().numpy()
            return np.clip(blended, -1.0, 1.0).astype(np.float32)

        return act

    if policy == "apf":
        guide = APFGuidePolicy(
            env.N,
            env.dc,
            env.subgoal_range,
            kr=float(ckpt_args.get("jsrl_kr", 4.5)),
            ka=float(ckpt_args.get("jsrl_ka", 2.0)),
            kb=float(ckpt_args.get("jsrl_kb", 1.5)),
        )
    elif policy == "ring":
        guide = RingAssignmentGuidePolicy(
            env.N,
            env.dc,
            env.subgoal_range,
            n_offsets=int(ckpt_args.get("ring_guide_offsets", 24)),
            damping=float(ckpt_args.get("ring_guide_damping", 0.35)),
            spread_gain=float(ckpt_args.get("ring_guide_spread_gain", 0.2)),
        )
    else:
        raise ValueError(f"unknown policy: {policy}")

    def act(_obs):
        positions = np.array([ag.position for ag in env.agents])
        velocities = np.array([ag.get_velocity() for ag in env.agents])
        return guide.get_actions(positions, env.coord.e.copy(), velocities)

    return act


def run_episode(env, policy_name: str, act_fn, seed: int) -> EpisodeTrace:
    obs, _state = env.reset(seed=seed)
    pursuer_frames = [np.array([ag.position.copy() for ag in env.agents])]
    evader_frames = [env.coord.e.copy()]
    total_reward = 0.0
    done = False
    info = {}
    obstacles = [
        {"cx": float(obs.cx), "cy": float(obs.cy), "w": float(obs.w), "h": float(obs.h)}
        for obs in getattr(env.coord, "obstacles", [])
    ]

    while not done:
        actions = act_fn(obs)
        obs, _state, rewards, done, info = env.step(actions)
        total_reward += float(np.mean(rewards))
        low_p = info.get("sub_traj_p", [])
        low_e = info.get("sub_traj_e", [])
        for k in range(len(low_e)):
            pursuer_frames.append(np.array([low_p[i][k] for i in range(env.N)]))
            evader_frames.append(np.array(low_e[k]))

    return EpisodeTrace(
        policy=policy_name,
        seed=seed,
        captured=bool(info.get("captured", False)),
        steps=int(info.get("steps", 0)),
        total_reward=total_reward,
        final_min_dist=float(info.get("min_dist", math.nan)),
        final_mean_dist=float(info.get("mean_dist", math.nan)),
        final_n_in_ring=int(info.get("n_in_ring", 0)),
        final_angle_err=float(info.get("mean_angle_err", math.nan)),
        final_uniformity=float(info.get("uniformity", math.nan)),
        pursuers=np.asarray(pursuer_frames, dtype=np.float32),
        evader=np.asarray(evader_frames, dtype=np.float32),
        obstacles=obstacles,
    )


def summarize(traces: List[EpisodeTrace]) -> Dict:
    if not traces:
        return {"episodes": 0}

    def _arr(key):
        return np.asarray([getattr(t, key) for t in traces], dtype=np.float64)

    captured = np.asarray([bool(t.captured) for t in traces], dtype=np.float64)
    steps = _arr("steps")
    reward = _arr("total_reward")
    fmd = _arr("final_min_dist")
    fmnd = _arr("final_mean_dist")
    fnring = _arr("final_n_in_ring")
    fang = _arr("final_angle_err")
    funi = _arr("final_uniformity")
    n = len(traces)

    def _mean_se(x):
        m = float(np.mean(x))
        s = float(np.std(x, ddof=1)) if n > 1 else 0.0
        return m, s, s / math.sqrt(n) if n > 1 else 0.0

    sr_m, sr_s, sr_se = _mean_se(captured)
    st_m, st_s, st_se = _mean_se(steps)
    rw_m, rw_s, rw_se = _mean_se(reward)
    fmd_m, fmd_s, fmd_se = _mean_se(fmd)
    fmnd_m, fmnd_s, fmnd_se = _mean_se(fmnd)
    fnr_m, fnr_s, fnr_se = _mean_se(fnring)
    fan_m, fan_s, fan_se = _mean_se(fang)
    fun_m, fun_s, fun_se = _mean_se(funi)

    return {
        "episodes": n,
        "success_rate": sr_m,
        "success_rate_std": sr_s,
        "success_rate_se": sr_se,
        "mean_high_steps": st_m,
        "std_high_steps": st_s,
        "se_high_steps": st_se,
        "mean_reward": rw_m,
        "std_reward": rw_s,
        "se_reward": rw_se,
        "mean_final_min_dist": fmd_m,
        "std_final_min_dist": fmd_s,
        "se_final_min_dist": fmd_se,
        "mean_final_mean_dist": fmnd_m,
        "std_final_mean_dist": fmnd_s,
        "se_final_mean_dist": fmnd_se,
        "mean_final_n_in_ring": fnr_m,
        "std_final_n_in_ring": fnr_s,
        "se_final_n_in_ring": fnr_se,
        "mean_final_angle_err": fan_m,
        "std_final_angle_err": fan_s,
        "se_final_angle_err": fan_se,
        "mean_final_uniformity": fun_m,
        "std_final_uniformity": fun_s,
        "se_final_uniformity": fun_se,
        "seeds": [t.seed for t in traces],
        "per_episode": {
            "captured": captured.tolist(),
            "steps": steps.tolist(),
            "total_reward": reward.tolist(),
            "final_min_dist": fmd.tolist(),
            "final_mean_dist": fmnd.tolist(),
            "final_n_in_ring": fnring.tolist(),
            "final_angle_err": fang.tolist(),
            "final_uniformity": funi.tolist(),
        },
    }


def _axis_limits(trace: EpisodeTrace, margin: float = 2.0):
    pts = [trace.pursuers.reshape(-1, 2), trace.evader.reshape(-1, 2)]
    if trace.obstacles:
        corners = []
        for obs in trace.obstacles:
            x0, x1 = obs["cx"] - obs["w"] / 2.0, obs["cx"] + obs["w"] / 2.0
            y0, y1 = obs["cy"] - obs["h"] / 2.0, obs["cy"] + obs["h"] / 2.0
            corners.extend([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
        pts.append(np.asarray(corners, dtype=np.float32))
    pts = np.concatenate(pts, axis=0)
    lo = pts.min(axis=0) - margin
    hi = pts.max(axis=0) + margin
    span = max(float((hi - lo).max()), 8.0)
    center = (lo + hi) / 2.0
    return center[0] - span / 2, center[0] + span / 2, center[1] - span / 2, center[1] + span / 2


def draw_obstacles(ax, obstacles: List[Dict[str, float]]):
    for obs in obstacles:
        rect = Rectangle(
            (obs["cx"] - obs["w"] / 2.0, obs["cy"] - obs["h"] / 2.0),
            obs["w"],
            obs["h"],
            facecolor="#475569",
            edgecolor="#1f2937",
            linewidth=1.1,
            alpha=0.78,
            zorder=1,
        )
        ax.add_patch(rect)


def render_static(trace: EpisodeTrace, out_path: str, dc: float):
    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#f59e0b", "#0891b2"]
    fig, ax = plt.subplots(figsize=(8, 8), dpi=160)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*_axis_limits(trace)[:2])
    ax.set_ylim(*_axis_limits(trace)[2:])
    ax.grid(True, alpha=0.22)
    draw_obstacles(ax, trace.obstacles)
    ax.set_title(
        f"{trace.policy}: {'success' if trace.captured else 'failed'} | "
        f"steps={trace.steps}, ring={trace.final_n_in_ring}, "
        f"angle_err={trace.final_angle_err:.2f}"
    )
    ev = trace.evader
    ax.plot(ev[:, 0], ev[:, 1], color="#111827", lw=2.0, label="evader")
    ax.scatter(ev[-1, 0], ev[-1, 1], c="#111827", s=75, marker="*", zorder=5)
    ax.add_patch(Circle(ev[-1], dc, fill=False, ls="--", lw=1.5, ec="#64748b", alpha=0.9))
    for i in range(trace.pursuers.shape[1]):
        p = trace.pursuers[:, i, :]
        c = colors[i % len(colors)]
        ax.plot(p[:, 0], p[:, 1], color=c, lw=2.0, label=f"pursuer {i+1}")
        ax.scatter(p[-1, 0], p[-1, 1], color=c, s=55, zorder=5)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def render_gif(trace: EpisodeTrace, out_path: str, dc: float, fps: int, max_frames: int):
    colors = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#f59e0b", "#0891b2"]
    n_frames = len(trace.evader)
    stride = max(1, int(math.ceil(n_frames / max_frames)))
    frames = list(range(0, n_frames, stride))
    if frames[-1] != n_frames - 1:
        frames.append(n_frames - 1)

    fig, ax = plt.subplots(figsize=(7, 7), dpi=120)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*_axis_limits(trace)[:2])
    ax.set_ylim(*_axis_limits(trace)[2:])
    ax.grid(True, alpha=0.2)
    ax.set_title(f"{trace.policy} encirclement")
    draw_obstacles(ax, trace.obstacles)

    ev_line, = ax.plot([], [], color="#111827", lw=2.0)
    ev_dot = ax.scatter([], [], c="#111827", s=70, marker="*")
    ring = Circle((0, 0), dc, fill=False, ls="--", lw=1.2, ec="#64748b", alpha=0.85)
    ax.add_patch(ring)
    p_lines = []
    p_dots = []
    for i in range(trace.pursuers.shape[1]):
        c = colors[i % len(colors)]
        line, = ax.plot([], [], color=c, lw=2.0)
        dot = ax.scatter([], [], color=c, s=45)
        p_lines.append(line)
        p_dots.append(dot)
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9)

    def update(frame_idx):
        f = frames[frame_idx]
        ev = trace.evader[: f + 1]
        ev_line.set_data(ev[:, 0], ev[:, 1])
        ev_dot.set_offsets(trace.evader[f])
        ring.center = trace.evader[f]
        for i, line in enumerate(p_lines):
            p = trace.pursuers[: f + 1, i, :]
            line.set_data(p[:, 0], p[:, 1])
            p_dots[i].set_offsets(trace.pursuers[f, i, :])
        status.set_text(
            f"frame={f}/{n_frames-1}\n"
            f"{'success' if trace.captured else 'running/final'} | high_steps={trace.steps}"
        )
        return [ev_line, ev_dot, ring, status, *p_lines, *p_dots]

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def plot_training_curve(train_log: str, out_path: str):
    if not train_log or not os.path.exists(train_log):
        return False
    upd, sr, eval_step, eval_sr = [], [], [], []
    last_step = None
    upd_re = re.compile(r"\[upd\s+(\d+)\s+step\s+(\d+)\].*sr=([0-9.]+)")
    ev_re = re.compile(r"\[eval\]\s+sr=([0-9.]+)")
    with open(train_log, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = upd_re.search(line)
            if m:
                upd.append(int(m.group(1)))
                last_step = int(m.group(2))
                sr.append(float(m.group(3)))
            m = ev_re.search(line)
            if m and last_step is not None:
                eval_step.append(last_step)
                eval_sr.append(float(m.group(1)))
    if not upd and not eval_step:
        return False

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    if upd:
        ax.plot(upd, sr, lw=1.6, label="rollout success rate (50 ep buffer)")
    if eval_step:
        ax.plot(np.array(eval_step) / 1024.0, eval_sr, "o-", lw=1.8, label="deterministic eval")
    ax.set_xlabel("update")
    ax.set_ylabel("success rate")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return True


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", default="checkpoints/marl_n3_ring_bc_resume/best.pth")
    pa.add_argument("--low-ckpt", default=None)
    pa.add_argument("--out-dir", default="evaluation/marl_encirclement_ring")
    pa.add_argument("--episodes", type=int, default=20)
    pa.add_argument("--seed", type=int, default=12000)
    pa.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pa.add_argument("--policies", nargs="+", default=["learned", "apf", "ring"])
    pa.add_argument("--residual-alpha", type=float, default=0.0,
                    help="for policy=guided, blend action=(1-alpha)*ring_guide + alpha*learned_actor")
    pa.add_argument("--curriculum-progress", type=float, default=None)
    pa.add_argument("--gif-fps", type=int, default=12)
    pa.add_argument("--gif-max-frames", type=int, default=220)
    pa.add_argument("--n-pursuers", type=int, default=3)
    args = pa.parse_args()

    os.makedirs(_resolve(args.out_dir), exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(_resolve(args.ckpt), map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    low_ckpt = args.low_ckpt or ckpt_args.get("low_ckpt") or "low_near/v5_direct_thrust/checkpoints/best.pth"
    low_nn = load_v5_nn(_resolve(low_ckpt), device)

    env_kwargs = _env_kwargs(args, ckpt_args, low_nn, device)
    if args.curriculum_progress is None:
        denom = float(ckpt_args.get("curriculum_total_steps") or ckpt_args.get("total_steps") or 1)
        progress = float(ckpt.get("total_steps", 0)) / max(denom, 1.0)
    else:
        progress = args.curriculum_progress

    all_summary: Dict[str, Dict] = {
        "_meta": {
            "ckpt": args.ckpt,
            "low_ckpt": low_ckpt,
            "checkpoint_total_steps": int(ckpt.get("total_steps", 0)),
            "checkpoint_best_eval_sr": float(ckpt.get("best_eval_sr", 0.0)),
            "curriculum_progress": float(progress),
            "episodes_per_policy": int(args.episodes),
        }
    }

    representative: Dict[str, EpisodeTrace] = {}
    for policy_name in args.policies:
        env = MultiPursuitEnvV2(**env_kwargs, seed=args.seed)
        env.update_curriculum(progress)
        actor = load_actor(ckpt, env, device) if policy_name in ("learned", "guided") else None
        act_fn = make_policy(policy_name, ckpt_args, env, actor, device, residual_alpha=args.residual_alpha)
        traces = []
        for ep in range(args.episodes):
            trace = run_episode(env, policy_name, act_fn, args.seed + ep)
            traces.append(trace)
            print(
                f"{policy_name:7s} ep={ep+1:03d}/{args.episodes} "
                f"success={int(trace.captured)} steps={trace.steps} "
                f"ring={trace.final_n_in_ring} angle={trace.final_angle_err:.2f}",
                flush=True,
            )
        env.close()
        all_summary[policy_name] = summarize(traces)
        representative[policy_name] = max(traces, key=lambda t: t.score)

    out_dir = _resolve(args.out_dir)
    summary_path = os.path.join(out_dir, "summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_summary, f, indent=2, ensure_ascii=False)

    train_log = os.path.join(os.path.dirname(_resolve(args.ckpt)), "train.log")
    plot_training_curve(train_log, os.path.join(out_dir, "training_curve.png"))

    dc = float(env_kwargs["dc"])
    for name, trace in representative.items():
        render_static(trace, os.path.join(out_dir, f"{name}_trajectory_final.png"), dc)
        render_gif(
            trace,
            os.path.join(out_dir, f"{name}_trajectory.gif"),
            dc,
            fps=args.gif_fps,
            max_frames=args.gif_max_frames,
        )

    print(f"\nSaved outputs to: {out_dir}")
    print(json.dumps(all_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
