#!/usr/bin/env python3
"""Opening-report aligned multi-pursuit evaluation and visualization.

This script produces figures that explicitly show the ideas from FINAL_CONTROL:
terrain perception, short-horizon target prediction, cooperative ring-slot
assignment, encirclement errors, and obstacle/allied safety distances.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Rectangle
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import load_v5_nn
from multi_agent_pursuit.env.multi_pursuit_env_v2 import MultiPursuitEnvV2
from multi_agent_pursuit.networks.mappo_actor_critic import MAPPOActor
from multi_agent_pursuit.training.guide_policy import (
    RingAssignmentGuidePolicy,
    TerrainPredictiveRingGuidePolicy,
)


COLORS = ["#2563eb", "#16a34a", "#dc2626", "#9333ea", "#f59e0b", "#0891b2"]


@dataclass
class StoryTrace:
    policy: str
    seed: int
    captured: bool
    high_steps: int
    pursuers: np.ndarray       # (T, N, 2), high-level sampled
    evader: np.ndarray         # (T, 2)
    pred_centers: np.ndarray   # (T, 2)
    slots: np.ndarray          # (T, N, 2)
    dist_err: np.ndarray       # (T,)
    angle_err: np.ndarray      # (T,)
    delta_d: np.ndarray        # (T,)
    delta_alpha: np.ndarray    # (T,)
    min_obs_clearance: np.ndarray
    min_pair_distance: np.ndarray
    uniformity: np.ndarray
    n_in_ring: np.ndarray
    obstacles: List[Dict[str, float]]

    @property
    def score(self) -> float:
        if len(self.dist_err) == 0:
            return 0.0
        return (
            (1000.0 if self.captured else 0.0)
            + 5.0 * float(self.n_in_ring[-1])
            + 2.0 * float(self.uniformity[-1])
            - float(self.angle_err[-1])
            - float(self.dist_err[-1])
            - 0.01 * self.high_steps
        )


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _env_kwargs(args, ckpt_args: Dict, low_nn, device):
    return dict(
        nn_policy=low_nn,
        device=device,
        n_pursuers=int(ckpt_args.get("n_pursuers", 3)),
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


def load_actor(ckpt, env, device):
    ckpt_args = ckpt.get("args", {})
    actor = MAPPOActor(env.obs_dim_per_agent, 2, hidden=tuple(ckpt_args.get("hidden_actor", [256, 128]))).to(device)
    actor.load_state_dict(ckpt["actor"], strict=True)
    actor.eval()
    return actor


def obstacle_dicts(env) -> List[Dict[str, float]]:
    return [
        {"cx": float(obs.cx), "cy": float(obs.cy), "w": float(obs.w), "h": float(obs.h)}
        for obs in getattr(env.coord, "obstacles", [])
    ]


def rect_dist(p, obs):
    dx = max(abs(float(p[0]) - obs["cx"]) - obs["w"] / 2.0, 0.0)
    dy = max(abs(float(p[1]) - obs["cy"]) - obs["h"] / 2.0, 0.0)
    return math.sqrt(dx * dx + dy * dy)


def min_obstacle_clearance(positions, obstacles):
    if not obstacles:
        return 999.0
    best = 999.0
    for p in positions:
        for obs in obstacles:
            best = min(best, rect_dist(p, obs))
    return float(best)


def min_pair_distance(positions):
    if len(positions) < 2:
        return 999.0
    best = 999.0
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            best = min(best, float(np.linalg.norm(positions[i] - positions[j])))
    return best


@torch.no_grad()
def actor_action(actor, obs, device):
    obs_t = torch.tensor(obs, dtype=torch.float32, device=device)
    a, _, _ = actor.act(obs_t, deterministic=True)
    return a.cpu().numpy()


def make_guide(policy_name, env, args):
    if policy_name == "terrain_pred_residual":
        return TerrainPredictiveRingGuidePolicy(
            n_pursuers=env.N,
            dc=env.dc,
            subgoal_range=env.subgoal_range,
            obstacles=env.coord.obstacles,
            world_size=env.world_size,
            n_offsets=args.n_offsets,
            prediction_horizon=args.prediction_horizon,
            prediction_blend=args.prediction_blend,
            clearance_margin=args.clearance_margin,
            bottleneck_bonus=args.bottleneck_bonus,
        )
    return RingAssignmentGuidePolicy(env.N, env.dc, env.subgoal_range, n_offsets=args.n_offsets)


def guide_action_and_debug(guide, env):
    positions = np.array([ag.position for ag in env.agents])
    velocities = np.array([ag.get_velocity() for ag in env.agents])
    if isinstance(guide, TerrainPredictiveRingGuidePolicy):
        acts = guide.get_actions(positions, env.coord.e.copy(), velocities, evader_vel=env.coord.ve.copy())
    else:
        acts = guide.get_actions(positions, env.coord.e.copy(), velocities)
        guide.last_predicted_center = env.coord.e.copy()
        guide.last_slots = guide._best_slots(positions, env.coord.e.copy())
    return acts, guide.last_predicted_center.copy(), guide.last_slots.copy()


def run_episode(env, actor, guide, args, seed: int) -> StoryTrace:
    obs, _state = env.reset(seed=seed)
    obstacles = obstacle_dicts(env)
    pursuer_frames, evader_frames, pred_frames, slot_frames = [], [], [], []
    dist_errs, angle_errs, delta_ds, delta_as = [], [], [], []
    clearances, pair_dists, unis, rings = [], [], [], []
    done = False
    info = {}

    while not done:
        guide_act, pred_center, slots = guide_action_and_debug(guide, env)
        if args.residual_alpha > 0:
            learned = actor_action(actor, obs, env.device)
            action = np.clip((1.0 - args.residual_alpha) * guide_act + args.residual_alpha * learned, -1.0, 1.0)
        else:
            action = guide_act
        obs, _state, _rewards, done, info = env.step(action)

        positions = np.array([ag.position.copy() for ag in env.agents])
        dists = np.linalg.norm(positions - env.coord.e[None, :], axis=1)
        pursuer_frames.append(positions)
        evader_frames.append(env.coord.e.copy())
        pred_frames.append(pred_center)
        slot_frames.append(slots)
        dist_errs.append(float(np.mean(np.abs(dists - env.dc))))
        angle_errs.append(float(info.get("mean_angle_err", 0.0)))
        delta_ds.append(float(info.get("delta_d", env.delta_d)))
        delta_as.append(float(info.get("delta_alpha", env.delta_alpha)))
        clearances.append(min_obstacle_clearance(positions, obstacles))
        pair_dists.append(min_pair_distance(positions))
        unis.append(float(info.get("uniformity", 0.0)))
        rings.append(float(info.get("n_in_ring", 0)))

    return StoryTrace(
        policy=args.policy,
        seed=seed,
        captured=bool(info.get("captured", False)),
        high_steps=int(info.get("steps", 0)),
        pursuers=np.asarray(pursuer_frames, dtype=np.float32),
        evader=np.asarray(evader_frames, dtype=np.float32),
        pred_centers=np.asarray(pred_frames, dtype=np.float32),
        slots=np.asarray(slot_frames, dtype=np.float32),
        dist_err=np.asarray(dist_errs, dtype=np.float32),
        angle_err=np.asarray(angle_errs, dtype=np.float32),
        delta_d=np.asarray(delta_ds, dtype=np.float32),
        delta_alpha=np.asarray(delta_as, dtype=np.float32),
        min_obs_clearance=np.asarray(clearances, dtype=np.float32),
        min_pair_distance=np.asarray(pair_dists, dtype=np.float32),
        uniformity=np.asarray(unis, dtype=np.float32),
        n_in_ring=np.asarray(rings, dtype=np.float32),
        obstacles=obstacles,
    )


def summarize(traces):
    if not traces:
        return {"episodes": 0}
    captured = np.asarray([bool(t.captured) for t in traces], dtype=np.float64)
    hs = np.asarray([float(t.high_steps) for t in traces], dtype=np.float64)
    fd = np.asarray([float(t.dist_err[-1]) for t in traces], dtype=np.float64)
    fa = np.asarray([float(t.angle_err[-1]) for t in traces], dtype=np.float64)
    fu = np.asarray([float(t.uniformity[-1]) for t in traces], dtype=np.float64)
    mc = np.asarray([float(np.min(t.min_obs_clearance)) for t in traces], dtype=np.float64)
    mp = np.asarray([float(np.min(t.min_pair_distance)) for t in traces], dtype=np.float64)
    n = len(traces)

    def _ms(x):
        m = float(np.mean(x))
        s = float(np.std(x, ddof=1)) if n > 1 else 0.0
        se = s / math.sqrt(n) if n > 1 else 0.0
        return m, s, se

    out = {"episodes": n}
    for name, arr in (
        ("success_rate", captured),
        ("high_steps", hs),
        ("final_distance_error", fd),
        ("final_angle_error", fa),
        ("final_uniformity", fu),
        ("min_obstacle_clearance", mc),
        ("min_pair_distance", mp),
    ):
        m, s, se = _ms(arr)
        out[f"mean_{name}" if name != "success_rate" else "success_rate"] = m
        out[f"std_{name}"] = s
        out[f"se_{name}"] = se
    out["seeds"] = [t.seed for t in traces]
    out["per_episode"] = {
        "captured": captured.tolist(),
        "high_steps": hs.tolist(),
        "final_distance_error": fd.tolist(),
        "final_angle_error": fa.tolist(),
        "final_uniformity": fu.tolist(),
        "min_obstacle_clearance": mc.tolist(),
        "min_pair_distance": mp.tolist(),
    }
    return out


def axis_limits(trace):
    pts = [trace.pursuers.reshape(-1, 2), trace.evader, trace.pred_centers, trace.slots.reshape(-1, 2)]
    corners = []
    for obs in trace.obstacles:
        x0, x1 = obs["cx"] - obs["w"] / 2, obs["cx"] + obs["w"] / 2
        y0, y1 = obs["cy"] - obs["h"] / 2, obs["cy"] + obs["h"] / 2
        corners.extend([[x0, y0], [x0, y1], [x1, y0], [x1, y1]])
    if corners:
        pts.append(np.asarray(corners, dtype=np.float32))
    pts = np.concatenate(pts, axis=0)
    lo, hi = pts.min(axis=0) - 1.8, pts.max(axis=0) + 1.8
    span = max(float((hi - lo).max()), 10.0)
    c = (lo + hi) / 2
    return c[0] - span / 2, c[0] + span / 2, c[1] - span / 2, c[1] + span / 2


def draw_obstacles(ax, obstacles):
    for obs in obstacles:
        ax.add_patch(Rectangle(
            (obs["cx"] - obs["w"] / 2, obs["cy"] - obs["h"] / 2),
            obs["w"], obs["h"],
            facecolor="#475569", edgecolor="#111827", linewidth=1.0, alpha=0.78, zorder=1,
        ))


def render_storyboard(trace: StoryTrace, out_path: str, dc: float, pp_radius: float = 1.5):
    t = np.arange(len(trace.dist_err))
    fig = plt.figure(figsize=(13, 10), dpi=150)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.0, 1.0])
    ax_traj = fig.add_subplot(gs[:, 0])
    ax_d = fig.add_subplot(gs[0, 1])
    ax_a = fig.add_subplot(gs[1, 1])

    ax_traj.set_aspect("equal", adjustable="box")
    ax_traj.set_xlim(*axis_limits(trace)[:2])
    ax_traj.set_ylim(*axis_limits(trace)[2:])
    ax_traj.grid(True, alpha=0.22)
    draw_obstacles(ax_traj, trace.obstacles)
    ax_traj.plot(trace.evader[:, 0], trace.evader[:, 1], color="#111827", lw=2.2, label="evader")
    ax_traj.plot(trace.pred_centers[:, 0], trace.pred_centers[:, 1], color="#f97316", lw=1.7, ls="--", label="predicted target")
    ax_traj.scatter(trace.evader[-1, 0], trace.evader[-1, 1], c="#111827", s=90, marker="*", zorder=5)
    ax_traj.scatter(trace.pred_centers[-1, 0], trace.pred_centers[-1, 1], c="#f97316", s=65, marker="x", zorder=5)
    ax_traj.add_patch(Circle(trace.evader[-1], dc, fill=False, ec="#64748b", ls="--", lw=1.4, label="current dc-ring"))
    ax_traj.add_patch(Circle(trace.pred_centers[-1], dc, fill=False, ec="#f97316", ls=":", lw=1.3, label="predicted dc-ring"))
    for i in range(trace.pursuers.shape[1]):
        p = trace.pursuers[:, i, :]
        c = COLORS[i % len(COLORS)]
        ax_traj.plot(p[:, 0], p[:, 1], color=c, lw=2.0, label=f"pursuer {i+1}")
        ax_traj.scatter(p[-1, 0], p[-1, 1], color=c, s=55, zorder=6)
        ax_traj.scatter(trace.slots[-1, i, 0], trace.slots[-1, i, 1], color=c, s=70, marker="D", edgecolor="#111827", zorder=6)
        ax_traj.plot(
            [p[-1, 0], trace.slots[-1, i, 0]],
            [p[-1, 1], trace.slots[-1, i, 1]],
            color=c, lw=1.1, ls=":", alpha=0.8,
        )
    ax_traj.set_title(
        f"Terrain-aware predictive encirclement | success={trace.captured} | high_steps={trace.high_steps}"
    )
    ax_traj.legend(loc="upper right", fontsize=8, framealpha=0.92)

    ax_d.plot(t, trace.dist_err, color="#2563eb", lw=2.0, label="mean |d_iT - dc|")
    ax_d.plot(t, trace.delta_d, color="#64748b", lw=1.5, ls="--", label="distance tolerance")
    ax_d.set_ylabel("distance error (m)")
    ax_d.set_title("Encirclement distance condition")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(fontsize=8)

    ax_a.plot(t, trace.angle_err, color="#dc2626", lw=2.0, label="mean angle error")
    ax_a.plot(t, trace.delta_alpha, color="#64748b", lw=1.5, ls="--", label="angle tolerance")
    ax_a2 = ax_a.twinx()
    ax_a2.plot(t, trace.min_obs_clearance, color="#16a34a", lw=1.7, label="min obstacle clearance")
    ax_a2.plot(t, trace.min_pair_distance - pp_radius, color="#f59e0b", lw=1.5, label="min pursuer clearance")
    ax_a.set_xlabel("high-level step")
    ax_a.set_ylabel("angle error (rad)")
    ax_a2.set_ylabel("safety clearance (m)")
    ax_a.set_title("Angle convergence and safety margins")
    ax_a.grid(True, alpha=0.25)
    lines1, labels1 = ax_a.get_legend_handles_labels()
    lines2, labels2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def render_story_gif(trace: StoryTrace, out_path: str, dc: float, fps: int, max_frames: int):
    n = len(trace.evader)
    stride = max(1, int(math.ceil(n / max_frames)))
    frames = list(range(0, n, stride))
    if frames[-1] != n - 1:
        frames.append(n - 1)

    fig, ax = plt.subplots(figsize=(7.5, 7.5), dpi=120)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(*axis_limits(trace)[:2])
    ax.set_ylim(*axis_limits(trace)[2:])
    ax.grid(True, alpha=0.2)
    draw_obstacles(ax, trace.obstacles)
    ev_line, = ax.plot([], [], color="#111827", lw=2.0)
    pred_line, = ax.plot([], [], color="#f97316", lw=1.5, ls="--")
    ev_dot = ax.scatter([], [], c="#111827", s=80, marker="*")
    pred_dot = ax.scatter([], [], c="#f97316", s=55, marker="x")
    ring = Circle((0, 0), dc, fill=False, ec="#64748b", lw=1.2, ls="--")
    pred_ring = Circle((0, 0), dc, fill=False, ec="#f97316", lw=1.1, ls=":")
    ax.add_patch(ring)
    ax.add_patch(pred_ring)
    p_lines, p_dots, slot_dots, assign_lines = [], [], [], []
    for i in range(trace.pursuers.shape[1]):
        c = COLORS[i % len(COLORS)]
        line, = ax.plot([], [], color=c, lw=2.0)
        dot = ax.scatter([], [], color=c, s=45)
        slot = ax.scatter([], [], color=c, s=55, marker="D", edgecolor="#111827")
        assign, = ax.plot([], [], color=c, lw=1.0, ls=":", alpha=0.8)
        p_lines.append(line)
        p_dots.append(dot)
        slot_dots.append(slot)
        assign_lines.append(assign)
    status = ax.text(0.02, 0.98, "", transform=ax.transAxes, va="top", fontsize=9)

    def update(k):
        f = frames[k]
        ev_line.set_data(trace.evader[: f + 1, 0], trace.evader[: f + 1, 1])
        pred_line.set_data(trace.pred_centers[: f + 1, 0], trace.pred_centers[: f + 1, 1])
        ev_dot.set_offsets(trace.evader[f])
        pred_dot.set_offsets(trace.pred_centers[f])
        ring.center = trace.evader[f]
        pred_ring.center = trace.pred_centers[f]
        for i in range(trace.pursuers.shape[1]):
            p = trace.pursuers[: f + 1, i, :]
            p_lines[i].set_data(p[:, 0], p[:, 1])
            p_dots[i].set_offsets(trace.pursuers[f, i])
            slot_dots[i].set_offsets(trace.slots[f, i])
            assign_lines[i].set_data(
                [trace.pursuers[f, i, 0], trace.slots[f, i, 0]],
                [trace.pursuers[f, i, 1], trace.slots[f, i, 1]],
            )
        status.set_text(
            f"step {f+1}/{n}\n"
            f"dist_err={trace.dist_err[f]:.2f}, angle_err={trace.angle_err[f]:.2f}\n"
            f"ring agents={int(trace.n_in_ring[f])}/{trace.pursuers.shape[1]}"
        )
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=fps))
    plt.close(fig)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", default="checkpoints/marl_n3_ring_bc_resume/best.pth")
    pa.add_argument("--low-ckpt", default=None)
    pa.add_argument("--out-dir", default="evaluation/opening_mult_pursuit_story")
    pa.add_argument("--policy", choices=["terrain_pred_residual", "ring_residual"], default="terrain_pred_residual")
    pa.add_argument("--episodes", type=int, default=20)
    pa.add_argument("--seed", type=int, default=13000)
    pa.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    pa.add_argument("--residual-alpha", type=float, default=0.2)
    pa.add_argument("--prediction-horizon", type=float, default=2.0)
    pa.add_argument("--prediction-blend", type=float, default=0.65)
    pa.add_argument("--clearance-margin", type=float, default=0.75)
    pa.add_argument("--bottleneck-bonus", type=float, default=0.35)
    pa.add_argument("--n-offsets", type=int, default=36)
    pa.add_argument("--curriculum-progress", type=float, default=None)
    pa.add_argument("--gif-fps", type=int, default=10)
    pa.add_argument("--gif-max-frames", type=int, default=180)
    pa.add_argument("--v-max-evader", type=float, default=0.65)
    pa.add_argument("--evader-mode", default="simple")
    args = pa.parse_args()

    os.makedirs(_resolve(args.out_dir), exist_ok=True)
    device = torch.device(args.device)
    ckpt = torch.load(_resolve(args.ckpt), map_location=device, weights_only=False)
    ckpt_args = ckpt.get("args", {})
    low_ckpt = args.low_ckpt or ckpt_args.get("low_ckpt") or "low_near/v5_direct_thrust/checkpoints/best.pth"
    low_nn = load_v5_nn(_resolve(low_ckpt), device)
    env_kwargs = _env_kwargs(args, ckpt_args, low_nn, device)
    denom = float(ckpt_args.get("curriculum_total_steps") or ckpt_args.get("total_steps") or 1)
    progress = float(args.curriculum_progress if args.curriculum_progress is not None else ckpt.get("total_steps", 0) / max(denom, 1.0))

    traces = []
    for ep in range(args.episodes):
        env = MultiPursuitEnvV2(**env_kwargs, seed=args.seed + ep)
        env.update_curriculum(progress)
        actor = load_actor(ckpt, env, device)
        guide = make_guide(args.policy, env, args)
        trace = run_episode(env, actor, guide, args, seed=args.seed + ep)
        traces.append(trace)
        env.close()
        print(
            f"{args.policy} ep={ep+1:03d}/{args.episodes} success={int(trace.captured)} "
            f"steps={trace.high_steps} dist_err={trace.dist_err[-1]:.2f} angle={trace.angle_err[-1]:.2f}",
            flush=True,
        )

    summary = {
        "_meta": {
            "policy": args.policy,
            "residual_alpha": args.residual_alpha,
            "prediction_horizon": args.prediction_horizon,
            "prediction_blend": args.prediction_blend,
            "ckpt": args.ckpt,
            "low_ckpt": low_ckpt,
            "curriculum_progress": progress,
        },
        args.policy: summarize(traces),
    }
    out_dir = _resolve(args.out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    best = max(traces, key=lambda tr: tr.score)
    render_storyboard(best, os.path.join(out_dir, "opening_storyboard.png"), dc=float(env_kwargs["dc"]))
    render_story_gif(
        best,
        os.path.join(out_dir, "opening_story.gif"),
        dc=float(env_kwargs["dc"]),
        fps=args.gif_fps,
        max_frames=args.gif_max_frames,
    )
    print(f"\nSaved story outputs to: {out_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
