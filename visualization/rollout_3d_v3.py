#!/usr/bin/env python3
"""Roll out a few episodes of the 3D V3 direct-thrust controller and
render a polished trajectory figure for the thesis (Chapter 3).

Layout: 3D trajectories on the left (spans 2 rows); on the right four
small panels: XY top view, XZ side view, distance(t), speed(t).
"""
import os, sys, argparse
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from core.environment.low_level_env_3d_v3_direct_thrust import LowLevelAUV3DEnvV3DirectThrust


class GaussianActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(128, 64)):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.actor_body = nn.Sequential(*layers)
        self.mu_head = nn.Linear(prev, act_dim)
        self.log_std = nn.Parameter(torch.ones(act_dim) * -0.5)
        c = []
        prev = obs_dim
        for h in hidden:
            c += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.critic = nn.Sequential(*c, nn.Linear(prev, 1))


def load_model(ckpt, device):
    d = torch.load(ckpt, map_location=device, weights_only=False)
    obs_dim = int(d.get("obs_dim", 10))
    act_dim = int(d.get("act_dim", 8))
    state = d["model"]
    hidden = []
    i = 0
    while f"actor_body.{i}.weight" in state:
        hidden.append(int(state[f"actor_body.{i}.weight"].shape[0]))
        i += 2
    m = GaussianActorCritic(obs_dim, act_dim, tuple(hidden)).to(device)
    m.load_state_dict(state)
    m.eval()
    return m


def rollout_one(env, model, device, seed):
    obs, _ = env.reset(seed=seed)
    pos0 = np.asarray(env.inner.dynamics.eta[:3]).copy()
    target = np.asarray(env.inner.target_state[:3]).copy()
    traj = [pos0]
    speeds = [float(np.linalg.norm(env.inner.dynamics.nu[:3]))]
    dists = [float(np.linalg.norm(pos0 - target))]
    times = [0.0]
    done = False
    t = 0.0
    while not done:
        with torch.no_grad():
            x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).to(device).unsqueeze(0)
            mu = model.mu_head(model.actor_body(x))
            a = torch.tanh(mu)
        obs, r, term, trunc, info = env.step(a.cpu().numpy()[0])
        p = np.asarray(env.inner.dynamics.eta[:3]).copy()
        v = float(np.linalg.norm(env.inner.dynamics.nu[:3]))
        traj.append(p)
        speeds.append(v)
        dists.append(float(np.linalg.norm(p - target)))
        t += float(env.inner.dt)
        times.append(t)
        done = bool(term or trunc)
    return {
        "traj": np.asarray(traj),
        "target": target,
        "dists": np.asarray(dists),
        "speeds": np.asarray(speeds),
        "times": np.asarray(times),
        "success": bool(dists[-1] < env.reach_threshold),
        "final_err": float(dists[-1]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(args.ckpt, device)
    env = LowLevelAUV3DEnvV3DirectThrust(seed=args.seed)

    episodes = [rollout_one(env, model, device, seed=args.seed + i * 17)
                for i in range(args.n)]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    fig = plt.figure(figsize=(13.5, 7.0))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.45, 1.0, 1.0],
                          hspace=0.34, wspace=0.32)
    ax3d = fig.add_subplot(gs[:, 0], projection="3d")
    ax_xy = fig.add_subplot(gs[0, 1])
    ax_xz = fig.add_subplot(gs[0, 2])
    ax_d = fig.add_subplot(gs[1, 1])
    ax_v = fig.add_subplot(gs[1, 2])

    cmap = plt.get_cmap("viridis", max(args.n, 4))
    for i, ep in enumerate(episodes):
        c = cmap(i)
        traj = ep["traj"]; tgt = ep["target"]
        ax3d.plot(traj[:, 0], traj[:, 1], traj[:, 2],
                  color=c, lw=1.9, alpha=0.95, solid_capstyle="round",
                  label=f"ep{i+1}: {'OK' if ep['success'] else 'fail'}, "
                        f"err={ep['final_err']:.3f} m")
        ax3d.scatter([traj[0, 0]], [traj[0, 1]], [traj[0, 2]],
                     color=c, marker="o", s=44, edgecolor="black",
                     linewidth=0.6, zorder=5)
        ax3d.scatter([tgt[0]], [tgt[1]], [tgt[2]],
                     color=c, marker="*", s=150, edgecolor="black",
                     linewidth=0.5, zorder=6)
        ax_xy.plot(traj[:, 0], traj[:, 1], color=c, lw=1.6, alpha=0.95)
        ax_xy.scatter([traj[0, 0]], [traj[0, 1]], color=c, marker="o",
                      s=26, edgecolor="black", linewidth=0.4, zorder=5)
        ax_xy.scatter([tgt[0]], [tgt[1]], color=c, marker="*",
                      s=120, edgecolor="black", linewidth=0.4, zorder=6)
        ax_xz.plot(traj[:, 0], traj[:, 2], color=c, lw=1.6, alpha=0.95)
        ax_xz.scatter([traj[0, 0]], [traj[0, 2]], color=c, marker="o",
                      s=26, edgecolor="black", linewidth=0.4, zorder=5)
        ax_xz.scatter([tgt[0]], [tgt[2]], color=c, marker="*",
                      s=120, edgecolor="black", linewidth=0.4, zorder=6)
        ax_d.plot(ep["times"], ep["dists"], color=c, lw=1.5, alpha=0.95)
        ax_v.plot(ep["times"], ep["speeds"], color=c, lw=1.5, alpha=0.95)

    ax3d.set_xlabel("X (m)"); ax3d.set_ylabel("Y (m)"); ax3d.set_zlabel("Z / depth (m)")
    ax3d.set_title("(a) 3D trajectories", pad=4)
    ax3d.invert_zaxis()
    ax3d.view_init(elev=22, azim=-58)
    try:
        ax3d.set_box_aspect((1.0, 1.0, 0.65))
    except Exception:
        pass
    ax3d.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), framealpha=0.85)

    ax_xy.set_xlabel("X (m)"); ax_xy.set_ylabel("Y (m)")
    ax_xy.set_title("(b) Top view (X-Y)")
    ax_xy.set_aspect("equal", "datalim")

    ax_xz.set_xlabel("X (m)"); ax_xz.set_ylabel("Z / depth (m)")
    ax_xz.set_title("(c) Side view (X-Z)")
    ax_xz.invert_yaxis()

    ax_d.set_xlabel("Time (s)"); ax_d.set_ylabel("Distance to target (m)")
    ax_d.set_title("(d) Distance to target")
    ax_d.axhline(env.reach_threshold, ls="--", color="#444", alpha=0.7, lw=1.0)
    ax_d.text(ax_d.get_xlim()[1] * 0.985, env.reach_threshold,
              f" reach = {env.reach_threshold:.2f} m",
              ha="right", va="bottom", color="#444", fontsize=8)
    ax_d.set_ylim(bottom=0.0)

    ax_v.set_xlabel("Time (s)"); ax_v.set_ylabel("Linear speed (m/s)")
    ax_v.set_title("(e) Body-frame speed magnitude")
    ax_v.set_ylim(bottom=0.0)

    succ = sum(1 for e in episodes if e["success"])
    mean_err = float(np.mean([e["final_err"] for e in episodes]))
    fig.suptitle(
        f"3D direct-thrust low-level controller rollouts: "
        f"{succ}/{len(episodes)} success, mean final error = {mean_err:.3f} m",
        fontsize=12.5, y=1.0,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output}; success {succ}/{len(episodes)}; "
          f"final errs {[round(e['final_err'], 3) for e in episodes]}")


if __name__ == "__main__":
    main()
