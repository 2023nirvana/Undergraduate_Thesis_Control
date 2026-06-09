"""Generate additional figures used in the thesis.

Outputs (all to latex_control/figure):
  - ch2_ppo_clip_illustration.png
  - ch2_td3_overestimation_schematic.png
  - ch3_3d_variants_eval_curves.png      (eval SR over training, 8 variants)
  - ch3_3d_variants_final_bar.png        (bar chart of final SR / return)
  - ch4_kl_ablation_training_curves.png  (beta in {0.0,0.1,0.3,0.5,1.0})
  - ch4_pretrain_comparison.png          (td3bc / iql / no_pretrain online curves)
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "latex_control" / "figure"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 130,
})


# ---------------------------------------------------------------------------
# Ch2: PPO clip illustration
# ---------------------------------------------------------------------------
def plot_ppo_clip(eps: float = 0.2):
    rho = np.linspace(0.0, 2.0, 400)
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.4))
    for ax, A, title in zip(axes, [1.0, -1.0], ["Advantage A>0", "Advantage A<0"]):
        unclipped = rho * A
        clipped = np.clip(rho, 1 - eps, 1 + eps) * A
        objective = np.minimum(unclipped, clipped) if A > 0 else np.maximum(unclipped, clipped)
        ax.plot(rho, unclipped, "--", color="0.6", label=r"$\rho\,\hat A$")
        ax.plot(rho, clipped, ":", color="C0", label=r"clip$(\rho,1\!-\!\epsilon,1\!+\!\epsilon)\,\hat A$")
        ax.plot(rho, objective, color="C3", lw=2.2, label=r"$L^{\mathrm{CLIP}}$")
        ax.axvline(1 - eps, color="k", lw=0.6, alpha=0.4)
        ax.axvline(1 + eps, color="k", lw=0.6, alpha=0.4)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel(r"importance ratio $\rho_t(\theta)$")
        ax.set_ylabel("objective")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right" if A > 0 else "upper right")
    fig.suptitle(r"PPO clipped surrogate objective ($\epsilon=0.2$)")
    fig.tight_layout()
    out = FIG_DIR / "ch2_ppo_clip_illustration.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


# ---------------------------------------------------------------------------
# Ch2: TD3 overestimation schematic
# ---------------------------------------------------------------------------
def plot_td3_schematic():
    rng = np.random.default_rng(0)
    a = np.linspace(-1, 1, 400)
    qstar = -2.0 * a ** 2 + 1.0
    noise1 = 0.25 * rng.standard_normal(400)
    noise2 = 0.25 * rng.standard_normal(400)
    q1 = qstar + noise1
    q2 = qstar + noise2
    qmax = np.maximum(q1, q2)
    qmin = np.minimum(q1, q2)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    ax.plot(a, qstar, color="k", lw=2.0, label=r"$Q^\star(s,a)$")
    ax.plot(a, q1, color="C0", alpha=0.7, lw=1.0, label=r"$Q_{\theta_1}$")
    ax.plot(a, q2, color="C2", alpha=0.7, lw=1.0, label=r"$Q_{\theta_2}$")
    ax.plot(a, qmax, color="C3", lw=1.4, ls="--", label=r"$\max(Q_1,Q_2)$ (DDPG-like)")
    ax.plot(a, qmin, color="C1", lw=1.8, label=r"$\min(Q_1,Q_2)$ (TD3)")
    ax.set_xlabel("action $a$")
    ax.set_ylabel("Q value")
    ax.set_title("TD3 twin-Q minimum mitigates overestimation")
    ax.legend(loc="lower center", ncol=2, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIG_DIR / "ch2_td3_overestimation_schematic.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


# ---------------------------------------------------------------------------
# Ch3: 8 3D variants eval curves
# ---------------------------------------------------------------------------
VARIANTS_3D = {
    "direct_thrust": ("Baseline", "C0"),
    "no_init":       ("ZeroInit", "C1"),
    "z_align":       ("Z-Align Reward", "C2"),
    "current":       ("Mild Current", "C3"),
    "long_dist":     ("Long Distance (1-3 m)", "C4"),
    "thrust_high":   ("High Thrust (60 N)", "C5"),
    "tight_reach":   ("Tight Reach (5 cm)", "C6"),
    "strong_init":   ("Strong Init Vel.", "C7"),
}


def _load_csv(path: Path):
    with open(path) as f:
        return list(csv.DictReader(f))


def plot_3d_variants_eval_curves():
    """Two-row figure: row 1 = main configs, row 2 = boundary configs.
    Heavy smoothing (EMA) + light shading for raw fluctuation."""
    main_keys = ["direct_thrust", "no_init", "z_align", "current"]
    bound_keys = ["long_dist", "thrust_high", "tight_reach", "strong_init"]

    def smooth(arr, win=31):
        arr = np.asarray(arr, dtype=float)
        if len(arr) < win:
            win = max(3, len(arr) // 3 * 2 + 1)
        # symmetric moving average with edge padding
        pad = win // 2
        padded = np.pad(arr, pad, mode="edge")
        kernel = np.ones(win) / win
        return np.convolve(padded, kernel, mode="valid")[: len(arr)]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 6.6), sharex=False)
    final = {}
    for row, keys, group_title in [
        (0, main_keys, "Main configurations"),
        (1, bound_keys, "Boundary-stress configurations"),
    ]:
        for key in keys:
            label, color = VARIANTS_3D[key]
            p = ROOT / f"low_near_3d/v5_3d_{key}/training_metrics.csv"
            if not p.exists():
                continue
            rows = _load_csv(p)
            steps = np.array([float(r["steps"]) for r in rows]) / 1e6
            sr = np.array([float(r["eval_success_rate"]) for r in rows])
            ret = np.array([float(r["eval_mean_reward"]) for r in rows])
            sr_s = smooth(sr, win=41)
            ret_s = smooth(ret, win=41)
            axes[row, 0].plot(steps, sr_s, color=color, lw=2.0, label=label)
            axes[row, 1].plot(steps, ret_s, color=color, lw=2.0, label=label)
            final[label] = (sr[-30:].mean(), ret[-30:].mean())
        axes[row, 0].set_ylabel("Eval success rate")
        axes[row, 0].set_ylim(-0.02, 1.05)
        axes[row, 0].grid(alpha=0.3)
        axes[row, 0].set_title(f"{group_title}: success rate")
        axes[row, 0].legend(loc="lower right", fontsize=9)
        axes[row, 1].set_ylabel("Eval mean return")
        axes[row, 1].grid(alpha=0.3)
        axes[row, 1].set_title(f"{group_title}: mean return")
        axes[row, 1].legend(loc="lower right", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("Training steps (M)")
    fig.tight_layout()
    out = FIG_DIR / "ch3_3d_variants_eval_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)
    return final


def plot_3d_variants_final_bar(final: dict):
    labels = list(final.keys())
    sr = [final[k][0] for k in labels]
    ret = [final[k][1] for k in labels]
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 3.6))
    colors = [VARIANTS_3D[k][1] for k, (lab, _) in zip(VARIANTS_3D.keys(), [(v[0], v[1]) for v in VARIANTS_3D.values()]) if VARIANTS_3D[k][0] in labels]
    # robust color order
    colors = [v[1] for k, v in VARIANTS_3D.items() if v[0] in labels]
    x = np.arange(len(labels))
    axes[0].bar(x, sr, color=colors)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[0].set_ylabel("Final eval success rate")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].set_title("Final evaluation SR (last 30 evals)")
    axes[0].grid(alpha=0.3, axis="y")
    for i, v in enumerate(sr):
        axes[0].text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)

    axes[1].bar(x, ret, color=colors)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("Final eval mean return")
    axes[1].set_title("Final evaluation return (last 30 evals)")
    axes[1].grid(alpha=0.3, axis="y")
    for i, v in enumerate(ret):
        axes[1].text(i, v + 3, f"{v:.0f}", ha="center", fontsize=8)
    fig.tight_layout()
    out = FIG_DIR / "ch3_3d_variants_final_bar.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


# ---------------------------------------------------------------------------
# Ch4: KL ablation training curves
# ---------------------------------------------------------------------------
def plot_kl_ablation():
    betas = ["0.0", "0.1", "0.3", "0.5", "1.0"]
    colors = ["C0", "C3", "C2", "C4", "C1"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for b, col in zip(betas, colors):
        p = ROOT / f"checkpoints/ablation_kl_constraint_beta_{b}/history.json"
        if not p.exists():
            continue
        h = json.load(open(p))
        steps = np.array([r["steps"] for r in h]) / 1e3
        rew = np.array([r["train_rew"] for r in h])
        sr = np.array([r["train_sr"] for r in h])
        # smooth
        win = 11
        k = np.ones(win) / win
        rew_s = np.convolve(rew, k, mode="same")
        sr_s = np.convolve(sr, k, mode="same")
        axes[0].plot(steps, rew_s, color=col, lw=1.6, label=fr"$\beta_{{KL}}={b}$")
        axes[1].plot(steps, sr_s, color=col, lw=1.6, label=fr"$\beta_{{KL}}={b}$")
    axes[0].set_xlabel("Training steps (k)")
    axes[0].set_ylabel("Train mean return")
    axes[0].set_title("KL coefficient ablation: training return")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)
    axes[1].set_xlabel("Training steps (k)")
    axes[1].set_ylabel("Train capture rate")
    axes[1].set_title("KL coefficient ablation: capture rate")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    out = FIG_DIR / "ch4_kl_ablation_training_curves.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


# ---------------------------------------------------------------------------
# Ch4: pretrain method comparison
# ---------------------------------------------------------------------------
def plot_pretrain_comparison():
    methods = [("td3bc", "TD3+BC", "C0"),
               ("iql", "IQL", "C2"),
               ("no_pretrain", "No Pretrain", "C3")]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8))
    for key, label, col in methods:
        p = ROOT / f"checkpoints/ablation_pretrain_method_{key}/history.json"
        if not p.exists():
            continue
        h = json.load(open(p))
        steps = np.array([r["steps"] for r in h]) / 1e3
        rew = np.array([r["train_rew"] for r in h])
        sr = np.array([r["train_sr"] for r in h])
        win = 11
        k = np.ones(win) / win
        rew_s = np.convolve(rew, k, mode="same")
        sr_s = np.convolve(sr, k, mode="same")
        axes[0].plot(steps, rew_s, color=col, lw=1.8, label=label)
        axes[1].plot(steps, sr_s, color=col, lw=1.8, label=label)
    axes[0].set_xlabel("Online fine-tune steps (k)")
    axes[0].set_ylabel("Train mean return")
    axes[0].set_title("Offline pretrain method comparison: return")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Online fine-tune steps (k)")
    axes[1].set_ylabel("Train capture rate")
    axes[1].set_title("Offline pretrain method comparison: capture rate")
    axes[1].set_ylim(-0.02, 1.05)
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    out = FIG_DIR / "ch4_pretrain_comparison.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    plot_ppo_clip()
    plot_td3_schematic()
    final = plot_3d_variants_eval_curves()
    plot_3d_variants_final_bar(final)
    plot_kl_ablation()
    plot_pretrain_comparison()
