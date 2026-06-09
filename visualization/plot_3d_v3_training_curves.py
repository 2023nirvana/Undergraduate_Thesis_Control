#!/usr/bin/env python3
"""Plot 3D V3 direct-thrust training curves for thesis Chapter 3.

Renders three side-by-side panels (training reward, evaluation reward,
evaluation success rate) using EWMA smoothing with the raw signal drawn
as a translucent reference. Designed to look clean enough for a thesis.
"""
import os, sys, csv, argparse, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_csv(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def to_float(v):
    try:
        x = float(v)
        if math.isnan(x):
            return None
        return x
    except Exception:
        return None


def ewma(x, alpha=0.05):
    """Exponentially weighted moving average. alpha smaller = smoother."""
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, x.size):
        out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True,
                    help="space-separated exp_dir:label items")
    ap.add_argument("--output", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--alpha", type=float, default=0.06,
                    help="EWMA alpha for training reward smoothing")
    ap.add_argument("--dpi", type=int, default=220)
    args = ap.parse_args()

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.titlesize": 12,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))
    cmap = plt.get_cmap("tab10")

    for idx, item in enumerate(args.exps):
        if ":" in item:
            d, label = item.split(":", 1)
        else:
            d, label = item, os.path.basename(item.rstrip("/"))
        csv_path = os.path.join(d, "training_metrics.csv")
        if not os.path.isfile(csv_path):
            print(f"Skip {d}: no csv")
            continue
        rows = load_csv(csv_path)
        steps = np.array([to_float(r["steps"]) for r in rows], dtype=float)
        tr = np.array([to_float(r["train_mean_reward"]) for r in rows], dtype=float)
        er = [to_float(r["eval_mean_reward"]) for r in rows]
        es = [to_float(r["eval_success_rate"]) for r in rows]

        e_mask = [v is not None for v in er]
        e_steps = steps[np.array(e_mask, dtype=bool)] if any(e_mask) else np.array([])
        e_rew = np.array([v for v in er if v is not None])

        es_mask = [v is not None for v in es]
        es_steps = steps[np.array(es_mask, dtype=bool)] if any(es_mask) else np.array([])
        e_succ = np.array([v for v in es if v is not None]) * 100.0

        c = cmap(idx % 10)
        # Panel 1: training reward, raw faded + EWMA
        if tr.size > 0:
            axes[0].plot(steps, tr, color=c, alpha=0.18, lw=0.9)
            axes[0].plot(steps, ewma(tr, args.alpha), color=c, lw=2.2, label=label,
                         solid_capstyle="round")
        # Panel 2: eval reward
        if e_rew.size > 0:
            axes[1].plot(e_steps, e_rew, color=c, lw=1.3, alpha=0.35)
            axes[1].plot(e_steps, ewma(e_rew, max(args.alpha * 2, 0.15)),
                         color=c, lw=2.2, label=label, marker="o", ms=3.0,
                         markevery=max(1, len(e_steps) // 18),
                         solid_capstyle="round")
        # Panel 3: eval success rate
        if e_succ.size > 0:
            axes[2].plot(es_steps, e_succ, color=c, lw=1.3, alpha=0.35)
            axes[2].plot(es_steps, ewma(e_succ, max(args.alpha * 2, 0.15)),
                         color=c, lw=2.2, label=label, marker="s", ms=3.0,
                         markevery=max(1, len(es_steps) // 18),
                         solid_capstyle="round")

    titles = [
        "(a) Training mean reward",
        "(b) Evaluation mean reward",
        "(c) Evaluation success rate",
    ]
    ylabels = ["Train mean reward", "Eval mean reward", "Success rate (%)"]
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_xlabel("Environment steps")
        ax.set_ylabel(yl)
        ax.set_title(t, pad=4)
        ax.legend(loc="lower right", framealpha=0.9)
        ax.xaxis.set_major_formatter(
            plt.FuncFormatter(lambda x, _: f"{x/1e6:.1f}M" if x >= 1e6
                              else (f"{x/1e3:.0f}k" if x >= 1e3 else f"{int(x)}")))
    axes[2].set_ylim(-3, 105)
    axes[2].axhline(100, ls=":", color="#888", lw=1.0, alpha=0.6)

    if args.title:
        fig.suptitle(args.title, fontsize=13.5, y=1.0)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
    else:
        fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi, bbox_inches="tight")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
