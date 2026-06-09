"""Plot a 2x3 schematic of the six classical pursuit guidance laws.

Saves: latex_control/figure/ch2_classical_guidance.png
"""
from __future__ import annotations
import os
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Arc, Circle


THIS_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.normpath(os.path.join(THIS_DIR, os.pardir, "latex_control", "figure"))
os.makedirs(OUT_DIR, exist_ok=True)


def _arrow(ax, p, q, color="k", lw=1.6, ls="-", mutation=14, alpha=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>",
                                 mutation_scale=mutation,
                                 color=color, lw=lw, linestyle=ls, alpha=alpha))


def _dashed_line(ax, p, q, color="0.4", lw=1.0):
    ax.plot([p[0], q[0]], [p[1], q[1]], ls="--", color=color, lw=lw)


def _marker(ax, p, label, color, dx=0.05, dy=0.10, fs=10):
    ax.scatter(*p, c=color, s=46, zorder=5, edgecolor="k", linewidths=0.6)
    ax.text(p[0] + dx, p[1] + dy, label, fontsize=fs, color=color, weight="bold")


def _styled_axes(ax, title, xlim=(-0.2, 4.2), ylim=(-1.2, 2.6)):
    ax.set_aspect("equal")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.grid(True, alpha=0.3, ls=":")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ax.set_title(title, fontsize=12, weight="bold")


COLOR_P = "#d62728"  # pursuer red
COLOR_E = "#1f77b4"  # evader blue
COLOR_GUIDE = "#2ca02c"


# --- (1) Pure Pursuit ----------------------------------------------------------------
def panel_PP(ax):
    _styled_axes(ax, "(a) Pure Pursuit (PP)")
    p = np.array([0.4, 0.4]); e = np.array([3.2, 1.6])
    # LOS
    _dashed_line(ax, p, e, color="0.3", lw=1.0)
    # pursuer command = LOS direction
    los = (e - p); los_u = los / np.linalg.norm(los)
    _arrow(ax, p, p + 1.6 * los_u, color=COLOR_P, lw=2.4)
    # evader velocity
    _arrow(ax, e, e + np.array([0.9, -0.3]), color=COLOR_E, lw=1.6)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=0.10, dy=0.05)
    ax.text(1.7, 1.2, r"$\psi^{cmd}=\lambda_{los}$", fontsize=11)


# --- (2) Deviated Pursuit ------------------------------------------------------------
def panel_DP(ax):
    _styled_axes(ax, "(b) Deviated Pursuit (DP)")
    p = np.array([0.4, 0.4]); e = np.array([3.2, 1.6])
    _dashed_line(ax, p, e, color="0.3", lw=1.0)
    los = e - p; los_u = los / np.linalg.norm(los)
    # rotate by +delta
    delta = math.radians(22)
    R = np.array([[math.cos(delta), -math.sin(delta)], [math.sin(delta), math.cos(delta)]])
    cmd_u = R @ los_u
    _arrow(ax, p, p + 1.6 * cmd_u, color=COLOR_P, lw=2.4)
    _arrow(ax, p, p + 1.4 * los_u, color="0.55", lw=1.2, ls="--", mutation=10)
    _arrow(ax, e, e + np.array([0.9, -0.3]), color=COLOR_E, lw=1.6)
    # delta arc
    ax.add_patch(Arc(p, 1.2, 1.2, angle=0,
                     theta1=math.degrees(math.atan2(los_u[1], los_u[0])),
                     theta2=math.degrees(math.atan2(cmd_u[1], cmd_u[0])),
                     color="k", lw=1.0))
    ax.text(1.05, 0.9, r"$\delta$", fontsize=11)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=0.10, dy=0.05)
    ax.text(1.5, 2.05, r"$\psi^{cmd}=\lambda_{los}+\delta$", fontsize=11)


# --- (3) Lead Pursuit ----------------------------------------------------------------
def panel_LP(ax):
    _styled_axes(ax, "(c) Lead Pursuit (LP)")
    p = np.array([0.4, 0.4]); e = np.array([2.4, 1.4])
    ve = np.array([0.9, -0.3])
    # Predicted intercept (just illustrative)
    e_star = e + 1.2 * ve
    _dashed_line(ax, p, e, color="0.3", lw=1.0)
    _dashed_line(ax, e, e_star, color="0.6", lw=0.9)
    _arrow(ax, p, p + 1.7 * (e_star - p) / np.linalg.norm(e_star - p),
           color=COLOR_P, lw=2.4)
    _arrow(ax, e, e + ve, color=COLOR_E, lw=1.6)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=-0.05, dy=0.20)
    _marker(ax, e_star, r"$E^\star$", "#9467bd", dx=0.10, dy=0.05)
    ax.text(0.4, 2.2, r"solve $\|p_e+v_e\tau-p_p\|=V_p\tau$", fontsize=10)


# --- (4) Proportional Navigation ----------------------------------------------------
def panel_PN(ax):
    _styled_axes(ax, "(d) Proportional Navigation (PN)")
    p = np.array([0.4, 0.4]); e = np.array([3.0, 1.5])
    # two LOS at successive times
    _dashed_line(ax, p, e, color="0.4", lw=1.0)
    e2 = e + np.array([0.4, 0.45])
    _dashed_line(ax, p, e2, color="0.7", lw=0.8)
    # LOS rotation arc
    a1 = math.degrees(math.atan2(e[1] - p[1], e[0] - p[0]))
    a2 = math.degrees(math.atan2(e2[1] - p[1], e2[0] - p[0]))
    ax.add_patch(Arc(p, 1.4, 1.4, angle=0, theta1=a1, theta2=a2, color="k", lw=1.1))
    ax.text(1.0, 0.95, r"$\dot\lambda_{los}$", fontsize=11)
    # pursuer turn rate ~ N * los rate
    los_u = (e - p) / np.linalg.norm(e - p)
    R = np.array([[math.cos(math.radians(15)), -math.sin(math.radians(15))],
                  [math.sin(math.radians(15)),  math.cos(math.radians(15))]])
    cmd_u = R @ los_u
    _arrow(ax, p, p + 1.6 * cmd_u, color=COLOR_P, lw=2.4)
    _arrow(ax, e, e2 - e + e, color=COLOR_E, lw=1.6, mutation=12)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=0.05, dy=0.05)
    ax.text(0.4, 2.2, r"$\dot\psi^{cmd}=N\,\dot\lambda_{los}$", fontsize=11)


# --- (5) Augmented Proportional Navigation -------------------------------------------
def panel_APN(ax):
    _styled_axes(ax, "(e) Augmented PN (APN)")
    p = np.array([0.4, 0.4]); e = np.array([3.0, 1.5])
    _dashed_line(ax, p, e, color="0.3", lw=1.0)
    los_u = (e - p) / np.linalg.norm(e - p)
    perp = np.array([-los_u[1], los_u[0]])
    # target acceleration perpendicular to LOS
    ae_perp = 0.7 * perp
    _arrow(ax, e, e + ae_perp, color="#ff7f0e", lw=1.8)
    ax.text(e[0] + ae_perp[0] + 0.05, e[1] + ae_perp[1] + 0.05,
            r"$a_{e,\perp}$", fontsize=11, color="#ff7f0e")
    # pursuer command: PN turn + feedforward
    R = np.array([[math.cos(math.radians(20)), -math.sin(math.radians(20))],
                  [math.sin(math.radians(20)),  math.cos(math.radians(20))]])
    cmd_u = R @ los_u
    _arrow(ax, p, p + 1.7 * cmd_u, color=COLOR_P, lw=2.4)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=0.05, dy=-0.20)
    ax.text(0.4, 2.2, r"$\dot\psi^{cmd}=N\dot\lambda_{los}+\frac{N}{2}\,a_{e,\perp}/V_c$",
            fontsize=10)


# --- (6) Constant-Bearing Pursuit ----------------------------------------------------
def panel_CB(ax):
    _styled_axes(ax, "(f) Constant-Bearing (CB)")
    p = np.array([0.4, 0.4]); e = np.array([3.0, 1.7])
    # reference bearing line (kept constant)
    los_u = (e - p) / np.linalg.norm(e - p)
    ref_dir = los_u + 0.05 * np.array([-los_u[1], los_u[0]])
    ref_dir = ref_dir / np.linalg.norm(ref_dir)
    _dashed_line(ax, p, p + 3.5 * ref_dir, color="0.55", lw=1.0)
    # Several LOS instants kept ~parallel
    for shift in [(0.0, 0.0), (0.6, 0.4), (1.0, 0.7)]:
        es = e + np.array(shift)
        _dashed_line(ax, p + 0.25 * np.array(shift), es, color="0.7", lw=0.7)
    # pursuer command: maintain bearing
    _arrow(ax, p, p + 1.6 * los_u, color=COLOR_P, lw=2.4)
    _arrow(ax, e, e + np.array([1.0, -0.1]), color=COLOR_E, lw=1.6)
    _marker(ax, p, "P", COLOR_P, dx=-0.15, dy=-0.30)
    _marker(ax, e, "E", COLOR_E, dx=0.05, dy=0.10)
    ax.text(0.4, 2.2, r"keep $\lambda_{los}\equiv\lambda_{los}^{ref}$", fontsize=11)


def main():
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    panel_PP(axes[0, 0])
    panel_DP(axes[0, 1])
    panel_LP(axes[0, 2])
    panel_PN(axes[1, 0])
    panel_APN(axes[1, 1])
    panel_CB(axes[1, 2])
    fig.suptitle("Six Classical Pursuit Guidance Laws",
                 fontsize=14, weight="bold", y=0.995)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out = os.path.join(OUT_DIR, "ch2_classical_guidance.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print("saved:", out)


if __name__ == "__main__":
    main()
