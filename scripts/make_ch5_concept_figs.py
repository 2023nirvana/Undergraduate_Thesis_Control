"""Generate conceptual figures for chapter 5: method overview & ring slot concept."""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Wedge

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False

OUT = "/root/autodl-tmp/pursue_20260302/latex_control/figure"
os.makedirs(OUT, exist_ok=True)


def fig_method_overview():
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis('off')

    # Stage colors
    colors = ['#E3F2FD', '#FFF3E0', '#F3E5F5', '#E8F5E9', '#FCE4EC']
    edge_colors = ['#1565C0', '#E65100', '#6A1B9A', '#2E7D32', '#AD1457']

    stages = [
        ("Local Observation\n& Global State",
         "$o_i^t = [x_i^t, p_e\\!-\\!p_i, v_e\\!-\\!v_i,\\dots]$"),
        ("Short-Horizon\nTarget Prediction",
         "$\\hat{p}_e^{t+\\tau} \\!=\\! p_e^t \\!+\\! \\tau v_e^t$"),
        ("Ring Slot &\nTerrain Cost",
         "$\\min_{\\sigma}\\sum_i\\!\\|p_i\\!-\\!q_{\\sigma(i)}\\| \\!+\\! \\eta_o C_{\\mathcal{O}}$"),
        ("MAPPO Actor\n(local policy)",
         "$a_{i,\\mathrm{actor}}^t \\!\\sim\\! \\pi_\\theta(\\cdot|o_i^t)$"),
        ("Guided Residual\nLow-Level Exec.",
         "$a_i^t = (1\\!-\\!\\lambda) a_{\\mathrm{ring}} \\!+\\! \\lambda a_{\\mathrm{actor}}$"),
    ]
    n = len(stages)
    box_w, box_h = 2.2, 2.4
    gap = (13 - n * box_w) / (n + 1)
    y0 = 1.6

    centers = []
    for i, (title, eq) in enumerate(stages):
        x0 = gap + i * (box_w + gap)
        cx = x0 + box_w / 2
        centers.append(cx)
        box = FancyBboxPatch(
            (x0, y0), box_w, box_h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            linewidth=1.6, edgecolor=edge_colors[i], facecolor=colors[i])
        ax.add_patch(box)
        ax.text(cx, y0 + box_h - 0.5, title,
                ha='center', va='center', fontsize=11.2, fontweight='bold',
                color=edge_colors[i])
        ax.text(cx, y0 + 0.55, eq, ha='center', va='center', fontsize=9.5)
        # stage label below
        ax.text(cx, y0 - 0.45, f"Stage {i+1}",
                ha='center', va='center', fontsize=9.5, style='italic',
                color='#555')

    # arrows
    for i in range(n - 1):
        a = FancyArrowPatch(
            (centers[i] + box_w / 2, y0 + box_h / 2),
            (centers[i + 1] - box_w / 2, y0 + box_h / 2),
            arrowstyle='-|>', mutation_scale=18, linewidth=1.6, color='#444')
        ax.add_patch(a)

    # feedback arrow (low-level -> observation)
    feedback = FancyArrowPatch(
        (centers[-1], y0),
        (centers[0], y0),
        connectionstyle="arc3,rad=-0.25",
        arrowstyle='-|>', mutation_scale=16, linewidth=1.4,
        color='#888', linestyle='dashed')
    ax.add_patch(feedback)
    ax.text(13 / 2, 0.55,
            "Environment Feedback (state, reward, terrain)",
            ha='center', va='center', fontsize=9.5,
            style='italic', color='#666')

    ax.text(13 / 2, 5.0,
            "Multi-Pursuer Encirclement: Method Overview",
            ha='center', va='center', fontsize=13, fontweight='bold')

    plt.tight_layout()
    out = os.path.join(OUT, "ch5_method_overview.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print("saved", out)


def fig_ring_slot():
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.4))

    # Left: bad case (clustering)
    ax = axes[0]
    ax.set_aspect('equal')
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_title("(a) Without slot assignment:\npursuers cluster behind target",
                 fontsize=11)
    ax.axis('off')
    # obstacle
    ob = mpatches.Rectangle((1.5, -3.5), 1.6, 1.6, color='#BDBDBD')
    ax.add_patch(ob)
    ax.text(2.3, -2.7, "obstacle", ha='center', fontsize=8.5, color='#555')
    # evader
    pe = np.array([0.3, 0.0])
    ax.plot(*pe, marker='*', color='#E53935', markersize=22,
            markeredgecolor='black', markeredgewidth=0.8, zorder=5)
    ax.text(pe[0] + 0.15, pe[1] + 0.5, "evader", fontsize=9, color='#B71C1C')
    # evader velocity arrow
    ax.annotate("", xy=(pe[0] + 1.8, pe[1] + 0.6),
                xytext=(pe[0], pe[1]),
                arrowprops=dict(arrowstyle='->', color='#B71C1C', lw=1.4))
    # pursuers all behind
    purs = [(-3.4, -0.3), (-3.0, 0.6), (-2.5, -0.9)]
    for i, p in enumerate(purs):
        ax.plot(*p, marker='o', color='#1565C0', markersize=14,
                markeredgecolor='black', zorder=4)
        ax.annotate("", xy=(pe[0] - 0.7, pe[1] + (i - 1) * 0.15),
                    xytext=(p[0] + 0.3, p[1]),
                    arrowprops=dict(arrowstyle='->',
                                    color='#1565C0', lw=1.0,
                                    linestyle='dashed'))
    ax.text(-3.2, -1.7, "all pursuers chase\nfrom one direction",
            ha='center', fontsize=9, color='#0D47A1')

    # Right: ring assignment
    ax = axes[1]
    ax.set_aspect('equal')
    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_title("(b) Ring slot assignment:\nN=3 complementary slots on $d_c$",
                 fontsize=11)
    ax.axis('off')
    # obstacle
    ob = mpatches.Rectangle((1.5, -3.5), 1.6, 1.6, color='#BDBDBD')
    ax.add_patch(ob)
    ax.text(2.3, -2.7, "obstacle", ha='center', fontsize=8.5, color='#555')
    # evader
    pe = np.array([0.0, 0.0])
    ax.plot(*pe, marker='*', color='#E53935', markersize=22,
            markeredgecolor='black', markeredgewidth=0.8, zorder=5)
    ax.text(pe[0] + 0.2, pe[1] + 0.4, "evader", fontsize=9, color='#B71C1C')
    # ring
    dc = 3.0
    circ = Circle(pe, dc, fill=False, edgecolor='#43A047',
                  linestyle='--', linewidth=1.4)
    ax.add_patch(circ)
    ax.text(dc * np.cos(np.deg2rad(15)) + 0.1,
            dc * np.sin(np.deg2rad(15)) + 0.1,
            "$d_c$", fontsize=11, color='#2E7D32')
    # slots
    slot_angles = [np.deg2rad(a) for a in [90, 210, 330]]
    slots = [pe + dc * np.array([np.cos(a), np.sin(a)]) for a in slot_angles]
    pursuers = [np.array([-3.5, -1.2]),
                np.array([-2.0, 2.6]),
                np.array([3.5, -0.6])]
    # assign
    for i, (s, p) in enumerate(zip(slots, pursuers)):
        ax.plot(*s, marker='X', color='#43A047', markersize=14,
                markeredgecolor='black', zorder=4)
        ax.text(s[0] + 0.3, s[1] + 0.3, f"$q_{i}$", fontsize=10,
                color='#1B5E20')
        ax.plot(*p, marker='o', color='#1565C0', markersize=13,
                markeredgecolor='black', zorder=4)
        ax.annotate("", xy=s, xytext=p,
                    arrowprops=dict(arrowstyle='->',
                                    color='#1565C0', lw=1.2))
    ax.text(-4.6, 4.4,
            "$\\Delta\\alpha_i \\approx 2\\pi/N$",
            fontsize=11, color='#1B5E20')

    plt.suptitle("Ring Slot Assignment: from clustering to encirclement",
                 fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    out = os.path.join(OUT, "ch5_ring_slot_concept.png")
    plt.savefig(out, dpi=200, bbox_inches='tight')
    plt.close()
    print("saved", out)


if __name__ == "__main__":
    fig_method_overview()
    fig_ring_slot()
