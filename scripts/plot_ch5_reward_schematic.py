"""Reward schematic for chapter 5 multi-pursuit task.

Left panel: spatial schematic with 3 pursuers, 1 evader, capture ring d_c,
angle slots at 2pi/N, radial/tangential reward arrows, and an obstacle hazard.
Right panel: color-coded reward equations (mathtext-safe, no LaTeX).

Outputs: latex_control/figure/ch5_reward_schematic.png
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, Circle, Wedge
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['mathtext.fontset'] = 'cm'
matplotlib.rcParams['axes.unicode_minus'] = False

OUT = Path(__file__).resolve().parents[1] / 'latex_control' / 'figure' / 'ch5_reward_schematic.png'

C_RF   = '#1f77b4'
C_RD   = '#2ca02c'
C_APP  = '#d62728'
C_ANG  = '#9467bd'
C_COLL = '#8c564b'
C_TIME = '#7f7f7f'

fig, axL = plt.subplots(1, 1, figsize=(7.0, 6.6))

axL.set_aspect('equal')
axL.set_xlim(-4.4, 4.4); axL.set_ylim(-4.8, 4.4)
axL.set_xticks([]); axL.set_yticks([])
for s in axL.spines.values(): s.set_visible(False)

pe = np.array([0.0, 0.0])
axL.plot(*pe, 'o', ms=14, color='#e63946', zorder=5, mec='black', mew=1.0)
axL.annotate(r'Evader $p_e$', xy=pe, xytext=(-1.55, -0.42), fontsize=11,
             color='#a01a26', weight='bold')

d_c = 3.0
axL.add_patch(Circle(pe, d_c, fill=False, ec=C_RD, lw=2.2, ls='--', zorder=2))
axL.annotate(r'capture ring  $d_c$', xy=(d_c*np.cos(np.deg2rad(20)), d_c*np.sin(np.deg2rad(20))),
             xytext=(3.05, 2.4), fontsize=10, color=C_RD, weight='bold',
             arrowprops=dict(arrowstyle='-', color=C_RD, lw=0.6))

axL.add_patch(Circle(pe, d_c-0.4, fill=False, ec=C_RD, lw=0.7, ls=':', zorder=1))
axL.add_patch(Circle(pe, d_c+0.4, fill=False, ec=C_RD, lw=0.7, ls=':', zorder=1))
axL.annotate(r'$\pm\Delta d$', xy=(0,0), xytext=(-4.05, 1.20), fontsize=9, color=C_RD)

slot_pts = []
for a_deg in [90, 210, 330]:
    a = np.deg2rad(a_deg)
    slot_pts.append(d_c * np.array([np.cos(a), np.sin(a)]))
    axL.plot(d_c*np.cos(a), d_c*np.sin(a), marker='*', color='#bbbbbb', ms=18, zorder=2)

pursuers = [
    np.array([ 0.4,  3.6]),
    np.array([-3.1, -1.0]),
    np.array([ 2.0, -2.7]),
]
labels = ['$P_1$', '$P_2$', '$P_3$']
for p, lab in zip(pursuers, labels):
    axL.plot(*p, 'o', ms=12, color='#1f4e79', mec='black', mew=1.0, zorder=5)
    axL.annotate(lab, xy=p, xytext=(p[0]+0.18, p[1]+0.18), fontsize=10,
                 color='white', weight='bold', ha='center',
                 bbox=dict(boxstyle='round,pad=0.12', fc='#1f4e79', ec='none'))

axL.add_patch(Wedge(pe, 0.85, 90, 210, facecolor=C_ANG, alpha=0.18, ec=C_ANG, lw=1.2, zorder=3))
axL.annotate(r'$\Delta\alpha \approx 2\pi/N$', xy=(-0.55, 0.55), fontsize=10,
             color=C_ANG, weight='bold', xytext=(-3.6, 0.95),
             arrowprops=dict(arrowstyle='-', color=C_ANG, lw=0.8))

for p in pursuers:
    axL.plot([pe[0], p[0]], [pe[1], p[1]], color='#cccccc', lw=0.8, ls='-', zorder=1)

# R_app radial arrow (P2)
p2 = pursuers[1]
u_r = p2 / np.linalg.norm(p2)
target2 = u_r * d_c
axL.add_patch(FancyArrowPatch(p2, target2, arrowstyle='-|>', mutation_scale=18,
                              color=C_APP, lw=2.2, zorder=6))
axL.annotate(r'$R_{\mathrm{app},i}$', xy=p2, xytext=(-4.0, -2.2),
             fontsize=11, color=C_APP, weight='bold',
             arrowprops=dict(arrowstyle='-', color=C_APP, lw=0.6))

# R_ang tangential arrow (P3)
p3 = pursuers[2]
ang3 = np.arctan2(p3[1], p3[0])
tang = np.array([-np.sin(ang3), np.cos(ang3)])
if np.dot(slot_pts[2] - p3, tang) < 0:
    tang = -tang
arr_end = p3 + 1.1 * tang
axL.add_patch(FancyArrowPatch(p3, arr_end, arrowstyle='-|>', mutation_scale=18,
                              color=C_ANG, lw=2.2, zorder=6))
axL.annotate(r'$R_{\mathrm{ang},i}$', xy=arr_end, xytext=(arr_end[0]+0.1, arr_end[1]-0.45),
             fontsize=11, color=C_ANG, weight='bold')

# R_f arrow at center
sum_vec = np.sum([pe - p for p in pursuers], axis=0)
nv = np.linalg.norm(sum_vec)
if nv > 1e-6:
    axL.add_patch(FancyArrowPatch(pe, pe + 1.4*sum_vec/nv,
                                  arrowstyle='-|>', mutation_scale=16,
                                  color=C_RF, lw=2.0, zorder=4))
axL.annotate(r'$R_f:\ \Sigma(p_e{-}p_i){\to}0$',
             xy=(0,0), xytext=(0.55, 0.55), fontsize=10, color=C_RF, weight='bold')

# Obstacle
obs_c = np.array([-2.4, 2.2]); obs_r = 0.55
axL.add_patch(Circle(obs_c, obs_r, color='#444444', alpha=0.85, zorder=3))
axL.annotate('obstacle', xy=obs_c, xytext=(obs_c[0]-0.9, obs_c[1]+0.75),
             fontsize=9, color='#222222')
p1 = pursuers[0]
axL.add_patch(FancyArrowPatch(p1, obs_c + obs_r*np.array([1,-0.2]),
                              arrowstyle='-|>', mutation_scale=14,
                              color=C_COLL, lw=1.4, ls='--', zorder=4))
axL.annotate(r'$c^{\mathrm{coll}}_i$', xy=(-1.6, 2.9), fontsize=10,
             color=C_COLL, weight='bold')

axL.set_title('spatial schematic:  $N=3$  pursuers vs.  evader', fontsize=12, pad=10)

leg_handles = [
    mpatches.Patch(color=C_RF,  label=r'$R_f$  formation (shared)'),
    mpatches.Patch(color=C_RD,  label=r'$R_d$  ring distance (shared)'),
    mpatches.Patch(color=C_APP, label=r'$R_{\mathrm{app},i}$  approach (per-agent)'),
    mpatches.Patch(color=C_ANG, label=r'$R_{\mathrm{ang},i}$  angle (per-agent)'),
    mpatches.Patch(color=C_COLL,label=r'$c^{\mathrm{coll}}_i$  safety'),
]
axL.legend(handles=leg_handles, loc='lower left', fontsize=8.5, framealpha=0.92, ncol=1,
           bbox_to_anchor=(-0.02, -0.02))

plt.tight_layout()
plt.savefig(OUT, dpi=200, bbox_inches='tight', facecolor='white')
print('saved', OUT)
