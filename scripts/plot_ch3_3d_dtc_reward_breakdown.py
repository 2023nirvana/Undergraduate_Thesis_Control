"""Plot 3D-DTC 5-seed reward breakdown for ch3.

Reads low_near_3d/v5_3d_direct_thrust_seed{42,142,242,342,442}/training_metrics.json
and produces a 2x3 panel of train_reward_reach / improve / heading / z_align / time
plus train_mean_reward (total), versus environment steps; line=cross-seed mean,
shaded band=±std across the 5 seeds.

Also prints last-20% mean / std / SE across seeds for paper analysis.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex_control' / 'figure' / 'ch3_3d_dtc_reward_breakdown.png'
SEEDS = [42, 142, 242, 342, 442]
COLORS = {42:'#1f77b4', 142:'#d62728', 242:'#2ca02c', 342:'#9467bd', 442:'#ff7f0e'}

terms = [
    ('train_reward_reach',   '$r_\\mathrm{reach}$ (event)'),
    ('train_reward_improve', '$r_\\mathrm{improve}$ (distance shaping)'),
    ('train_mean_reward',    'total per-step reward $\\bar r$'),
]

def smooth(y, w=11):
    y = np.asarray(y, dtype=float)
    if len(y) < w: return y
    k = np.ones(w)/w
    pad = w//2
    yp = np.pad(y, (pad, pad), mode='edge')
    return np.convolve(yp, k, mode='valid')[:len(y)]

data = {}
for s in SEEDS:
    p = ROOT / 'low_near_3d' / f'v5_3d_direct_thrust_seed{s}' / 'training_metrics.json'
    h = json.load(open(p))
    d = {'steps': np.array([r['steps'] for r in h], dtype=float)}
    for k, _ in terms:
        d[k] = np.array([r.get(k) if r.get(k) is not None else np.nan for r in h], dtype=float)
    data[s] = d

# common step grid (intersection-by-index, all seeds same length)
ref_steps = data[SEEDS[0]]['steps']
N = len(ref_steps)
for s in SEEDS:
    assert len(data[s]['steps']) == N, f'seed {s} length mismatch'

fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6), sharex=True)
for ax, (key, title) in zip(axes.flat, terms):
    Y = np.stack([smooth(data[s][key], w=11) for s in SEEDS], axis=0)  # (5, N)
    mu = np.nanmean(Y, axis=0)
    sd = np.nanstd(Y, axis=0, ddof=1)
    for i, s in enumerate(SEEDS):
        ax.plot(ref_steps, Y[i], color=COLORS[s], lw=0.7, alpha=0.35)
    ax.plot(ref_steps, mu, color='black', lw=1.8, label='seed mean')
    ax.fill_between(ref_steps, mu - sd, mu + sd, color='gray', alpha=0.25, label='$\\pm1$ std')
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
for ax in axes:
    ax.set_xlabel('environment steps')
axes[0].legend(loc='lower right', fontsize=8)
plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight')
print('saved', OUT)

# last-20% summary
print('\n=== 3D-DTC last-20% mean across seeds (mean ± std ± SE, N=5) ===')
print(f"{'term':<26}{'mean':>10}{'std':>10}{'SE':>10}")
for key, title in terms:
    last_means = []
    for s in SEEDS:
        n = len(data[s][key])
        i0 = int(n * 0.8)
        last_means.append(np.nanmean(data[s][key][i0:]))
    arr = np.array(last_means)
    mu = arr.mean()
    sd = arr.std(ddof=1)
    se = sd / np.sqrt(len(arr))
    print(f"{key:<26}{mu:>10.3f}{sd:>10.3f}{se:>10.3f}")
