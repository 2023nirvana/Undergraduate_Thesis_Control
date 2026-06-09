"""Plot 2D-DTC reward breakdown for ch3 (base + mild_ft + mod_ft).

Reads:
  low_near/v5_direct_thrust/training_metrics.json                 (2D base, ~2M steps)
  low_near/v5_direct_thrust_current_mild_ft/training_metrics.json (mild current FT)
  low_near/v5_direct_thrust_current_mod_ft/training_metrics.json  (moderate current FT)

Produces a 2x3 panel for reward_reach / improve / heading / vel_align / time
plus total train_mean_reward; one line per configuration.

Also prints last-20% mean / SE per run for paper analysis.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex_control' / 'figure' / 'ch3_2d_dtc_reward_breakdown.png'

RUNS = [
    ('base',    'v5_direct_thrust',                   '#1f77b4'),
    ('mild_ft', 'v5_direct_thrust_current_mild_ft',   '#2ca02c'),
    ('mod_ft',  'v5_direct_thrust_current_mod_ft',    '#d62728'),
]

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
for tag, sub, _ in RUNS:
    p = ROOT / 'low_near' / sub / 'training_metrics.json'
    h = json.load(open(p))
    d = {'steps': np.array([r['steps'] for r in h], dtype=float)}
    for k, _t in terms:
        d[k] = np.array([r.get(k) if r.get(k) is not None else np.nan for r in h], dtype=float)
    data[tag] = d

fig, axes = plt.subplots(1, 3, figsize=(13.0, 3.6), sharex=False)
for ax, (key, title) in zip(axes.flat, terms):
    for tag, _sub, color in RUNS:
        s = data[tag]['steps']
        y = smooth(data[tag][key], w=9)
        ax.plot(s, y, color=color, lw=1.6, label=tag)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
for ax in axes:
    ax.set_xlabel('environment steps')
axes[0].legend(loc='lower right', fontsize=9)
plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight')
print('saved', OUT)

# last-20% summary
print('\n=== 2D-DTC last-20% mean ± SE (within-run) ===')
print(f"{'run':<10}" + ''.join(f"{t[0][7:]:>16}" for t in terms))
for tag, _sub, _ in RUNS:
    row = [f"{tag:<10}"]
    for key, _t in terms:
        v = data[tag][key]
        n = len(v)
        i0 = int(n * 0.8)
        seg = v[i0:]
        seg = seg[~np.isnan(seg)]
        mu = seg.mean()
        se = seg.std(ddof=1) / np.sqrt(len(seg)) if len(seg) > 1 else float('nan')
        row.append(f"{mu:>8.2f}\u00b1{se:<6.2f}")
    print(''.join(row))
