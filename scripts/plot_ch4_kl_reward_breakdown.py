"""Plot β_KL ablation reward breakdown for ch4.
Reads checkpoints/ablation_kl_constraint_beta_*/history.json and produces a
2x2 panel of train_r_event / train_r_shaping / train_r_sg_obs / train_r_time
versus environment steps for β_KL in {0.0, 0.1, 0.3, 0.5, 1.0}.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex_control' / 'figure' / 'ch4_kl_reward_breakdown.png'
BETAS = ['0.0', '0.1', '0.3', '0.5', '1.0']
COLORS = {'0.0':'#999999','0.1':'#d62728','0.3':'#1f77b4','0.5':'#2ca02c','1.0':'#9467bd'}

def smooth(y, w=9):
    y = np.asarray(y, dtype=float)
    if len(y) < w: return y
    k = np.ones(w)/w
    pad = w//2
    yp = np.pad(y, (pad,pad), mode='edge')
    return np.convolve(yp, k, mode='valid')[:len(y)]

terms = [('train_r_event', 'event reward $r_\\mathrm{event}$'),
         ('train_r_shaping', 'distance shaping $r_\\mathrm{shape}$'),
         ('train_r_sg_obs', 'subgoal-obstacle penalty $r_\\mathrm{sg,obs}$'),
         ('train_r_time', 'time penalty $r_\\mathrm{time}$')]

data = {}
for b in BETAS:
    h = json.load(open(ROOT / 'checkpoints' / f'ablation_kl_constraint_beta_{b}' / 'history.json'))
    data[b] = {'steps': np.array([r['steps'] for r in h])}
    for k,_ in terms:
        data[b][k] = np.array([r[k] if r[k] is not None else np.nan for r in h], dtype=float)

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True)
for ax,(key,title) in zip(axes.flat, terms):
    for b in BETAS:
        s = data[b]['steps']
        y = smooth(data[b][key], w=11)
        ax.plot(s, y, color=COLORS[b], lw=1.6, label=f'$\\beta_{{KL}}={b}$')
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 2e5)
for ax in axes[1]:
    ax.set_xlabel('environment steps')
axes[0,0].legend(loc='lower right', fontsize=8, ncol=2, frameon=True)
plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight')
print('saved', OUT)

# Print summary stats for paper analysis: last 20% mean of each term
print('\n=== last-20% mean of each reward term ===')
print(f"{'beta':<6}" + ''.join(f"{t[0][8:]:>14}" for t in terms))
for b in BETAS:
    n = len(data[b]['steps'])
    i0 = int(n*0.8)
    row = [f"{b:<6}"]
    for k,_ in terms:
        v = np.nanmean(data[b][k][i0:])
        row.append(f"{v:>14.2f}")
    print(''.join(row))
