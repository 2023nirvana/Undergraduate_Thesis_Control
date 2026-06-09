"""Plot pretrain method reward breakdown for ch4 (TD3+BC vs IQL vs BPPO).
Reads checkpoints/online_ppo_{td3bc_v3,iql_v1,bppo_v2}/history.json.
"""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'DejaVu Sans'
matplotlib.rcParams['axes.unicode_minus'] = False

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex_control' / 'figure' / 'ch4_pretrain_reward_breakdown.png'
RUNS = [('TD3+BC', 'online_ppo_td3bc_v3', '#d62728'),
        ('IQL',    'online_ppo_iql_v1',   '#1f77b4'),
        ('BPPO',   'online_ppo_bppo_v2',  '#2ca02c')]

def smooth(y, w=9):
    y = np.asarray(y, dtype=float)
    if len(y) < w: return y
    pad = w//2
    yp = np.pad(y, (pad,pad), mode='edge')
    return np.convolve(yp, np.ones(w)/w, mode='valid')[:len(y)]

terms = [('train_r_event',   'event reward $r_\\mathrm{event}$'),
         ('train_r_shaping', 'distance shaping $r_\\mathrm{shape}$'),
         ('train_r_sg_obs',  'subgoal-obstacle penalty $r_\\mathrm{sg,obs}$'),
         ('eval_sr',         'evaluation success rate')]

data = {}
for name, d, c in RUNS:
    h = json.load(open(ROOT / 'checkpoints' / d / 'history.json'))
    s0 = h[0]['steps']
    s = np.array([r['steps']-s0 for r in h])
    out = {'steps': s, 'color': c}
    for k,_ in terms:
        v = np.array([r[k] if r[k] is not None else np.nan for r in h], dtype=float)
        out[k] = v
    data[name] = out

fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4), sharex=True)
for ax,(key,title) in zip(axes.flat, terms):
    for name,_,_ in RUNS:
        s = data[name]['steps']
        y = data[name][key]
        if key.startswith('eval_'):
            mask = ~np.isnan(y)
            ax.plot(s[mask], y[mask], color=data[name]['color'], lw=1.6, marker='o', ms=2.5, label=name)
        else:
            ax.plot(s, smooth(y, 11), color=data[name]['color'], lw=1.7, label=name)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
for ax in axes[1]:
    ax.set_xlabel('online fine-tuning steps (after offline pretrain)')
axes[0,0].legend(loc='lower right', fontsize=9, frameon=True)
plt.tight_layout()
plt.savefig(OUT, dpi=180, bbox_inches='tight')
print('saved', OUT)

# Summary stats: last-20% means + best eval_sr
print('\n=== last-20% means / peak eval_sr ===')
print(f"{'algo':<8}{'event':>10}{'shape':>10}{'sg_obs':>10}{'time':>10}{'best_sr':>10}{'last_sr':>10}")
for name,_,_ in RUNS:
    n = len(data[name]['steps']); i0 = int(n*0.8)
    row = [f'{name:<8}']
    for k in ['train_r_event','train_r_shaping','train_r_sg_obs','train_r_time']:
        if k in data[name]:
            row.append(f"{np.nanmean(data[name][k][i0:]):>10.2f}")
        else:
            arr = np.array([json.load(open(ROOT/'checkpoints'/d/'history.json'))[i].get(k) for i,(_,d,_) in enumerate(RUNS)])
            row.append('       n/a')
    sr = data[name]['eval_sr']; mask = ~np.isnan(sr)
    row.append(f"{np.nanmax(sr):>10.3f}")
    row.append(f"{sr[mask][-1]:>10.3f}")
    print(''.join(row))

# Also list train_r_time
for name,_,_ in RUNS:
    h = json.load(open(ROOT/'checkpoints'/dict((n,d) for n,d,_ in RUNS)[name]/'history.json'))
    n=len(h); i0=int(n*0.8)
    t = np.nanmean([r['train_r_time'] for r in h[i0:] if r['train_r_time'] is not None])
    print(f"  {name} train_r_time={t:.3f}")
