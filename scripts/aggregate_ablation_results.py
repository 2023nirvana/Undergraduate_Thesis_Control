#!/usr/bin/env python3
"""Aggregate ablation eval JSONs into one summary table."""
import os, json, glob, sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.join(PROJECT_ROOT, "checkpoints")

rows = []
for d in sorted(glob.glob(os.path.join(ROOT, "ablation_*"))):
    name = os.path.basename(d)
    fp = os.path.join(d, "eval_visuals", "best_eval_results.json")
    if not os.path.isfile(fp):
        rows.append((name, None))
        continue
    try:
        s = json.load(open(fp))["summary"]
        rows.append((name, s))
    except Exception as e:
        rows.append((name, f"ERR:{e}"))

print(f"{'Name':<55} {'SR':>6} {'Coll':>6} {'Steps':>7} {'Reward':>9}")
print("-" * 90)
for name, s in rows:
    if s is None:
        print(f"{name:<55} {'-':>6} {'-':>6} {'-':>7} {'-':>9}")
    elif isinstance(s, str):
        print(f"{name:<55} {s}")
    else:
        sr = s.get("success_rate", float('nan'))
        coll = s.get("collision_rate", float('nan'))
        st = s.get("avg_steps_success", float('nan'))
        rw = s.get("avg_reward", float('nan'))
        print(f"{name:<55} {sr:>6.3f} {coll:>6.3f} {st:>7.1f} {rw:>9.2f}")
