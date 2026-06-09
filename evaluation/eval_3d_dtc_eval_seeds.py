"""3D-DTC 多评估种子统计脚本
================================================================

对单个已训练好的 checkpoint（默认 ``low_near_3d/v5_3d_direct_thrust``）执行
``--groups`` 组评估，每组使用一个独立的评估随机数种子并跑 ``--episodes`` 个
回合，最终汇报跨评估种子组的 ``mean ± std``，刻画固定策略在环境随机性下的
表现稳定性（与多种子训练的方差互补）。

用法::

    python evaluation/eval_3d_dtc_eval_seeds.py \
        --exp v5_3d_direct_thrust --groups 5 --episodes 30
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import Dict, List

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from training.train_3d_v3_direct_thrust import GaussianActorCritic  # noqa: E402
from core.environment.low_level_env_3d_v3_direct_thrust import (  # noqa: E402
    LowLevelAUV3DEnvV3DirectThrust,
)


def run_group(model, env, episodes: int, base_seed: int, device) -> Dict[str, float]:
    rewards: List[float] = []
    final_errors: List[float] = []
    success = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=base_seed + ep)
        done = False
        ep_reward = 0.0
        info: Dict = {}
        while not done:
            with torch.no_grad():
                x = torch.tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
                action, _, _ = model.get_action(x, deterministic=True)
                action_np = action[0].cpu().numpy()
            obs, reward, term, trunc, info = env.step(action_np)
            ep_reward += float(reward)
            done = bool(term) or bool(trunc)
        rewards.append(ep_reward)
        final_errors.append(float(info.get("pos_error", float("nan"))))
        if info.get("termination_reason") == "success":
            success += 1
    return {
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(success / max(1, episodes)),
        "mean_final_error": float(np.nanmean(final_errors)) if final_errors else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3D-DTC 多评估种子统计")
    parser.add_argument("--root", type=str, default=os.path.join(PROJECT_ROOT, "low_near_3d"))
    parser.add_argument("--exp", type=str, default="v5_3d_direct_thrust",
                        help="实验名 (相对 --root)")
    parser.add_argument("--ckpt-name", type=str, default="best.pth")
    parser.add_argument("--groups", type=int, default=5, help="评估种子组数")
    parser.add_argument("--episodes", type=int, default=30, help="每组评估回合数")
    parser.add_argument("--base-seed", type=int, default=10000,
                        help="第 i 组使用 base_seed + i*1000 作为起点种子")
    parser.add_argument("--output", type=str,
                        default=os.path.join(PROJECT_ROOT, "evaluation", "v5_3d_dtc_eval_seeds.json"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    ckpt_path = os.path.join(args.root, args.exp, "checkpoints", args.ckpt_name)
    if not os.path.isfile(ckpt_path):
        raise SystemExit(f"Checkpoint not found: {ckpt_path}")
    print(f"Checkpoint: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["act_dim"])
    config = ckpt.get("config", {})
    hidden = config.get("network", {}).get("feature_extractor", {}).get("hidden_sizes", [256, 128])

    model = GaussianActorCritic(obs_dim, act_dim, hidden=tuple(hidden)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    env = LowLevelAUV3DEnvV3DirectThrust()

    per_group: List[Dict[str, float]] = []
    for i in range(args.groups):
        seed = args.base_seed + i * 1000
        print(f"\n[Group {i+1}/{args.groups}]  base_seed={seed}")
        res = run_group(model, env, args.episodes, seed, device)
        res["group_index"] = i
        res["base_seed"] = seed
        per_group.append(res)
        print(f"  success_rate={res['success_rate']:.3f}  "
              f"mean_reward={res['mean_reward']:.3f}±{res['std_reward']:.3f}  "
              f"mean_final_err={res['mean_final_error']:.4f}")

    succ = np.array([r["success_rate"] for r in per_group])
    rews = np.array([r["mean_reward"] for r in per_group])
    errs = np.array([r["mean_final_error"] for r in per_group])
    summary = {
        "num_groups": len(per_group),
        "episodes_per_group": args.episodes,
        "success_rate_mean": float(succ.mean()),
        "success_rate_std": float(succ.std()),
        "mean_reward_mean": float(rews.mean()),
        "mean_reward_std": float(rews.std()),
        "mean_final_error_mean": float(np.nanmean(errs)),
        "mean_final_error_std": float(np.nanstd(errs)),
    }
    print("\n========== Multi eval-seed summary ==========")
    print(f"  groups={summary['num_groups']}, eps/group={summary['episodes_per_group']}")
    print(f"  success_rate     = {summary['success_rate_mean']:.3f} ± {summary['success_rate_std']:.3f}")
    print(f"  mean_reward      = {summary['mean_reward_mean']:.3f} ± {summary['mean_reward_std']:.3f}")
    print(f"  mean_final_error = {summary['mean_final_error_mean']:.4f} ± {summary['mean_final_error_std']:.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"checkpoint": ckpt_path, "per_group": per_group, "summary": summary},
                  f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
