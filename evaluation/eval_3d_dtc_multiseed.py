"""3D-DTC 多种子聚合评估脚本
================================================================

读取 ``low_near_3d/v5_3d_direct_thrust_seed*/checkpoints/best.pth``（或通过
``--exp-glob`` 自定义匹配模式），对每个种子独立运行 ``--episodes`` 个评估回合，
统计：成功率、平均回报、平均最终位置误差。最终输出多种子的 ``mean ± std`` 表格，
便于补在论文 3D-DTC 部分。

用法::

    # 默认评估 scripts/train_v5_3d_direct_thrust_multiseed.sh 产出的 5 个种子
    python evaluation/eval_3d_dtc_multiseed.py --episodes 30

    # 自定义实验名 glob 与回合数
    python evaluation/eval_3d_dtc_multiseed.py \
        --exp-glob 'v5_3d_direct_thrust_seed*' --episodes 50 \
        --output evaluation/v5_3d_dtc_multiseed.json
"""
from __future__ import annotations
import argparse
import glob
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


def evaluate_checkpoint(ckpt_path: str, episodes: int, eval_seed: int, device: torch.device) -> Dict[str, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    obs_dim = int(ckpt["obs_dim"])
    act_dim = int(ckpt["act_dim"])
    config = ckpt.get("config", {})
    hidden = config.get("network", {}).get("feature_extractor", {}).get("hidden_sizes", [256, 128])

    model = GaussianActorCritic(obs_dim, act_dim, hidden=tuple(hidden)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    env = LowLevelAUV3DEnvV3DirectThrust()

    rewards: List[float] = []
    final_errors: List[float] = []
    success = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=eval_seed + ep)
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
        "checkpoint": ckpt_path,
        "episodes": episodes,
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "success_rate": float(success / max(1, episodes)),
        "mean_final_error": float(np.nanmean(final_errors)) if final_errors else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3D-DTC 多种子聚合评估")
    parser.add_argument("--root", type=str, default=os.path.join(PROJECT_ROOT, "low_near_3d"),
                        help="训练输出根目录（默认 low_near_3d）")
    parser.add_argument("--exp-glob", type=str, default="v5_3d_direct_thrust_seed*",
                        help="实验名匹配模式 (相对 --root)")
    parser.add_argument("--ckpt-name", type=str, default="best.pth",
                        help="检查点文件名 (默认 best.pth)")
    parser.add_argument("--episodes", type=int, default=30,
                        help="每个种子评估回合数")
    parser.add_argument("--eval-seed", type=int, default=10000,
                        help="评估随机数起点，保证不同 ckpt 用同一组评估回合")
    parser.add_argument("--output", type=str, default=os.path.join(PROJECT_ROOT, "evaluation", "v5_3d_dtc_multiseed.json"),
                        help="结果 JSON 输出路径")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pattern = os.path.join(args.root, args.exp_glob, "checkpoints", args.ckpt_name)
    ckpts = sorted(glob.glob(pattern))
    if not ckpts:
        raise SystemExit(f"No checkpoints matched: {pattern}")
    print(f"Found {len(ckpts)} checkpoint(s):")
    for c in ckpts:
        print(f"  {c}")

    per_seed: List[Dict[str, float]] = []
    for c in ckpts:
        seed_tag = os.path.basename(os.path.dirname(os.path.dirname(c)))
        print(f"\n[Eval] {seed_tag}")
        res = evaluate_checkpoint(c, args.episodes, args.eval_seed, device)
        res["seed_tag"] = seed_tag
        per_seed.append(res)
        print(f"  success_rate={res['success_rate']:.3f}  "
              f"mean_reward={res['mean_reward']:.3f}±{res['std_reward']:.3f}  "
              f"mean_final_err={res['mean_final_error']:.4f}")

    succ = np.array([r["success_rate"] for r in per_seed])
    rews = np.array([r["mean_reward"] for r in per_seed])
    errs = np.array([r["mean_final_error"] for r in per_seed])
    summary = {
        "num_seeds": len(per_seed),
        "episodes_per_seed": args.episodes,
        "success_rate_mean": float(succ.mean()),
        "success_rate_std": float(succ.std()),
        "mean_reward_mean": float(rews.mean()),
        "mean_reward_std": float(rews.std()),
        "mean_final_error_mean": float(np.nanmean(errs)),
        "mean_final_error_std": float(np.nanstd(errs)),
    }
    print("\n========== Multi-seed summary ==========")
    print(f"  seeds={summary['num_seeds']}, eps/seed={summary['episodes_per_seed']}")
    print(f"  success_rate     = {summary['success_rate_mean']:.3f} ± {summary['success_rate_std']:.3f}")
    print(f"  mean_reward      = {summary['mean_reward_mean']:.3f} ± {summary['mean_reward_std']:.3f}")
    print(f"  mean_final_error = {summary['mean_final_error_mean']:.4f} ± {summary['mean_final_error_std']:.4f}")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"per_seed": per_seed, "summary": summary}, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
