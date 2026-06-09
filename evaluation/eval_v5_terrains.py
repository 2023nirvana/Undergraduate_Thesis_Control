"""
V5 高层多地形评估
==================
对训练好的 6 个 v5 高层模型，分别在 4 种障碍物地形（default / open / corridor / random）下评估。
通过 monkey-patch `env.obstacles` 替换默认布局。

用法:
    python evaluation/eval_v5_terrains.py --episodes 20 --device cpu
    python evaluation/eval_v5_terrains.py --episodes 20 --device cuda --ckpt-tag final  # 训练完后
"""
import os, sys, json, argparse, time
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import (
    PursuitEnvDirectThrust, load_v5_nn)
from high_tabular.hrl_v3_real_auv_fixed import RectObstacle
from training.offline_ppo_pretrain import HighLevelActorCritic


# ============== 地形定义 ==============
def make_obstacles(name: str, seed: int):
    """返回 RectObstacle 列表。坐标参考 world_size=30（[-15,15] x [-15,15]）。"""
    if name == "default":
        # 训练时用的固定 13 个矩形
        return [
            RectObstacle(0.0, 2.0, 8.0, 2.0),
            RectObstacle(0.0, -2.0, 2.5, 6.0),
            RectObstacle(-9.0, 9.0, 4.0, 2.0),
            RectObstacle(-10.0, 7.0, 2.0, 4.0),
            RectObstacle(9.0, 9.0, 4.0, 2.0),
            RectObstacle(10.0, 7.0, 2.0, 4.0),
            RectObstacle(-9.0, -9.0, 4.0, 2.0),
            RectObstacle(-10.0, -7.0, 2.0, 4.0),
            RectObstacle(9.0, -9.0, 4.0, 2.0),
            RectObstacle(10.0, -7.0, 2.0, 4.0),
            RectObstacle(-5.5, -5.0, 2.5, 2.5),
            RectObstacle(5.5, 5.0, 2.5, 2.5),
        ]
    if name == "open":
        return []
    if name == "corridor":
        # 中心横向走廊 + 两端通道
        return [
            RectObstacle(0.0, 6.0, 22.0, 1.5),
            RectObstacle(0.0, -6.0, 22.0, 1.5),
            RectObstacle(-13.0, 0.0, 1.5, 4.0),
            RectObstacle(13.0, 0.0, 1.5, 4.0),
            RectObstacle(0.0, 0.0, 3.0, 1.5),  # 中间小障碍
        ]
    if name == "random":
        rng = np.random.default_rng(seed)
        out = []
        n = 8
        for _ in range(n):
            cx = float(rng.uniform(-11, 11))
            cy = float(rng.uniform(-11, 11))
            # 起点附近留空
            if abs(cx) < 3.0 and abs(cy) < 3.0:
                continue
            w = float(rng.uniform(1.5, 3.5))
            h = float(rng.uniform(1.5, 3.5))
            out.append(RectObstacle(cx, cy, w, h))
        return out
    if name == "maze":
        # 类迷宫：纵向+横向墙体
        return [
            RectObstacle(-6.0, 4.0, 1.5, 8.0),
            RectObstacle(0.0, -4.0, 1.5, 8.0),
            RectObstacle(6.0, 4.0, 1.5, 8.0),
            RectObstacle(-3.0, 8.0, 1.5, 4.0),
            RectObstacle(3.0, -8.0, 1.5, 4.0),
        ]
    raise ValueError(f"unknown terrain: {name}")


def build_env(low, device, args, seed):
    return PursuitEnvDirectThrust(
        nn_policy=low, device=device,
        world_size=args.world_size, catch_radius=args.catch_radius,
        max_steps=args.max_steps,
        subgoal_range=args.subgoal_range, low_steps=args.low_steps,
        seed=seed, evader_mode=args.evader_mode,
        v_max_pursuer=args.v_max_pursuer,
        a_max_pursuer=args.a_max_pursuer,
        v_max_evader=args.v_max_evader,
        a_max_evader=args.a_max_evader,
        current_enabled=args.current_enabled,
        current_type=args.current_type,
        current_speed_min=args.current_speed_min,
        current_speed_max=args.current_speed_max,
        current_random_direction=not args.current_fixed_direction,
        current_angle=args.current_angle,
        current_variation_amplitude=args.current_variation_amplitude,
        current_variation_frequency=args.current_variation_frequency,
    )


def load_policy(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    pol = HighLevelActorCritic(obs_dim=21, act_dim=2, hidden=(256, 128))
    sd = ckpt.get("model", ckpt.get("actor"))
    if sd is None:
        raise ValueError(f"No 'model' or 'actor' in {ckpt_path}: {list(ckpt.keys())}")
    pol.load_state_dict(sd, strict=False)
    pol.to(device).eval()
    return pol


def eval_one(pol, low, terrain, episodes, args, device):
    rews, succs, ep_steps, cap_steps, oob, coll = [], 0, [], [], 0, 0
    for ep in range(episodes):
        seed = args.seed + ep * 1000
        env = build_env(low, device, args, seed=seed)
        env.obstacles = make_obstacles(terrain, seed=seed)

        obs = env.reset()
        done = False
        ep_r, n = 0.0, 0
        captured = False
        last_info = {}
        while not done:
            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=device).unsqueeze(0)
            with torch.no_grad():
                a, _ = pol.get_action(obs_t, deterministic=True)
            a_np = a[0].cpu().numpy()
            obs, r, done, info = env.step(a_np)
            ep_r += float(r)
            n += 1
            last_info = info
            if info.get("captured", False):
                captured = True
                cap_steps.append(n)
                break
            if n >= args.max_steps:
                break
        if captured:
            succs += 1
        if last_info.get("out_of_bounds", False):
            oob += 1
        if last_info.get("collision", False):
            coll += 1
        rews.append(ep_r)
        ep_steps.append(n)

    return {
        "mean_reward": float(np.mean(rews)),
        "std_reward": float(np.std(rews)),
        "success_rate": succs / max(1, episodes),
        "mean_steps": float(np.mean(ep_steps)),
        "mean_cap_steps": float(np.mean(cap_steps)) if cap_steps else 0.0,
        "out_of_bounds_rate": oob / max(1, episodes),
        "collision_rate": coll / max(1, episodes),
        "n_episodes": episodes,
    }


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--episodes", type=int, default=20)
    pa.add_argument("--device", type=str, default="cpu",
                    choices=["cpu", "cuda"])
    pa.add_argument("--ckpts", nargs="+", default=[
        "v5_bppo_A", "v5_bppo_B",
        "v5_iql_A", "v5_iql_B",
        "v5_td3bc_A", "v5_td3bc_B",
    ])
    pa.add_argument("--ckpt-tag", default="best",
                    choices=["best", "final", "latest"])
    pa.add_argument("--terrains", nargs="+",
                    default=["default", "open", "corridor", "random", "maze"])
    pa.add_argument("--low-level-ckpt",
                    default="low_near/v5_direct_thrust/checkpoints/best.pth")
    pa.add_argument("--world-size", type=float, default=30.0)
    pa.add_argument("--catch-radius", type=float, default=1.0)
    pa.add_argument("--subgoal-range", type=float, default=0.7)
    pa.add_argument("--low-steps", type=int, default=50)
    pa.add_argument("--max-steps", type=int, default=6000)
    pa.add_argument("--evader-mode", default="medium")
    pa.add_argument("--v-max-pursuer", type=float, default=0.65)
    pa.add_argument("--a-max-pursuer", type=float, default=0.5)
    pa.add_argument("--v-max-evader", type=float, default=0.85)
    pa.add_argument("--a-max-evader", type=float, default=0.25)
    pa.add_argument("--current-enabled", type=lambda x: bool(int(x)), default=None)
    pa.add_argument("--current-type", type=str, default=None,
                    choices=[None, "constant", "variable", "tidal", "spatial"])
    pa.add_argument("--current-speed-min", type=float, default=0.0)
    pa.add_argument("--current-speed-max", type=float, default=0.0)
    pa.add_argument("--current-fixed-direction", action="store_true")
    pa.add_argument("--current-angle", type=float, default=0.0)
    pa.add_argument("--current-variation-amplitude", type=float, default=None)
    pa.add_argument("--current-variation-frequency", type=float, default=None)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--output",
                    default="evaluation/v5_terrain_results.json")
    args = pa.parse_args()

    device = torch.device(args.device if torch.cuda.is_available()
                          or args.device == "cpu" else "cpu")
    print(f"Device: {device}  |  episodes={args.episodes}")
    print(f"Ckpts:    {args.ckpts}")
    print(f"Terrains: {args.terrains}\n")

    low = load_v5_nn(args.low_level_ckpt, device)

    results = {}
    t0 = time.time()
    for ckpt_name in args.ckpts:
        ckpt_path = os.path.join(
            PROJECT_ROOT, "checkpoints",
            ckpt_name, f"{args.ckpt_tag}.pth")
        # 如果指定的 tag 不存在或对应 step 太低（如 td3bc_A 还在训），fallback 到 latest
        chosen = ckpt_path
        if args.ckpt_tag == "final" and os.path.exists(ckpt_path):
            try:
                _c = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                _s = _c.get("total_steps", 0)
                _latest = os.path.join(PROJECT_ROOT, "checkpoints",
                                       ckpt_name, "latest.pth")
                if os.path.exists(_latest):
                    _cl = torch.load(_latest, map_location="cpu", weights_only=False)
                    if _cl.get("total_steps", 0) > _s + 100000:
                        chosen = _latest
                        print(f"[fallback] {ckpt_name}: final.pth step={_s} "
                              f"< latest.pth step={_cl.get('total_steps','?')}, using latest")
            except Exception as e:
                print(f"[warn] fallback check failed for {ckpt_name}: {e}")
        if not os.path.exists(chosen):
            print(f"[skip] {chosen} not found")
            continue
        pol = load_policy(chosen, device)
        results[ckpt_name] = {}
        for terrain in args.terrains:
            t1 = time.time()
            r = eval_one(pol, low, terrain,
                         args.episodes, args, device)
            dt = time.time() - t1
            results[ckpt_name][terrain] = r
            print(f"{ckpt_name:14s} | {terrain:9s} | "
                  f"sr={r['success_rate']*100:5.1f}%  "
                  f"rew={r['mean_reward']:7.1f}±{r['std_reward']:5.1f}  "
                  f"steps={r['mean_steps']:5.0f}  "
                  f"cap={r['mean_cap_steps']:5.0f}  "
                  f"oob={r['out_of_bounds_rate']*100:4.0f}%  "
                  f"coll={r['collision_rate']*100:4.0f}%  "
                  f"({dt:5.1f}s)")
        print()

    print(f"\nTotal time: {time.time()-t0:.1f}s")

    out_path = os.path.join(PROJECT_ROOT, args.output)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)
    print(f"Saved: {out_path}")

    # Markdown 表
    print("\n=== Success Rate (%) ===")
    terrains = args.terrains
    header = "| ckpt | " + " | ".join(terrains) + " |"
    sep = "|" + "---|" * (len(terrains) + 1)
    print(header); print(sep)
    for ck, td in results.items():
        row = [ck] + [f"{td[t]['success_rate']*100:.0f}"
                       if t in td else "-" for t in terrains]
        print("| " + " | ".join(row) + " |")

    print("\n=== Mean Reward ===")
    print(header); print(sep)
    for ck, td in results.items():
        row = [ck] + [f"{td[t]['mean_reward']:.1f}"
                       if t in td else "-" for t in terrains]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
