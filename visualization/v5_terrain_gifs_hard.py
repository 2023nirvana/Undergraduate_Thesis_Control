"""
对每个地形挑选"最有诊断价值"的 episode 生成 GIF + PNG：
  优先级: collision > out_of_bounds > 最长 fail > 最长 success
重点观察 subgoal 是否被规划进障碍物内部。
"""
import os, sys, argparse
import numpy as np, torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import (
    PursuitEnvDirectThrust, load_v5_nn)
from training.offline_ppo_pretrain import HighLevelActorCritic
from visualization.hq_pursuit_gif import (
    PursuitGIFGenerator, collect_trajectory_from_env,
    RectObstacle as VizRectObstacle)
from evaluation.eval_v5_terrains import make_obstacles


def to_viz_obstacles(obs_list):
    return [VizRectObstacle(o.cx, o.cy, o.w, o.h) for o in obs_list]


def build_env(low, device, terrain, seed, args):
    env = PursuitEnvDirectThrust(
        nn_policy=low, device=device,
        world_size=args.world_size, catch_radius=args.catch_radius,
        max_steps=args.max_steps,
        subgoal_range=0.7, low_steps=50,
        seed=seed, evader_mode="medium",
        v_max_pursuer=args.v_max_pursuer,
        a_max_pursuer=args.a_max_pursuer,
        v_max_evader=args.v_max_evader,
        a_max_evader=args.a_max_evader,
    )
    env.obstacles = make_obstacles(terrain, seed=seed)
    return env


def load_policy(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    pol = HighLevelActorCritic(obs_dim=21, act_dim=2, hidden=(256, 128))
    sd = ckpt.get("model", ckpt.get("actor"))
    pol.load_state_dict(sd, strict=False)
    pol.to(device).eval()
    return pol


def episode_priority(t, min_succ_steps=30, max_succ_steps=400):
    """返回 (优先级, 长度)；优先级越大越想要。
    优先选择"足够长但不超时"的成功 episode（看得到完整追逐过程）。
    其次是 collision / oob / timeout fail。
    最后才是过短的成功 episode。
    """
    coll = bool(getattr(t, "collision", False))
    oob = bool(getattr(t, "out_of_bounds", False))
    succ = bool(t.success)
    n = t.n_steps
    if succ and min_succ_steps <= n <= max_succ_steps:
        # 长成功 episode：长度越接近 max_succ_steps 越优先
        return (5, n)
    if coll:
        return (4, n)
    if oob:
        return (3, n)
    if not succ:  # timeout fail
        return (2, n)
    # 过短成功 episode
    return (1, n)


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", default="checkpoints/v5_td3bc_B/best.pth")
    pa.add_argument("--low-level-ckpt",
                    default="low_near/v5_direct_thrust/checkpoints/best.pth")
    pa.add_argument("--terrains", nargs="+",
                    default=["default", "open", "corridor", "random", "maze"])
    pa.add_argument("--episodes", type=int, default=12,
                    help="每个 terrain 试这么多 ep，挑最有问题的那一集")
    pa.add_argument("--out-dir", default="visualization/gif_terrains_td3bcB_hard")
    pa.add_argument("--world-size", type=float, default=30.0)
    pa.add_argument("--catch-radius", type=float, default=1.0)
    pa.add_argument("--max-steps", type=int, default=6000)
    pa.add_argument("--v-max-pursuer", type=float, default=0.65)
    pa.add_argument("--a-max-pursuer", type=float, default=0.5)
    pa.add_argument("--v-max-evader", type=float, default=0.85)
    pa.add_argument("--a-max-evader", type=float, default=0.25)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--fps", type=int, default=15)
    pa.add_argument("--skip", type=int, default=2)
    args = pa.parse_args()

    device = torch.device("cpu")
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    low = load_v5_nn(os.path.join(PROJECT_ROOT, args.low_level_ckpt), device)
    pol = load_policy(os.path.join(PROJECT_ROOT, args.ckpt), device)
    tag = os.path.basename(os.path.dirname(args.ckpt))

    for terrain in args.terrains:
        trajs = []
        obstacles = None
        for ep in range(args.episodes):
            seed = args.seed + ep * 1000
            env = build_env(low, device, terrain, seed, args)
            obstacles = env.obstacles
            traj = collect_trajectory_from_env(
                env, pol, device, deterministic=True,
                max_steps=args.max_steps)
            # 记录 collision / oob 标志（如果 traj 不存就给 False）
            if not hasattr(traj, "collision"):
                traj.collision = False
            if not hasattr(traj, "out_of_bounds"):
                traj.out_of_bounds = False
            trajs.append(traj)
            print(f"  [{terrain}] ep={ep:2d} steps={traj.n_steps:3d} "
                  f"success={traj.success} coll={traj.collision} oob={traj.out_of_bounds}")

        # 排序：优先级越大越靠前；同优先级里步数越多越靠前
        trajs.sort(key=lambda t: episode_priority(t), reverse=True)
        traj = trajs[0]
        prio = episode_priority(traj)
        if prio[0] == 5:
            label = f"SUCCESS(long) steps={traj.n_steps}"
        elif prio[0] == 4:
            label = f"COLLISION steps={traj.n_steps}"
        elif prio[0] == 3:
            label = f"OOB steps={traj.n_steps}"
        elif prio[0] == 2:
            label = f"TIMEOUT steps={traj.n_steps}"
        else:
            label = f"SUCCESS(short) steps={traj.n_steps}"
        print(f"  >>> picked: {label}")

        gen = PursuitGIFGenerator(
            world_size=args.world_size, catch_radius=args.catch_radius,
            v_max_pursuer=args.v_max_pursuer, v_max_evader=args.v_max_evader,
            a_max_pursuer=args.a_max_pursuer, a_max_evader=args.a_max_evader,
            obstacles=to_viz_obstacles(obstacles))
        out_gif = os.path.join(out_dir, f"{tag}_{terrain}_hard.gif")
        title = f"{tag}  terrain={terrain}  {label}"
        gen.generate_gif(traj, out_gif, fps=args.fps,
                         skip_frames=args.skip, title=title)
        print(f"  -> {out_gif}\n")


if __name__ == "__main__":
    main()
