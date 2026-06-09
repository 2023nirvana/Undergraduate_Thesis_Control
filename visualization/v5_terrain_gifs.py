"""
为每种地形渲染一张 GIF（用 td3bc_A，最强 reward 模型）。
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


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--ckpt", default="checkpoints/v5_td3bc_A/best.pth")
    pa.add_argument("--low-level-ckpt",
                    default="low_near/v5_direct_thrust/checkpoints/best.pth")
    pa.add_argument("--terrains", nargs="+",
                    default=["default", "open", "corridor", "random", "maze"])
    pa.add_argument("--episodes", type=int, default=5,
                    help="每个 terrain 试这么多 ep，挑成功且最短的")
    pa.add_argument("--out-dir", default="visualization/gif_terrains")
    pa.add_argument("--world-size", type=float, default=30.0)
    pa.add_argument("--catch-radius", type=float, default=1.0)
    pa.add_argument("--max-steps", type=int, default=6000)
    pa.add_argument("--v-max-pursuer", type=float, default=0.65)
    pa.add_argument("--a-max-pursuer", type=float, default=0.5)
    pa.add_argument("--v-max-evader", type=float, default=0.85)
    pa.add_argument("--a-max-evader", type=float, default=0.25)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--fps", type=int, default=20)
    pa.add_argument("--skip", type=int, default=2)
    args = pa.parse_args()

    device = torch.device("cpu")
    print(f"Device: {device}  ckpt: {args.ckpt}")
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
            obstacles = env.obstacles  # for renderer
            traj = collect_trajectory_from_env(
                env, pol, device, deterministic=True,
                max_steps=args.max_steps)
            trajs.append(traj)
            print(f"  [{terrain}] ep={ep} steps={traj.n_steps} "
                  f"success={traj.success}")
        # pick: success 最短，否则最长
        ok = [t for t in trajs if t.success]
        if ok:
            traj = min(ok, key=lambda t: t.n_steps)
            label = f"SUCCESS steps={traj.n_steps}"
        else:
            traj = max(trajs, key=lambda t: t.n_steps)
            label = f"FAIL steps={traj.n_steps}"
        gen = PursuitGIFGenerator(
            world_size=args.world_size, catch_radius=args.catch_radius,
            v_max_pursuer=args.v_max_pursuer, v_max_evader=args.v_max_evader,
            a_max_pursuer=args.a_max_pursuer, a_max_evader=args.a_max_evader,
            obstacles=to_viz_obstacles(obstacles))
        out = os.path.join(out_dir, f"{tag}_{terrain}.gif")
        title = f"{tag}  terrain={terrain}  {label}"
        gen.generate_gif(traj, out, fps=args.fps,
                         skip_frames=args.skip, title=title)
        print(f"  -> {out}")


if __name__ == "__main__":
    main()
