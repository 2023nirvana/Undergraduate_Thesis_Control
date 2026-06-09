"""
V5 多地形 GIF（fine-grained 版）
================================
- 用 env.info["sub_traj_p/e"] 收集 inner-step 级精细轨迹（消除"穿墙"视觉错觉）
- 在主图上画 **全部 subgoal 历史** + 当前 subgoal 高亮
- 障碍物用半透明矩形

用法:
    python visualization/v5_terrain_gifs_v2.py --ckpt checkpoints/v5_td3bc_A/best.pth
"""
import os, sys, argparse
import numpy as np, torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrow
from matplotlib.animation import FuncAnimation, PillowWriter

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from high_tabular.hrl_v3_real_auv_direct_thrust import (
    PursuitEnvDirectThrust, load_v5_nn)
from training.offline_ppo_pretrain import HighLevelActorCritic
from evaluation.eval_v5_terrains import make_obstacles


# ----------- 收集 -----------

def collect_fine(env, pol, device, max_high_steps=240):
    """逐 inner-step 收集追击者/逃逸者位置，每个 high-step 记录 subgoal。"""
    obs = env.reset()
    fine_p, fine_e = [], []
    sub_p_per_high = []  # 每个 high-step 起点处的追击者位置 (用于 subgoal 起点)
    subgoals = []
    captured = False
    out_of_bounds = False
    collision_flag = False
    high_step = 0
    while high_step < max_high_steps:
        eta = env.auv_env.inner.dynamics.eta
        p_pos = np.array([eta[0], eta[1]])
        e_pos = env.e.copy()
        # 把 high-step 起点加入 fine（保证连续）
        fine_p.append(p_pos.copy())
        fine_e.append(e_pos.copy())
        sub_p_per_high.append(p_pos.copy())

        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=device).unsqueeze(0)
            a, _ = pol.get_action(obs_t, deterministic=True)
        a_np = a[0].cpu().numpy()

        # 计算 subgoal（绝对世界坐标）
        sg = p_pos + a_np * env.subgoal_range
        subgoals.append(sg)

        obs, _, done, info = env.step(a_np)
        for pp in info.get("sub_traj_p", []):
            fine_p.append(np.asarray(pp))
        for ee in info.get("sub_traj_e", []):
            fine_e.append(np.asarray(ee))
        if info.get("captured"):
            captured = True
        if info.get("out_of_bounds"):
            out_of_bounds = True
        if info.get("collision"):
            collision_flag = True
        high_step += 1
        if done:
            break
    return {
        "fine_p": np.array(fine_p),
        "fine_e": np.array(fine_e),
        "sub_p": np.array(sub_p_per_high),
        "subgoals": np.array(subgoals),
        "n_high": high_step,
        "captured": captured,
        "out_of_bounds": out_of_bounds,
        "collision": collision_flag,
    }


# ----------- 渲染 -----------

def render_gif(traj, obstacles, save_path, args, title):
    half = args.world_size / 2
    fine_p, fine_e = traj["fine_p"], traj["fine_e"]
    subgoals = traj["subgoals"]
    sub_p = traj["sub_p"]
    n_high = traj["n_high"]
    inner_per_high = max(1, len(fine_p) // max(1, n_high + 1))

    # 选要绘制的帧（每 high-step 一帧；为了流畅可加一些 inner 中间帧）
    skip_high = max(1, args.skip)
    high_indices = list(range(0, n_high, skip_high))
    if not high_indices or high_indices[-1] != n_high - 1:
        high_indices.append(n_high - 1)

    fig, ax = plt.subplots(figsize=(10, 10))

    def draw_static():
        ax.clear()
        # 边界
        ax.add_patch(Rectangle((-half, -half), args.world_size, args.world_size,
                               fill=False, edgecolor="#888", linewidth=2))
        # 障碍
        for o in obstacles:
            ax.add_patch(Rectangle(
                (o.cx - o.w / 2, o.cy - o.h / 2), o.w, o.h,
                facecolor="#7a7a7a", edgecolor="#333", alpha=0.85, zorder=2))
        ax.set_xlim(-half - 1, half + 1)
        ax.set_ylim(-half - 1, half + 1)
        ax.set_aspect("equal")
        ax.grid(alpha=0.2)

    def update(frame_idx):
        h = high_indices[frame_idx]
        # 对应 fine 中的 cutoff（每个 high-step ≈ inner_per_high 个点）
        n_fine_cut = min(len(fine_p), (h + 1) * inner_per_high + 1)
        draw_static()

        # 已走过的 fine 轨迹（细线）
        if n_fine_cut > 1:
            ax.plot(fine_p[:n_fine_cut, 0], fine_p[:n_fine_cut, 1],
                    color="#2E86AB", linewidth=1.4, alpha=0.85,
                    zorder=4, label="Pursuer")
            ax.plot(fine_e[:n_fine_cut, 0], fine_e[:n_fine_cut, 1],
                    color="#C73E1D", linewidth=1.4, alpha=0.85,
                    zorder=4, label="Evader")

        # ===== Subgoal 全历史（淡色） =====
        if h >= 1:
            past_sg = subgoals[:h]
            ax.scatter(past_sg[:, 0], past_sg[:, 1], s=22,
                       facecolors="none", edgecolors="#F18F01",
                       linewidths=0.8, alpha=0.55, zorder=5,
                       label=f"past subgoals ({h})")
            # 把 subgoal 起点 → subgoal 的细虚线（轻量）
            for i in range(h):
                ax.plot([sub_p[i, 0], past_sg[i, 0]],
                        [sub_p[i, 1], past_sg[i, 1]],
                        color="#F18F01", alpha=0.18, linewidth=0.7, zorder=3)

        # ===== 当前 subgoal 高亮 =====
        if h < len(subgoals):
            cur_sg = subgoals[h]
            cur_p = sub_p[h]
            ax.plot([cur_p[0], cur_sg[0]], [cur_p[1], cur_sg[1]],
                    color="#F18F01", linestyle="--",
                    linewidth=1.8, alpha=0.9, zorder=6)
            ax.scatter(cur_sg[0], cur_sg[1], s=180, marker="*",
                       c="#F18F01", edgecolors="white",
                       linewidths=1.2, zorder=10, label="current subgoal")

        # 当前位置
        if n_fine_cut > 0:
            p_now = fine_p[n_fine_cut - 1]
            e_now = fine_e[n_fine_cut - 1]
            ax.scatter(p_now[0], p_now[1], s=120, c="#2E86AB",
                       edgecolors="white", linewidths=1.0, zorder=11)
            ax.scatter(e_now[0], e_now[1], s=90, c="#C73E1D",
                       edgecolors="white", linewidths=1.0, zorder=11)
            # catch radius
            ax.add_patch(Circle(e_now, args.catch_radius, fill=False,
                                edgecolor="#C73E1D", linestyle="--",
                                linewidth=1.2, alpha=0.6, zorder=5))

        # 标题 + 信息
        d_now = (np.linalg.norm(fine_p[n_fine_cut - 1] - fine_e[n_fine_cut - 1])
                 if n_fine_cut > 0 else 0.0)
        status = "SUCCESS" if traj["captured"] else (
            "OOB" if traj["out_of_bounds"] else "RUN")
        ax.set_title(f"{title}\nhigh_step={h}/{n_high}  dist={d_now:.2f}  "
                     f"subgoals={h+1}  status={status}",
                     fontsize=11)
        ax.legend(loc="upper right", fontsize=8)
        if frame_idx % 20 == 0:
            print(f"  frame {frame_idx+1}/{len(high_indices)}")
        return []

    anim = FuncAnimation(fig, update, frames=len(high_indices),
                         interval=1000 / args.fps, blit=False)
    print(f"  rendering {len(high_indices)} frames -> {save_path}")
    anim.save(save_path, writer=PillowWriter(fps=args.fps))
    plt.close(fig)


# ----------- 主 -----------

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
    pa.add_argument("--episodes", type=int, default=5)
    pa.add_argument("--out-dir", default="visualization/gif_terrains_v2")
    pa.add_argument("--world-size", type=float, default=30.0)
    pa.add_argument("--catch-radius", type=float, default=1.0)
    pa.add_argument("--max-steps", type=int, default=6000)
    pa.add_argument("--v-max-pursuer", type=float, default=0.65)
    pa.add_argument("--a-max-pursuer", type=float, default=0.5)
    pa.add_argument("--v-max-evader", type=float, default=0.85)
    pa.add_argument("--a-max-evader", type=float, default=0.25)
    pa.add_argument("--seed", type=int, default=42)
    pa.add_argument("--fps", type=int, default=10)
    pa.add_argument("--skip", type=int, default=1)
    pa.add_argument("--save-all", action="store_true",
                    help="保存每个 episode 的 GIF/PNG（默认只保存最佳成功+最长失败）")
    args = pa.parse_args()

    device = torch.device("cpu")
    print(f"Device: {device}  ckpt: {args.ckpt}")
    out_dir = os.path.join(PROJECT_ROOT, args.out_dir)
    os.makedirs(out_dir, exist_ok=True)

    low = load_v5_nn(os.path.join(PROJECT_ROOT, args.low_level_ckpt), device)
    pol = load_policy(os.path.join(PROJECT_ROOT, args.ckpt), device)
    tag = os.path.basename(os.path.dirname(args.ckpt))

    for terrain in args.terrains:
        candidates = []
        obstacles = None
        for ep in range(args.episodes):
            seed = args.seed + ep * 1000
            env = build_env(low, device, terrain, seed, args)
            obstacles = env.obstacles
            traj = collect_fine(env, pol, device,
                                max_high_steps=args.max_steps // 50)
            ok = traj["captured"]
            print(f"  [{terrain}] ep={ep} high={traj['n_high']} "
                  f"captured={ok} oob={traj['out_of_bounds']} "
                  f"coll={traj['collision']}")
            candidates.append((ok, traj["n_high"], traj, ep))

        if args.save_all:
            # 保存每个 episode
            for ok, nh, traj, ep in candidates:
                if ok:
                    status = "SUCCESS"
                elif traj["out_of_bounds"]:
                    status = "OOB"
                elif traj["collision"]:
                    status = "COLL"
                else:
                    status = "TIMEOUT"
                label = f"{status} high_steps={nh}"
                base = f"{tag}_{terrain}_ep{ep:02d}_{status}_h{nh:03d}"
                out = os.path.join(out_dir, base + ".gif")
                png = os.path.join(out_dir, base + "_final.png")
                title = f"{tag}  terrain={terrain}  ep={ep}  {label}"
                render_gif(traj, obstacles, out, args, title)
                render_static_final(traj, obstacles, png, args, title)
                print(f"  -> {out}")
            print()
            continue

        succ = [c for c in candidates if c[0]]
        if succ:
            _, _, traj, _ = min(succ, key=lambda x: x[1])
            label = f"SUCCESS high_steps={traj['n_high']}"
        else:
            _, _, traj, _ = max(candidates, key=lambda x: x[1])
            label = f"FAIL high_steps={traj['n_high']}"

        out = os.path.join(out_dir, f"{tag}_{terrain}.gif")
        title = f"{tag}  terrain={terrain}  {label}"
        render_gif(traj, obstacles, out, args, title)
        # 同时保存最终静态帧
        png = out.replace(".gif", "_final.png")
        render_static_final(traj, obstacles, png, args, title)
        print(f"  -> {out}\n")


def render_static_final(traj, obstacles, save_path, args, title):
    half = args.world_size / 2
    fine_p, fine_e = traj["fine_p"], traj["fine_e"]
    subgoals = traj["subgoals"]
    sub_p = traj["sub_p"]
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.add_patch(Rectangle((-half, -half), args.world_size, args.world_size,
                           fill=False, edgecolor="#888", linewidth=2))
    for o in obstacles:
        ax.add_patch(Rectangle(
            (o.cx - o.w / 2, o.cy - o.h / 2), o.w, o.h,
            facecolor="#7a7a7a", edgecolor="#333", alpha=0.85, zorder=2))
    ax.plot(fine_p[:, 0], fine_p[:, 1], color="#2E86AB",
            linewidth=1.5, label="Pursuer", zorder=4)
    ax.plot(fine_e[:, 0], fine_e[:, 1], color="#C73E1D",
            linewidth=1.5, label="Evader", zorder=4)
    ax.scatter(subgoals[:, 0], subgoals[:, 1], s=24,
               facecolors="none", edgecolors="#F18F01",
               linewidths=0.9, alpha=0.7, zorder=5,
               label=f"subgoals ({len(subgoals)})")
    for i in range(len(subgoals)):
        ax.plot([sub_p[i, 0], subgoals[i, 0]],
                [sub_p[i, 1], subgoals[i, 1]],
                color="#F18F01", alpha=0.18, linewidth=0.7, zorder=3)
    ax.scatter(fine_p[0, 0], fine_p[0, 1], s=120, marker="o",
               facecolor="white", edgecolor="#2E86AB", linewidths=2,
               zorder=10, label="P start")
    ax.scatter(fine_e[0, 0], fine_e[0, 1], s=120, marker="o",
               facecolor="white", edgecolor="#C73E1D", linewidths=2,
               zorder=10, label="E start")
    ax.scatter(fine_p[-1, 0], fine_p[-1, 1], s=140, c="#2E86AB",
               edgecolors="white", linewidths=1, zorder=10, label="P end")
    ax.scatter(fine_e[-1, 0], fine_e[-1, 1], s=140, c="#C73E1D",
               edgecolors="white", linewidths=1, zorder=10, label="E end")
    ax.add_patch(Circle(fine_e[-1], args.catch_radius, fill=False,
                        edgecolor="#C73E1D", linestyle="--",
                        linewidth=1.2, alpha=0.6, zorder=5))
    ax.set_xlim(-half - 1, half + 1)
    ax.set_ylim(-half - 1, half + 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.2)
    ax.set_title(title, fontsize=11)
    ax.legend(loc="upper right", fontsize=8)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
