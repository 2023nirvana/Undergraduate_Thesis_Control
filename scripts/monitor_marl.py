"""
自主监控脚本 — marl_n3_b 训练夜间守护进程
================================================

逻辑:
  1. 每 POLL_INTERVAL 秒读取训练 log，提取最新的 eval sr / 更新号。
  2. 如果连续 DECLINE_WINDOW 次 eval 的 sr 都在下降 → 中止并启动 fallback run。
  3. 如果训练进程已退出，尝试判断是否正常完成或崩溃。
  4. 写监控事件到 monitor.log。

用法:
    python scripts/monitor_marl.py &    # 后台运行
"""

import os
import re
import subprocess
import sys
import time
from collections import deque
from datetime import datetime

# ---- 配置 ----
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRAIN_LOG = os.path.join(PROJECT_ROOT, "logs", "marl_n3_b.log")
FALLBACK_LOG = os.path.join(PROJECT_ROOT, "logs", "marl_n3_c.log")
MONITOR_LOG = os.path.join(PROJECT_ROOT, "logs", "marl_monitor.log")
CKPT_B = os.path.join(PROJECT_ROOT, "checkpoints", "marl_n3_b")
CKPT_C = os.path.join(PROJECT_ROOT, "checkpoints", "marl_n3_c")
LOW_CKPT = os.path.join(PROJECT_ROOT, "low_near", "v5_direct_thrust", "checkpoints", "best.pth")
TRAIN_SCRIPT = os.path.join(PROJECT_ROOT, "multi_agent_pursuit", "training", "train_mappo.py")

POLL_INTERVAL = 300        # 每 5 分钟检查一次
DECLINE_WINDOW = 4         # 连续 4 次 eval sr 下降则触发重启
MIN_UPDATES_BEFORE_JUDGE = 30  # 至少等待 30 次更新再开始判断趋势
SUCCESS_TARGET = 0.45      # 达到此 eval sr 则认为训练成功


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def mlog(msg):
    line = f"[{now()}] {msg}"
    print(line, flush=True)
    with open(MONITOR_LOG, "a") as f:
        f.write(line + "\n")


def get_train_pid(script_name="train_mappo.py"):
    """查找运行中的训练进程 PID。"""
    try:
        out = subprocess.check_output(
            ["pgrep", "-f", script_name], text=True
        ).strip()
        pids = [int(p) for p in out.split() if p.strip()]
        return pids[0] if pids else None
    except subprocess.CalledProcessError:
        return None


def parse_train_log(path):
    """从 log 文件提取所有 [upd N step M] 行和 [eval] 行。"""
    updates = []   # list of (upd, step, sr, ep_len, ent)
    evals = []     # list of (upd, eval_sr)

    if not os.path.exists(path):
        return updates, evals

    last_upd = 0
    with open(path) as f:
        for line in f:
            m = re.search(
                r"\[upd\s+(\d+) step\s+(\d+)\].*sr=([0-9.]+).*ep_len=([0-9.]+).*ent=([0-9.]+)",
                line,
            )
            if m:
                upd, step = int(m.group(1)), int(m.group(2))
                sr, ep_len, ent = float(m.group(3)), float(m.group(4)), float(m.group(5))
                updates.append((upd, step, sr, ep_len, ent))
                last_upd = upd

            m2 = re.search(r"\[eval\] sr=([0-9.]+)", line)
            if m2:
                evals.append((last_upd, float(m2.group(1))))

    return updates, evals


def start_fallback_run():
    """当主 run 发散时，用更保守的超参启动 fallback run marl_n3_c。"""
    os.makedirs(CKPT_C, exist_ok=True)
    cmd = [
        "nohup", "python", "-u", TRAIN_SCRIPT,
        "--low-ckpt", LOW_CKPT,
        "--save-dir", CKPT_C,
        "--n-pursuers", "3",
        "--total-steps", "150000",
        "--low-steps", "10",
        "--max-steps", "1500",
        "--rollout-steps", "512",
        "--ppo-epochs", "10",
        "--entropy-coef", "0.001",   # 更保守
        "--lr-actor", "1e-4",         # 更小学习率
        "--log-interval", "1",
        "--eval-interval", "10",
        "--eval-episodes", "10",
        "--device", "cuda",
    ]
    with open(FALLBACK_LOG, "w") as logf:
        proc = subprocess.Popen(cmd, stdout=logf, stderr=logf,
                                cwd=PROJECT_ROOT)
    mlog(f"[FALLBACK] Started marl_n3_c (PID={proc.pid}), "
         f"entropy_coef=0.001, lr=1e-4")
    return proc.pid


def main():
    mlog("=== Monitor started for marl_n3_b ===")
    mlog(f"  poll_interval={POLL_INTERVAL}s, decline_window={DECLINE_WINDOW}, "
         f"min_updates={MIN_UPDATES_BEFORE_JUDGE}")

    recent_eval_sr = deque(maxlen=DECLINE_WINDOW)
    fallback_started = False
    prev_n_updates = 0

    while True:
        time.sleep(POLL_INTERVAL)

        pid = get_train_pid("train_mappo.py")
        updates, evals = parse_train_log(TRAIN_LOG)

        if not updates:
            mlog("  No updates yet in log.")
            if pid is None:
                mlog("  WARNING: training process not found. Waiting...")
            continue

        last_upd, last_step, last_sr, last_eplen, last_ent = updates[-1]

        # 进度日志
        if last_upd != prev_n_updates:
            mlog(f"  Progress: upd={last_upd} step={last_step} "
                 f"sr={last_sr:.3f} ep_len={last_eplen:.1f} ent={last_ent:.3f} "
                 f"(pid={pid})")
            prev_n_updates = last_upd

        # 收集最近 eval sr
        if evals:
            for eu, esr in evals:
                if not recent_eval_sr or recent_eval_sr[-1] != esr:
                    recent_eval_sr.append(esr)
                    mlog(f"  [eval recorded] upd={eu} eval_sr={esr:.3f} "
                         f"(window={list(recent_eval_sr)})")

        # 检查是否达到目标
        if evals and evals[-1][1] >= SUCCESS_TARGET:
            mlog(f"  *** SUCCESS! eval_sr={evals[-1][1]:.3f} >= {SUCCESS_TARGET} ***")
            mlog(f"  Best checkpoint at: {CKPT_B}/best.pth")
            # 不停止，继续优化
            continue

        # 发散检测: 连续 DECLINE_WINDOW 次 eval sr 单调递减
        if (not fallback_started
                and last_upd >= MIN_UPDATES_BEFORE_JUDGE
                and len(recent_eval_sr) == DECLINE_WINDOW):
            sr_list = list(recent_eval_sr)
            is_declining = all(sr_list[i] >= sr_list[i + 1]
                               for i in range(len(sr_list) - 1))
            if is_declining and sr_list[-1] < 0.15:
                mlog(f"  !!! DIVERGENCE DETECTED: eval_sr {sr_list} "
                     f"monotonically declining → killing and restarting")
                if pid:
                    subprocess.run(["kill", str(pid)], check=False)
                    mlog(f"  Killed training PID={pid}")
                fallback_pid = start_fallback_run()
                fallback_started = True
                # 重置窗口，监控 fallback run
                recent_eval_sr.clear()
                TRAIN_LOG_CURRENT = FALLBACK_LOG
                continue

        # 进程已退出
        if pid is None:
            mlog("  Training process exited.")
            if evals:
                best_eval = max(e[1] for e in evals)
                mlog(f"  Best eval_sr achieved: {best_eval:.3f}")
            if not fallback_started:
                mlog("  Training completed normally (or crashed without update). "
                     "No fallback needed.")
            mlog("=== Monitor shutting down ===")
            break


if __name__ == "__main__":
    main()
