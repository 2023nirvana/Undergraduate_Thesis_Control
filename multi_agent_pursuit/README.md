# Multi-Agent Cooperative Pursuit (Encirclement)

多智能体协作追逃 / 围捕模块。

## 设计概览

| 层级 | 模型 | 备注 |
|---|---|---|
| 底层（每个追击者） | **复用 v5 直接推力 NN** (`low_near/v5_direct_thrust`) | 不再训练 |
| 高层（每个追击者） | **新 MAPPO Actor**（去中心化执行） | 本模块训练 |
| 高层 Critic | **集中式 Critic**（CTDE） | 全局观测拼接 |

- N 个追击者 + 1 个逃逸者，目标 = **任意一个追击者捕获 evader**。
- 围捕鼓励：奖励中加入 **角度均匀分布** 项，让 N 个追击者从不同角度逼近，逃逸者无路可逃。
- 协作 PPO：MAPPO（共享策略 + 集中 Critic）。
- 观测：每个追击者的 ego-centric 观测 = 自身状态 + 相对 evader + 相对队友 + LIDAR。
- N 灵活（默认 3），队友维度通过排序 + padding + mask 处理。

## 文件结构

```
multi_agent_pursuit/
├── README.md              ← 本文档
├── env/
│   └── multi_pursuit_env.py    ← 多智能体围捕环境
├── networks/
│   └── mappo_actor_critic.py   ← MAPPO Actor (decentralized) + 集中 Critic
├── training/
│   └── train_mappo.py          ← MAPPO 训练循环
└── configs/
    └── default.yaml            ← 默认配置
```

## 奖励设计（每步给团队的共享奖励）

| 项 | 公式 | 系数 (默认) |
|---|---|---|
| 捕获 | `+R_catch` 当 `min_d < r_catch` | 200 |
| 距离改善 | `mean_i (last_d_i - cur_d_i)` | 5.0 |
| **围捕角度均匀度** | `1 - circular_std(angles)/π` | 2.0 |
| **包围紧致度** | `-(min_d + max_d) / 2` 归一化 | 0.5 |
| 互相碰撞惩罚 | `−1` 每发生一次 pursuer-pursuer 碰撞 | 5.0 |
| 障碍碰撞惩罚 | `−1` 每发生一次 obstacle 碰撞 | 2.0 |
| 出界惩罚 | `−R_oob` | 100 |
| 时间惩罚 | `−c_t` 每 high-step | 0.2 |

`角度均匀度` 用环形（圆周）统计：把每个追击者相对 evader 的方位角放到单位圆上，
均匀分布时圆周向量和 $|\bar{z}|$ 接近 0；越聚集越接近 1。`uniformity = 1 - |\bar{z}|`.

## 快速试跑

```bash
# 训练 (3 追击者, 默认配置)
python multi_agent_pursuit/training/train_mappo.py --n-pursuers 3 \
    --total-steps 1000000 --save-dir checkpoints/marl_n3_a

# 评估 (生成 GIF)
python multi_agent_pursuit/training/train_mappo.py --eval-only \
    --ckpt checkpoints/marl_n3_a/best.pth --episodes 20
```
