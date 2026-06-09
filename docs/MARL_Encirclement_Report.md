# 多追一协同围捕建模、MDP 与评估报告

本文档总结当前 `multi_agent_pursuit/` 模块中的多追一协同围捕任务：从物理建模、分层控制接口、MDP 定义、奖励设计，到本轮 ring-assignment guide 的改进、评估结果与可视化产物。

面向最终毕业设计正文/答辩展示的整合版本见：

```text
docs/Final_Design_MultiPursuit_Section.md
```

## 1. 任务目标

任务场景为二维平面上的 `N` 个追击者围捕 1 个逃逸者。当前主要实验设置为：

- 追击者数量：`N = 3`
- 逃逸者数量：`1`
- 高层动作：每个追击者输出二维子目标位移
- 底层控制：复用已训练好的 v5 直接推力 AUV 神经网络
- 成功条件：不是任意一名追击者接近逃逸者，而是全体追击者同时满足围捕环条件

围捕目标采用 Definition-2 风格的几何条件：

1. 每个追击者到逃逸者距离接近期望围捕半径 `dc`
2. 追击者在逃逸者周围角度分布接近均匀
3. 全体追击者同时满足局部距离与角度条件，才算一次全局围捕成功

因此，这个任务比普通 pursuit 更难：策略必须同时学会“到环上”和“在环上分工站位”。

## 2. 系统建模

### 2.1 追击者低层动力学

每个追击者由一个独立的低层 AUV 仿真器驱动。多智能体环境中使用 `_PursuerAgentSim` 包装底层环境：

- 底层环境：`VelocityCappedDirectThrustEnv`
- 底层模型：`low_near/v5_direct_thrust/checkpoints/best.pth`
- 底层动作：8 维直接推力神经网络输出
- 高层只设置子目标，底层在 `low_steps` 个物理控制步内执行该子目标

当前高层 step 与底层 step 的关系为：

```text
high-level action a_i
  -> subgoal p_i + a_i * subgoal_range
  -> low-level NN controls AUV for low_steps
  -> environment updates pursuers, evader, rewards, done
```

这使高层策略不必直接处理推进器级控制，而是学习围捕几何与协同分工。

### 2.2 逃逸者模型

逃逸者复用单智能体追逃环境中的 evader 运动逻辑。多追一环境中，逃逸者受到所有追击者的加权压力：

- 计算所有追击者到逃逸者的距离
- 近距离追击者权重更高，权重近似正比于 `1 / d^2`
- 用加权追击者位置作为逃逸者的主要威胁源

这样逃逸者会对多智能体合围压力作出反应，而不是只躲最近一个追击者。

### 2.3 环境约束

当前评估中的关键参数来自 checkpoint：

| 参数 | 值 |
|---|---:|
| `n_pursuers` | 3 |
| `subgoal_range` | 0.3 |
| `low_steps` | 10 |
| `max_steps` | 3000 low-level steps |
| `dc` | 3.0 |
| `v_max_evader` | 0.65 |
| `evader_mode` | simple |
| `init_evader_min_dist` | 5.0 |

评估时使用课程进度 `0.18944`，对应 checkpoint `total_steps = 378880` 与 `curriculum_total_steps = 2000000`。

## 3. MDP 定义

该任务可以写成多智能体 Dec-POMDP / CTDE 风格 MDP。

### 3.1 Agent

追击者集合：

```text
I = {1, 2, ..., N}
```

每个追击者共享同一个 actor 网络参数，执行时去中心化，只使用自己的局部观测。

### 3.2 状态

真实环境状态包含：

- 所有追击者的位置、速度、加速度与航向
- 逃逸者的位置、速度、加速度与航向
- 障碍物与边界信息
- 每个追击者的低层 AUV 内部动力学状态
- 围捕课程参数 `delta_d`、`delta_alpha`

集中式 critic 使用全局 state，而不是完整物理状态。代码中：

```text
state_dim = N * (own_feat + rel_evader_feat)
```

当前每个 agent 的 critic block 包含自身运动信息和相对逃逸者信息。

### 3.3 观测

每个追击者的局部观测是 ego-centric 的固定维度向量：

```text
o_i = [
  own features,
  relative evader features,
  nearest teammate features,
  lidar features
]
```

具体包括：

- `own`：速度、加速度、边界距离、归一化位置模长
- `rel_evader`：相对位置、相对速度、距离、朝向对齐度
- `team`：最近 `K` 个队友的相对位置、相对速度、距离
- `lidar`：8 个方向的障碍/边界射线距离

对于 `N=3, K=2`，每个 agent 的观测维度约为 30。

### 3.4 动作

高层 actor 输出：

```text
a_i in [-1, 1]^2
```

动作含义是归一化二维子目标位移：

```text
subgoal_i = p_i + a_i * subgoal_range
```

底层 v5 直接推力模型负责把该子目标转换为推进器动作。

### 3.5 转移

环境转移由以下过程组成：

1. 高层动作为每个追击者设置子目标
2. 每个追击者底层控制器执行 `low_steps` 步
3. 逃逸者根据多追击者压力更新位置
4. 处理障碍物、边界与追击者间软碰撞
5. 检查是否满足全局围捕条件
6. 计算 per-agent 奖励并返回下一观测

### 3.6 终止条件

episode 在以下任一条件满足时终止：

- 全局围捕成功
- 任一追击者出界
- 达到最大 high-level 步数

当前 `max_steps = 3000` 且 `low_steps = 10`，所以最大 high-level 步数为 300。

## 4. 成功判定

设逃逸者位置为 `e`，追击者位置为 `p_i`，期望围捕半径为 `dc`。

距离条件：

```text
| ||p_i - e|| - dc | < delta_d
```

角度条件：

1. 计算每个追击者相对逃逸者的方位角
2. 按角度排序
3. 理想相邻夹角为 `2pi / N`
4. 每个追击者与左右邻居的夹角误差均小于 `delta_alpha`

全局成功要求所有追击者同时满足上述条件。

## 5. 奖励设计

当前 `MultiPursuitEnvV2` 使用 GERD 风格奖励，并加入密集进度项。

### 5.1 全局成功奖励

当全局围捕成功时：

```text
R_i = R_GLOBAL
```

所有追击者获得相同全局奖励。

### 5.2 局部完成奖励

如果某个追击者已经满足自己的局部围捕条件：

```text
R_i = R_LOCAL + collision_penalty_i
```

这鼓励个体先完成自己的几何位置，而不是所有 credit 都等到最终全局成功才出现。

### 5.3 GERD 共享步奖励

环境使用两个全局几何项：

```text
Rf = exp(-k1 * || sum(e - p_i) ||) - 1
Rd = exp(-k2 * sum((||p_i - e|| - dc)^2)) - 1
Rstep = w1 * Rf + w2 * Rd
```

含义：

- `Rf` 鼓励追击者围绕逃逸者形成平衡合力
- `Rd` 鼓励所有追击者位于期望半径 `dc` 附近

### 5.4 密集距离进度奖励

为了缓解稀疏奖励，加入每个追击者自己的半径误差进度：

```text
r_approach_i = 3.0 * (|d_prev_i - dc| - |d_cur_i - dc|)
```

如果追击者更接近期望环，则奖励为正。

### 5.5 密集角度进度奖励

当前任务真正困难点是角度分布。环境加入：

```text
r_angle_i = w_angle * (alpha_err_prev_i - alpha_err_cur_i)
```

如果某个追击者让局部角度间距更接近理想值，则获得正奖励。

### 5.6 碰撞、出界与时间惩罚

奖励还包括：

- 障碍物碰撞惩罚
- 追击者间软碰撞惩罚
- 出界强惩罚
- 每步时间惩罚

这些项避免策略通过拥挤、撞墙或拖延获得伪优势。

## 6. 本轮改进：Ring Assignment Guide

原有 APF guide 包含：

- 吸引到 `dc` 环
- 追击者间排斥
- 速度阻尼

APF 能让追击者靠近环，但不显式决定“谁站哪个角度槽位”。由于成功条件要求角度均匀，APF 的指导上限受限。

本轮新增 `RingAssignmentGuidePolicy`：

1. 在逃逸者周围构造 `N` 个均匀槽位
2. 搜索多个整体旋转 offset
3. 对追击者和槽位做一对一分配
4. 选择总代价最小的分配
5. 输出朝向对应槽位的高层动作，并加入速度阻尼和局部防聚集项

该策略不修改环境和动力学，只作为训练/评估中的专家策略。它更直接匹配成功判定，因此成功率明显高于 learned policy 和 APF guide。

代码位置：

- `multi_agent_pursuit/training/guide_policy.py`
- `multi_agent_pursuit/training/train_mappo.py`
- `evaluation/eval_marl_encirclement.py`

## 7. 训练方式

当前最佳 learned checkpoint：

```text
checkpoints/marl_n3_ring_bc_resume/best.pth
```

训练思路：

1. 从旧 APF BC 模型恢复 actor
2. 切换到 ring guide
3. 使用 guide BC-only 继续蒸馏
4. 保存 deterministic eval 中表现最好的模型

checkpoint 信息：

| 项 | 值 |
|---|---:|
| checkpoint steps | 378880 |
| logged best eval SR | 0.45 |
| guide policy | ring |
| guide BC coef | 20.0 |
| guide BC only | true |
| resume source | `checkpoints/marl_n3_apf_bc_only_best/best.pth` |

训练日志显示，在 ring guide BC 阶段，rollout buffer 中的成功率曾达到 `0.7+`，deterministic eval best 达到 `0.45`。

## 8. 评估结果

正式评估脚本：

```bash
python evaluation/eval_marl_encirclement.py \
  --episodes 20 \
  --policies learned apf ring \
  --out-dir evaluation/marl_encirclement_ring \
  --gif-max-frames 220 \
  --gif-fps 12 \
  --device cuda
```

评估使用 seeds `12000` 到 `12019`，每种策略 20 集。

| 策略 | 成功率 | 平均 high steps | 平均角度误差 | 平均 uniformity | 平均环内追击者数 |
|---|---:|---:|---:|---:|---:|
| Learned MAPPO actor | 0.25 | 272.85 | 2.758 | 0.440 | 2.10 |
| APF guide | 0.55 | 228.65 | 2.102 | 0.504 | 2.50 |
| Ring assignment guide | 0.75 | 203.00 | 0.949 | 0.805 | 2.55 |

主要结论：

1. learned actor 已经学会一部分“到环上”的行为，但角度均匀性不足，泛化成功率仍偏低。
2. APF guide 比 learned actor 稳定，说明规则教师本身有较强几何先验。
3. ring assignment guide 成功率最高，并显著降低平均角度误差，说明当前任务瓶颈主要在环上槽位分配，而不是底层 AUV 控制。

## 9. 可视化产物

输出目录：

```text
evaluation/marl_encirclement_ring/
```

文件：

- `summary.json`：完整评估指标
- `training_curve.png`：训练与 eval 成功率曲线
- `learned_trajectory.gif`：learned actor 代表轨迹
- `learned_trajectory_final.png`：learned actor 最终帧
- `apf_trajectory.gif`：APF guide 代表轨迹
- `apf_trajectory_final.png`：APF guide 最终帧
- `ring_trajectory.gif`：ring guide 代表轨迹
- `ring_trajectory_final.png`：ring guide 最终帧

可视化中：

- 黑色星形为逃逸者
- 彩色曲线为各追击者
- 虚线圆为当前逃逸者周围的期望围捕半径 `dc`

## 10. 分析与后续方向

### 10.1 当前 learned policy 的主要问题

从失败集看，learned actor 常见失败模式有两类：

1. 部分或全部追击者已接近 `dc` 环，但角度间距没有满足阈值
2. 个别追击者长期无法进入目标环，导致全局条件缺一不可

这说明仅用 BC 蒸馏 ring guide 还不够。Actor 能模仿局部动作，但在长期闭环误差累积后，容易丢失槽位分配。

### 10.2 推荐的继续改进路线

优先级从高到低：

1. **Ring guide + DAgger**
   在 learned actor 闭环 rollout 中采样状态，再查询 ring guide 作为标签，减少分布偏移。

2. **BC 后接短程 MAPPO fine-tune**
   从 `marl_n3_ring_bc_resume/best.pth` 出发，关闭 `guide_bc_only`，保留小权重 `guide_bc_coef`，让策略在真实奖励下修正长期误差。

3. **改进 critic credit assignment**
   当前 centralized critic 是团队价值 baseline，而 per-agent reward 已经带个体项。可以尝试 value decomposition 或 per-agent critic 辅助头。

4. **显式槽位观测**
   目前 actor 通过局部观测间接推断应该站哪个槽位。可加入相对理想槽位误差，或者使用可置换等变的 assignment feature。

5. **更严格课程推进**
   先在较宽 `delta_alpha/delta_d` 下稳定学会合围，再逐步收紧到最终 Definition-2 条件。

## 11. 小结

本轮最重要的发现是：多追一围捕的核心不是简单追近逃逸者，而是“多人同时到达移动圆环上的均匀槽位”。原 APF guide 提供了接近与排斥，但没有显式槽位分配；新增 ring assignment guide 后，20 集评估成功率达到 `0.75`，平均角度误差从 APF 的 `2.102` 降到 `0.949`。

learned MAPPO actor 当前还没有完全吸收 ring guide 的闭环能力，20 集成功率为 `0.25`，但训练日志中的 deterministic eval best 曾达到 `0.45`。下一步最值得做的是 DAgger 或 BC 后 MAPPO fine-tune，让神经策略在自己产生的状态分布上学习 ring assignment 的长期纠偏能力。
