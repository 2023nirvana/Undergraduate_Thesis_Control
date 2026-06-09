# 3D 直接推力近距离到达：MDP 与奖励对比说明

本文档说明 `core/environment/low_level_env_3d_v3_direct_thrust.py` 与现有 2D
直接推力环境（`low_level_env_2d_v3_direct_thrust.py`）以及旧 3D 连续动作环境
（`low_level_env_3d_v2_continuous.py`）在 MDP 与奖励上的异同，便于在论文第
三章中作为统一对照说明。

## 1. 任务定位

| 环境 | 接口 | 任务距离 | 主要用途 |
|------|------|---------|----------|
| `2d_v2_continuous` | 3 维速度指令 | 0.3 – 15 m | 远/近距离对比、奖励对比、初始状态对比 |
| `2d_v3_direct_thrust`（V5） | 8 维推进器直接推力 | 0.3 – 1.0 m | 最终采用的二维近距离低层 |
| `3d_v2_continuous` | 4–5 维速度指令 (含 yaw, 可选 pitch) | 8 – 12 m | 三维远距离速度接口对比 |
| `3d_v3_direct_thrust`（本工作） | 8 维推进器直接推力 | 0.3 – 1.0 m | 三维近距离直接推力到达 |

## 2. 状态空间差异

- 2D V3：观测维度 8。三维位置误差仅保留 (x, y)，深度被锁定到 `fixed_z`，pitch / roll
  在每步被强制清零。状态空间 $\mathcal{S}_{low}$ 的有效自由度为 $(x, y, \psi, u, v, r)$。
- 3D V3：观测维度 10，新增体坐标系 z 方向位置误差 $e_z^b$ 与 pitch 角 $\theta$、
  heave 速度 $w$。状态空间扩充为 $(x, y, z, \theta, \psi, u, v, w, q, r)$；roll 仍
  被钳制为 0。pitch 在 $\pm 25^\circ$ 内裁剪以避免极端姿态（与 3D V2 保持一致）。

观测向量定义（3D V3）：

```
o = [ e_x^b/5, e_y^b/5, e_z^b/5, δψ/π, θ/θ_lim,
      u/2, v/2, w/2, r/2, d/5 ]
```

## 3. 动作空间差异

- 2D V3 与 3D V3 都是 8 维归一化推进器力 $a \in [-1,1]^8$，每步缩放 `thrust_scale`
  得到 N 单位推力，再交给 8 推进器配置矩阵和 6-DOF 动力学。
- 3D V2 等老版本走 4–5 维速度/航向指令 → 内层速度 PID + 姿态 PID → 推进器分配。
  虽然 RL 端动作维度更低、训练更容易收敛，但执行链路被简化，与真实 AUV 推进
  特性差距更大。

## 4. 奖励设计差异

3D V3 仍保持与 2D V3 一致的总体结构：

$$ r = r_\text{reach} + r_\text{progress} + r_\text{heading} + r_\text{z\_align} + r_\text{time} $$

主要差异：

1. **进度项使用三维距离**：$r_\text{progress} = w_\Delta (d_{k-1} - d_k)$，其中
   $d_k = \|p_g - p_k\|$ 直接取三维欧氏距离，而 2D 版本只取 $(x,y)$ 欧氏距离。
2. **航向项基于水平投影**：仍沿用偏航误差 $\delta\psi = \mathrm{atan2}(\Delta y, \Delta x) - \psi$
   并用水平体速门控（$\sqrt{u^2+v^2} \ge 0.1$ 才生效），不直接惩罚 pitch；
   pitch 由动力学自然演化，过大姿态由 `pitch_limit` 钳制保护。
3. **新增可选 $r_\text{z\_align}$**：当 $|e_z| > 0.05$ m 时，给出
   $w_z \cdot \mathrm{sign}(e_z) \cdot \tanh(w)$ 的奖励，鼓励垂直方向上 heave 速度
   方向与 z 误差一致；默认 0，仅在对比实验中开启。
4. **终端航向缩放**：保留 `reward_heading_terminal`。3D 中由于动作直接控推进器，
   策略可能为了"凑距离"以横滚或大 pitch 进入到达圈；缩放后只有航向对齐良好的
   到达才能拿到完整 $R_\text{reach} + R_\text{fast}$。
5. **时间惩罚**：保持 `reward_time_penalty=-0.2`，与 2D V3 一致；max_episode_seconds
   也保持 30 s。

## 5. 初始状态分布

- 2D V3：起点在 $(0,0,\text{fixed\_z})$，yaw 随机；可选给 surge/sway/yaw\_rate 一个
  小幅初速。
- 3D V3：
  - 起点 $z$ 在 $[z_{\min}+0.2, z_{\max}-0.2]$ 区间随机采样（默认 $z\in[1.5, 4.5]$）；
  - yaw 随机；
  - 可选 surge/sway/heave 初速以及 yaw 角速度初值；
  - 目标在以起点为中心、距离 $[0.3, 1.0]$ m、方位角 $[0, 2\pi)$、仰角 $[-45^\circ, 45^\circ]$
    的球壳内随机采样，并裁剪到合法 z 区间。

## 6. 终止条件

- success：三维距离 $< d_\text{reach}=0.10$ m；
- out\_of\_bounds：$|x|>20$ 或 $|y|>20$ 或 $z$ 超出 z\_range $\pm 1$；
- timeout：超过 `max_episode_seconds`。

## 7. 与旧 3D 连续接口（3D V2）的对照

旧 3D V2 的奖励包括 heading\_coef、direction\_coef、z\_coef、improvement\_coef、
spiral\_penalty\_coef 等多项手工调参，目的是在远距离（$\ge 8$ m）和不同 z 跨度下
保证收敛；对应动作是 4–5 维速度/姿态指令。在远距离任务上这些项是必要的，但当
任务变成近距离精细到达，多项启发式权重反而容易彼此冲突。3D V3 沿用了 2D V3 的
极简奖励组合（仅四项），在 0.3–1.0 m 的近距离任务上更易稳定收敛，并保留了直接
推力接口与高层任务对齐的优势。

## 8. 与论文第三章的对应关系

第三章中：

- "速度指令接口（远距离）" 对应 `2d_v2_continuous` + `target_distance ∈ {5, 10, 15}` m 三组实验；
- "速度指令接口（近距离）+ 不同奖励" 对应 `low_near/v4_*` 系列；
- "速度指令接口（近距离）+ 不同初始速度" 对应 `low_near/v4_tight_vel*` 系列；
- "直接推力接口（近距离 V5）" 对应 `low_near/v5_direct_thrust`；
- "直接推力接口（近距离 V5）+ 海流域随机化" 对应 `low_near/v5_direct_thrust_current_*_ft`；
- "直接推力接口（三维近距离）" 对应 `low_near_3d/v5_3d_direct_thrust` 及其变体。

