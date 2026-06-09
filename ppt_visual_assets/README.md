# PPT 可视化素材说明

本文件夹汇总论文答辩/PPT 可用的轨迹图、细节面板和 GIF 动画。素材按论文算法部分整理，均为从现有实验输出复制而来，未改变原始图像内容。

## 01_ch3_low_level_v5_direct_thrust

对应论文第三章：低层二维直接推力控制器（2D-DTC / v5 direct thrust）。

内容：
- `best_1_detail.png`、`best_2_detail.png`、`best_3_detail.png`：成功到达目标点的细节面板，包含速度着色轨迹、位置误差、体坐标速度、动作、艏向误差、偏航角速度。
- `worst_1_detail.png`、`worst_2_detail.png`、`worst_3_detail.png`：相对较差回合的同类细节面板，可用于展示边界样本。
- `best_*.gif`、`worst_*.gif`：对应回合动画。

PPT 建议：优先用 `best_2_detail.png` 或 `best_3_detail.png` 展示低层控制器“轨迹 + 误差/速度/动作曲线”的闭环行为；用 `best_*.gif` 做动态演示。

## 02_ch4_offline_pretrain

对应论文第四章：专家数据、行为克隆、离线预训练阶段，以及 TD3+BC / IQL / BPPO 等高层策略对比。

子目录：
- `offline_phase1_eval/`：离线阶段整体评估的 best/worst 轨迹细节面板和 summary。
- `td3bc_phase1_eval/`：TD3+BC 阶段评估面板。
- `td3bc_vis/`：TD3+BC 可视化评估结果。
- `iql_vis/`：IQL 可视化评估结果。
- `offline_gifs/`：TD3+BC、IQL、BPPO 等策略的 GIF 与 final PNG。

PPT 建议：
- 展示离线预训练效果：`offline_phase1_eval/best_1.png`。
- 对比离线算法：`offline_gifs/td3bc_B_final.png`、`offline_gifs/iql_B_final.png`、`offline_gifs/bppo_B_final.png`，以及对应 GIF。

## 03_ch4_online_and_ablation

对应论文第四章：在线 PPO/BPPO 微调、KL 约束消融、去预训练消融、困难逃避者和低层步数消融。

子目录：
- `online_ppo_v2/`：在线微调后的 best/worst 轨迹面板和算法对比图。
- `online_bppo_v1_gifs/`：在线微调阶段代表性成功/失败 GIF 和 PNG。
- `ablation_kl01/`：最佳 KL 配置（beta_KL=0.1）的代表性回合。
- `ablation_no_pretrain/`：无离线预训练消融。
- `ablation_hard_evader/`：困难逃避者消融。
- `ablation_low_level_ls25/`：低层步数 L_s=25 消融。

PPT 建议：
- 展示在线微调成功样本：`online_bppo_v1_gifs/traj_best_success_1.gif` 或 `online_ppo_v2/best_1.png`。
- 展示第四章图 4.12 的消融解释：分别从 `ablation_kl01/`、`ablation_no_pretrain/`、`ablation_hard_evader/`、`ablation_low_level_ls25/` 中选 `best_fastest_success`、`best_best_failure`、`best_close_call` 等。

## 04_ch4_terrain_generalization

对应论文第四章：一追一高层策略在 default、open、corridor、random、maze 等不同地形下的泛化表现。

子目录：
- `terrain_panels/`：论文中使用的多地图静态面板。
- `terrain_gifs_td3bcB/`：TD3+BC-B 在不同地形下的 GIF 和 final PNG。
- `terrain_gifs_td3bcB_all/`：更多 episode 级别的 TD3+BC-B 地形 GIF 和 final PNG，文件名中带有地形、episode、状态和步数。

PPT 建议：
- 总览多地图：使用 `terrain_panels/ch4_terrain_default.png`、`ch4_terrain_corridor.png`、`ch4_terrain_maze.png` 等。
- 动态展示泛化：使用 `terrain_gifs_td3bcB/v5_td3bc_B_default.gif`、`v5_td3bc_B_corridor.gif`、`v5_td3bc_B_maze.gif`。

## 05_ch5_multi_agent_encirclement

对应论文第五章：多追一协同围捕、APF/环形槽位/引导残差策略、地形预测引导。

子目录：
- `final_guided_residual/`：最终引导残差策略轨迹、训练曲线、策略对比图和 GIF。
- `policy_compare/`：学习 Actor、APF、环形槽位等策略对比轨迹和 GIF。
- `predictive_storyboards/`：地形感知与目标预测引导的 storyboard 和 GIF，含 conservative/default/aggressive 配置。
- `guided_alpha02/`：残差权重 alpha=0.2 的引导残差轨迹、训练曲线和 GIF。
- `thesis_figures/`：第五章论文正文中使用过的图，包括奖励示意、槽位示意、训练曲线、扩展评估等。

PPT 建议：
- 展示最终多追一围捕：`final_guided_residual/guided_trajectory_final.png` 和 `final_guided_residual/guided_trajectory.gif`。
- 展示地形预测机制：`predictive_storyboards/opening_storyboard.png` 或对应 `opening_story.gif`。
- 展示策略对比：`policy_compare/apf_trajectory_final.png`、`ring_trajectory_final.png`、`learned_trajectory_final.png`，以及对应 GIF。

## 使用建议

1. PPT 中静态解释优先用 PNG，动态过程演示优先用 GIF。
2. 若需要“轨迹 + 速度/加速度/距离曲线”的综合面板，优先看：
   - 第三章：`01_ch3_low_level_v5_direct_thrust/*_detail.png`
   - 第四章：`02_ch4_offline_pretrain/offline_phase1_eval/*.png`、`03_ch4_online_and_ablation/online_ppo_v2/*.png`
   - 第五章：`05_ch5_multi_agent_encirclement/predictive_storyboards/*.png`
3. 若需要和论文图号对应：
   - 第三章低层控制器细节：对应图 3.2 附近。
   - 第四章一追一在线/消融可视化：对应图 4.12 及相关实验分析。
   - 第五章多追一围捕：对应图 5.4、图 5.5、图 5.6 及相关消融。

