#!/bin/bash
# v5_3d_direct_thrust 多随机种子训练
# ---------------------------------------------------------------
# 针对论文中 "3D-DTC 只用了 1 个训练种子" 的不足，本脚本以与
# scripts/train_v5_3d_direct_thrust.sh 完全一致的超参数，仅改变
# --seed，依次启动多个独立训练实例，便于后续做多种子均值/标准差统计。
#
# 用法:
#   bash scripts/train_v5_3d_direct_thrust_multiseed.sh            # 默认 5 个种子
#   SEEDS="42 142 242 342 442" bash scripts/train_v5_3d_direct_thrust_multiseed.sh
#   STEPS=1500000 SEEDS="11 22 33" bash scripts/train_v5_3d_direct_thrust_multiseed.sh
#
# 输出:
#   checkpoints/v5_3d_direct_thrust_seed<SEED>/
#   low_near_3d/v5_3d_direct_thrust_seed<SEED>_train.log

cd "$(dirname "$0")/.." || exit 1
mkdir -p low_near_3d

SEEDS=${SEEDS:-"42 142 242 342 442"}
STEPS=${STEPS:-2000000}

echo "Launching 3D-DTC training over seeds: ${SEEDS}"
echo "Total steps per seed: ${STEPS}"

for seed in ${SEEDS}; do
    name="v5_3d_direct_thrust_seed${seed}"
    nohup python training/train_3d_v3_direct_thrust.py \
        --experiment-name "${name}" \
        --config configs/low_level_config_2d.yaml \
        --target-distance-min 0.3 \
        --target-distance-max 1.0 \
        --reach-threshold 0.10 \
        --reward-heading-terminal 0.5 \
        --reward-time-penalty -0.2 \
        --reward-z-align-scale 0.0 \
        --init-velocity-range 0.5 \
        --thrust-scale 40.0 \
        --total-timesteps "${STEPS}" \
        --seed "${seed}" \
        > "low_near_3d/${name}_train.log" 2>&1 &
    echo "  ${name} PID=$!  log=low_near_3d/${name}_train.log"
done

echo
echo "All seeds launched. Monitor with:"
echo "  tail -f low_near_3d/v5_3d_direct_thrust_seed*_train.log"
