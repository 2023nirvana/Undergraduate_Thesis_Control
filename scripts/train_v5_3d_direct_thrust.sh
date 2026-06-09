#!/bin/bash
# v5_3d_direct_thrust
# 3D 近距离 (0.3-1.0m) 直接推力训练（8 推进器）
# 与 2D v5_direct_thrust 设置保持一致

cd "$(dirname "$0")/.." || exit 1

mkdir -p low_near_3d

nohup python training/train_3d_v3_direct_thrust.py \
    --experiment-name v5_3d_direct_thrust \
    --config configs/low_level_config_2d.yaml \
    --target-distance-min 0.3 \
    --target-distance-max 1.0 \
    --reach-threshold 0.10 \
    --reward-heading-terminal 0.5 \
    --reward-time-penalty -0.2 \
    --reward-z-align-scale 0.0 \
    --init-velocity-range 0.5 \
    --thrust-scale 40.0 \
    --total-timesteps 2000000 \
    --seed 42 \
    > low_near_3d/v5_3d_direct_thrust_train.log 2>&1 &

echo "PID: $!"
echo "日志: low_near_3d/v5_3d_direct_thrust_train.log"
echo "监控: tail -f low_near_3d/v5_3d_direct_thrust_train.log"
