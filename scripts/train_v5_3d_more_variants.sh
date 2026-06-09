#!/bin/bash
# Launch 4 additional 3D direct-thrust variants in parallel.
#   v5_3d_long_dist     : 远距离 (1.0-3.0 m)，验证外推
#   v5_3d_thrust_high   : 推力上限提升到 60 N
#   v5_3d_tight_reach   : 收紧到达阈值到 0.05 m
#   v5_3d_strong_init   : 初始速度扰动 1.0 m/s

cd "$(dirname "$0")/.." || exit 1
mkdir -p low_near_3d

STEPS=${STEPS:-1500000}

launch() {
    local name=$1
    shift
    nohup python training/train_3d_v3_direct_thrust.py \
        --experiment-name "$name" \
        --config configs/low_level_config_2d.yaml \
        --total-timesteps "$STEPS" \
        "$@" \
        > "low_near_3d/${name}_train.log" 2>&1 &
    echo "  $name PID=$!"
}

echo "Launching 4 new 3D variants ($STEPS steps each)..."

launch v5_3d_long_dist \
    --target-distance-min 1.0 --target-distance-max 3.0 \
    --reach-threshold 0.10 --max-episode-seconds 60.0 \
    --reward-heading-terminal 0.5 --reward-time-penalty -0.2 \
    --init-velocity-range 0.5 --thrust-scale 40.0 --seed 142

launch v5_3d_thrust_high \
    --target-distance-min 0.3 --target-distance-max 1.0 \
    --reach-threshold 0.10 \
    --reward-heading-terminal 0.5 --reward-time-penalty -0.2 \
    --init-velocity-range 0.5 --thrust-scale 60.0 --seed 242

launch v5_3d_tight_reach \
    --target-distance-min 0.3 --target-distance-max 1.0 \
    --reach-threshold 0.05 \
    --reward-heading-terminal 0.5 --reward-time-penalty -0.2 \
    --init-velocity-range 0.5 --thrust-scale 40.0 --seed 342

launch v5_3d_strong_init \
    --target-distance-min 0.3 --target-distance-max 1.0 \
    --reach-threshold 0.10 \
    --reward-heading-terminal 0.5 --reward-time-penalty -0.2 \
    --init-velocity-range 1.0 --init-yaw-rate-range 0.6 \
    --thrust-scale 40.0 --seed 442

echo "Done. Monitor: tail -f low_near_3d/v5_3d_*_train.log"
