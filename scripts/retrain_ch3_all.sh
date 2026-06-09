#!/bin/bash
# retrain_ch3_all.sh
# ---------------------------------------------------------------
# 用更新后的训练脚本（已记录分项奖励 reward_reach / improve / heading /
# z_align(3D) 或 vel_align(2D) / time）重训第三章的三类直接推力控制器：
#   1) 3D-DTC 多种子 (5 seeds × 2M steps)
#   2) 2D-DTC 基线 (seed=42, 2M steps)
#   3) 2D-DTC + 海流微调 (mild 0.0–0.3 m/s & mod 0.3–0.6 m/s, 300k steps each)
#
# 阶段 1 与阶段 2 并行启动；阶段 3 在阶段 2 (2D 基线) 完成后再启动，
# 因为 ft 需要新基线 checkpoint。
#
# 输出：
#   low_near_3d/v5_3d_direct_thrust_seed<S>/training_metrics.json
#   low_near/v5_direct_thrust/training_metrics.json
#   low_near/v5_direct_thrust_current_mild_ft/training_metrics.json
#   low_near/v5_direct_thrust_current_mod_ft/training_metrics.json
# ---------------------------------------------------------------

cd "$(dirname "$0")/.." || exit 1
mkdir -p low_near low_near_3d

SEEDS=${SEEDS:-"42 142 242 342 442"}
STEPS_3D=${STEPS_3D:-2000000}
STEPS_2D=${STEPS_2D:-2000000}
STEPS_FT=${STEPS_FT:-300000}
BASE_SEED=${BASE_SEED:-42}
FT_SEED=${FT_SEED:-42}

echo "=============================================================="
echo "ch3 retrain (with per-term reward logging)"
echo "  3D seeds : ${SEEDS}     steps=${STEPS_3D}"
echo "  2D base  : seed=${BASE_SEED}  steps=${STEPS_2D}"
echo "  2D ft    : seed=${FT_SEED}  steps=${STEPS_FT}"
echo "=============================================================="

PIDS_3D=()
PIDS_2D=()

# ---------------- Phase 1: 3D 5-seed (parallel) ----------------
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
        --total-timesteps "${STEPS_3D}" \
        --seed "${seed}" \
        > "low_near_3d/${name}_train.log" 2>&1 &
    PIDS_3D+=($!)
    echo "[3D] ${name}  PID=$!  log=low_near_3d/${name}_train.log"
done

# ---------------- Phase 2: 2D base (parallel with 3D) ----------------
nohup python training/train_2d_v3_direct_thrust.py \
    --experiment-name v5_direct_thrust \
    --config configs/low_level_config_2d.yaml \
    --reach-threshold 0.10 \
    --reward-heading-terminal 0.5 \
    --reward-time-penalty -0.2 \
    --init-velocity-range 1.0 \
    --thrust-scale 40.0 \
    --total-timesteps "${STEPS_2D}" \
    --seed "${BASE_SEED}" \
    > low_near/v5_direct_thrust_train.log 2>&1 &
PID_2D_BASE=$!
PIDS_2D+=(${PID_2D_BASE})
echo "[2D base] v5_direct_thrust  PID=${PID_2D_BASE}  log=low_near/v5_direct_thrust_train.log"

echo
echo "All Phase-1/2 jobs launched. Waiting for 2D base (PID=${PID_2D_BASE}) to finish..."
wait ${PID_2D_BASE}
echo "[2D base] finished."

BASE_CKPT="low_near/v5_direct_thrust/checkpoints/best.pth"
if [ ! -f "${BASE_CKPT}" ]; then
    echo "ERROR: 2D base checkpoint not found at ${BASE_CKPT}; skipping ft."
else
    # ---------------- Phase 3: 2D + current ft (parallel) ----------------
    PIDS_FT=()
    for spec in "mild:0.0:0.3" "mod:0.3:0.6"; do
        IFS=":" read -r tag lo hi <<< "${spec}"
        name="v5_direct_thrust_current_${tag}_ft"
        nohup python training/train_2d_v3_direct_thrust.py \
            --experiment-name "${name}" \
            --config configs/low_level_config_2d.yaml \
            --reach-threshold 0.10 \
            --reward-heading-terminal 0.5 \
            --reward-time-penalty -0.2 \
            --init-velocity-range 1.0 \
            --thrust-scale 40.0 \
            --total-timesteps "${STEPS_FT}" \
            --seed "${FT_SEED}" \
            --init-checkpoint "${BASE_CKPT}" \
            --current-enabled 1 \
            --current-speed-min "${lo}" \
            --current-speed-max "${hi}" \
            > "low_near/${name}_train.log" 2>&1 &
        PIDS_FT+=($!)
        echo "[2D ft] ${name}  PID=$!  log=low_near/${name}_train.log"
    done

    echo "Waiting for ft jobs (${PIDS_FT[@]})..."
    wait "${PIDS_FT[@]}"
    echo "[2D ft] finished."
fi

echo
echo "Waiting for 3D multiseed jobs (${PIDS_3D[@]})..."
wait "${PIDS_3D[@]}"
echo "[3D multiseed] finished."

echo
echo "=============================================================="
echo "All ch3 retrain jobs finished."
echo "=============================================================="
