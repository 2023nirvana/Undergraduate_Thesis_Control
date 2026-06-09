#!/usr/bin/env bash
# Drive source-decomposition evaluation at w=1 and w=3 across the 7 main rows
# (SAC, CMDP-Lagrangian, LAC-Robust[base/E/P/B/EPB]).  Run 3 seeds × {w=1, w=3}
# in parallel (8 workers).  Each invocation uses 2 eval_seeds × 1 episode to
# keep wall-clock manageable.
set -u
cd /root/autodl-tmp/USV-AUV-colab-main

ALGOS=(
  "SAC-baseline"
  "CMDP-Lagrangian"
  "LAC-Robust[base]"
  "LAC-Robust[E]"
  "LAC-Robust[P]"
  "LAC-Robust[B]"
  "LAC-Robust[EPB]"
)
WS=(1.0 3.0)
SEEDS=(0 1 2)
LOGDIR=phase2_robust/results/_decomp_logs_w13
mkdir -p "$LOGDIR"

run_one() {
  local algo="$1" seed="$2" w="$3"
  # find run_dir for this (algo, seed) at training w=1.0
  local rd
  rd=$(ls -d phase2_robust/results/"${algo}_s${seed}_w1.0_"* 2>/dev/null | head -1)
  if [[ -z "$rd" ]]; then
    echo "[skip] no checkpoint: $algo s$seed"
    return 0
  fi
  local out="$rd/source_decomp_w${w}.json"
  if [[ -f "$out" ]]; then
    echo "[have] $out"
    return 0
  fi
  local log="$LOGDIR/$(basename "$rd")_w${w}.log"
  echo "[run ] $rd  w=$w"
  python -m phase2_robust.scripts.eval_source_decomp \
      --run_dir "$rd" --w "$w" \
      --eval_seeds 0 1 --episodes_per_seed 1 \
      > "$log" 2>&1
  if [[ $? -ne 0 ]]; then
    echo "[FAIL] $rd  w=$w  see $log"
  else
    echo "[done] $out"
  fi
}
export -f run_one

JOBS=()
for w in "${WS[@]}"; do
  for algo in "${ALGOS[@]}"; do
    for s in "${SEEDS[@]}"; do
      JOBS+=("$algo|$s|$w")
    done
  done
done

printf '%s\n' "${JOBS[@]}" | xargs -P 6 -I{} bash -c '
  IFS="|" read -r a s w <<< "{}"
  run_one "$a" "$s" "$w"
'
echo "ALL DONE."
