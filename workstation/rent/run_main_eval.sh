#!/usr/bin/env bash
# 01/12/2026: Main-table 20-seed paired closed-loop evaluation (10 tasks N1 + W1_linger, N6 I3/C4, N5 spatial I3/C4/W3).
# For forecast-using models (IA-*): evaluates N1 under BOTH true and masked forecast (counterfactual check), plus N5 & N6.
# For non-forecast baselines (R-ACT, A-ACT, A-DP): evaluates N1 (true only) + N6 (cuts 2/3 redundant eval).
#
# Usage on pod inside /workspace/hrc:
#   MODELS="IA-ACT_a0 IA-ACT_combined" P=6 bash workstation/rent/run_main_eval.sh
# Env overrides: MAIN_DIR=/workspace/main, STEP=060000, EVAL_OUT=/workspace/main_eval, P=6, SEED_START=300800, SEED_END=300819
set -uo pipefail
cd "$(dirname "$0")/../.."
export INTENT_PYTHON="${INTENT_PYTHON:-/workspace/venv/bin/python}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

MAIN_DIR="${MAIN_DIR:-/workspace/main}"
STEP="${STEP:-060000}"
EVAL_OUT="${EVAL_OUT:-/workspace/main_eval}"
P="${P:-6}"
SEED_START="${SEED_START:-300800}"
SEED_END="${SEED_END:-300819}"
MODELS="${MODELS:-IA-ACT_a0 IA-ACT_combined}"
SEEDS=$(seq -s ' ' "$SEED_START" "$SEED_END")

mkdir -p "$EVAL_OUT"
exec >>"$EVAL_OUT/run_main_eval.log" 2>&1
JOBS="$EVAL_OUT/jobs.txt"
: > "$JOBS"

N1_TASKS="I1 I2 I3 C1 C2 C3 C4 W1 W2 W3"

for m in $MODELS; do
  ck="$MAIN_DIR/$m/checkpoints/$STEP/pretrained_model"
  [ -d "$ck" ] || { echo "MISSING checkpoint $ck"; continue; }
  use_fc=$("$INTENT_PYTHON" -c "import json; d=json.load(open('$MAIN_DIR/$m/run_meta.json')); print(int(bool(d.get('policy_config', d.get('policy', {})).get('use_forecast', False))))" 2>/dev/null || echo 1)
  E="./run.sh -m tools.eval_policy --checkpoint $ck --n-action-steps 10 --seeds $SEEDS"

  if [ "$use_fc" = "1" ]; then
    for t in $N1_TASKS; do
      echo "$m|n1_${t}_true|$E --tasks $t --forecast-condition true" >> "$JOBS"
      echo "$m|n1_${t}_masked|$E --tasks $t --forecast-condition masked" >> "$JOBS"
    done
    echo "$m|n1_W1linger_true|$E --tasks W1 --variants linger_in_tray --forecast-condition true" >> "$JOBS"
    echo "$m|n1_W1linger_masked|$E --tasks W1 --variants linger_in_tray --forecast-condition masked" >> "$JOBS"
    echo "$m|n6_I3|$E --group N6 --tasks I3 --variants switch_before_commit switch_after_commit --forecast-condition true" >> "$JOBS"
    echo "$m|n6_C4|$E --group N6 --tasks C4 --variants switch_before_commit switch_after_commit --forecast-condition true" >> "$JOBS"
    for t in I3 C4 W3; do
      echo "$m|n5_spatial_${t}|$E --group N5 --fault-type spatial_fault --tasks $t --forecast-condition true" >> "$JOBS"
    done
  else
    for t in $N1_TASKS; do
      echo "$m|n1_${t}|$E --tasks $t --forecast-condition true" >> "$JOBS"
    done
    echo "$m|n1_W1linger|$E --tasks W1 --variants linger_in_tray --forecast-condition true" >> "$JOBS"
    echo "$m|n6_I3|$E --group N6 --tasks I3 --variants switch_before_commit switch_after_commit --forecast-condition true" >> "$JOBS"
    echo "$m|n6_C4|$E --group N6 --tasks C4 --variants switch_before_commit switch_after_commit --forecast-condition true" >> "$JOBS"
  fi
done

# 50/QĐ-HL (04/12/2026): N1_TRUE_ONLY=1 keeps only the N1 true-forecast cells (masked / N5 / N6 after N1 > 80%)
if [ "${N1_TRUE_ONLY:-0}" = "1" ]; then
  grep -E '^[^|]+\|n1_[A-Za-z0-9]+_true\|' "$JOBS" > "$JOBS.tmp"; mv "$JOBS.tmp" "$JOBS"
fi
echo "[$(date '+%F %T')] models=($MODELS) step=$STEP seeds=$SEED_START..$SEED_END jobs=$(wc -l < "$JOBS") P=$P"

run_job() {
  local line="$1"
  local m="${line%%|*}"
  local rest="${line#*|}"
  local cell="${rest%%|*}"
  local cmd="${rest#*|}"
  local o="$EVAL_OUT/$m/$cell"
  if [ -f "$o/summary.json" ]; then
    echo "[$(date '+%F %T')] skip $m/$cell (exists)"
    return 0
  fi
  mkdir -p "$EVAL_OUT/$m"
  $cmd --out "$o" > "$o.log" 2>&1 \
    && echo "[$(date '+%F %T')] done $m/$cell" \
    || echo "[$(date '+%F %T')] EVAL_FAILED $m/$cell"
}
export -f run_job
export EVAL_OUT

tr '\n' '\0' < "$JOBS" | xargs -0 -P "$P" -I{} bash -c 'run_job "$@"' _ {}
echo "[$(date '+%F %T')] MAIN_EVAL_DONE models=($MODELS)"
