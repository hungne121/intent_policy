#!/usr/bin/env bash
# 01/12/2026 main table (QD-HL-48): ONE model per pod, 60k steps, batch 32, configs/policy/train_m0m1.yaml (same budget for
# R-ACT / A-ACT / IA-ACT), train set /workspace/data/train_set_full (hrc-ds-1.0 incl. Kaggle top-ups and W2 val).
#   bash workstation/rent/run_main_train.sh R-ACT configs/policy/m0.yaml      (NAME CFG; STEPS env overrides 60000)
# Resumable (--resume when checkpoints exist). Log /workspace/main_<NAME>.log; marker /workspace/main/<NAME>/TRAIN_DONE.
set -uo pipefail
cd "$(dirname "$0")/../.."
export INTENT_PYTHON=/workspace/venv/bin/python
NAME="$1"; CFG="$2"; STEPS="${STEPS:-60000}"; OUT=/workspace/main/$NAME; TS=/workspace/data/train_set_full
CPUS=$(python3 -c "import os;q,p=open('/sys/fs/cgroup/cpu.max').read().split();print(int(q)//int(p) if q!='max' else os.cpu_count())" 2>/dev/null || nproc)
NW=$(( CPUS - 2 )); [ "$NW" -gt 12 ] && NW=12
mkdir -p "$OUT"
echo "[$(date '+%F %T')] start $NAME $CFG steps $STEPS workers $NW" >> /workspace/main.log
./run.sh -m tools.train_policy --policy-config "$CFG" --train-config configs/policy/train_m0m1.yaml --train-set "$TS" \
    --output-dir "$OUT" --steps "$STEPS" --batch-size 32 --num-workers "$NW" --device cuda --video-backend torchcodec \
    $( [ -d "$OUT/checkpoints" ] && echo --resume ) > /workspace/main_$NAME.log 2>&1 \
    && touch "$OUT/TRAIN_DONE" && echo "[$(date '+%F %T')] MAIN_DONE $NAME" >> /workspace/main.log \
    || echo "[$(date '+%F %T')] MAIN_FAILED $NAME" >> /workspace/main.log
