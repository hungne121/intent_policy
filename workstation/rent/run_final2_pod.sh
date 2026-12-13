#!/usr/bin/env bash
# 05/12/2026 (22-25/QĐ-KT): re-evaluation with the corrected metrics. One pod:
#   A) R3A true / masked and R-ACT-FT: N1 (9 tasks + W1 linger), N6 I3, N7 displace (I1 I2 I3 C1 W2 W3), W3 contest_middle;
#      R3A also N5 spatial (I1 I3 C1 C3 W1 W2). 20 val seeds, n_action_steps 10.
#   B) A-ACT-FT retrained (checkpoint lost 05/12): A-ACT 60k fine-tuned on the R3A train set, 20k steps, same recipe; same cells.
# Needs /workspace/r3a_ckpt, /workspace/ractft_ckpt, /workspace/r3a_keep.json. Log /workspace/f2.log, flag /workspace/F2_DONE.
set -uo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/f2.log 2>&1
export INTENT_PYTHON=/workspace/venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
K=kaggle
log() { echo "[$(date '+%F %T')] $*"; }
python3 -m pip install -q --break-system-packages kaggle
bash workstation/rent/setup_train_env.sh &
E=$!
dl() { mkdir -p "$2"; $K datasets download -d "ddhung884/$1" -p "$2" --unzip -q && log "downloaded $1"; }
dl hrc-ds10-train-set-full /workspace/dl_tsf & D1=$!
dl hrc-ds10-dagger-r1-data /workspace/dagger_r1_data & D2=$!
dl hrc-ds10-dagger-r2-data /workspace/dagger_r2_data & D3=$!
dl hrc-ds10-dagger-r3-data /workspace/dagger_r3_data & D4=$!
dl hrc-ds10-main-ckpts /workspace/main_ckpts & D5=$!
wait $E; tail -n 1 /workspace/env.log | grep -q ENV_OK || { log "ENV_FAILED"; touch /workspace/F2_DONE; exit 1; }
log "env ready"
SEEDS=$(seq -s ' ' 300800 300819)
cells() {   # $1 model, $2 ckpt, $3 condition, $4 with_n5 (1/0)
  for t in I1 I2 I3 C1 C2 C3 W1 W2 W3; do echo "$1|$2|n1_${t}_$3|--tasks $t --forecast-condition $3"; done
  echo "$1|$2|n1_W1linger_$3|--tasks W1 --variants linger_in_tray --forecast-condition $3"
  echo "$1|$2|n1_W3contest_$3|--tasks W3 --variants contest_middle --forecast-condition $3"
  echo "$1|$2|n6_I3_$3|--group N6 --tasks I3 --variants switch_before_commit switch_after_commit --forecast-condition $3"
  for t in I1 I2 I3 C1 W2 W3; do echo "$1|$2|n7_${t}_$3|--group N7 --tasks $t --forecast-condition $3"; done
  if [ "$4" = 1 ]; then for t in I1 I3 C1 C3 W1 W2; do echo "$1|$2|n5_spatial_${t}_$3|--group N5 --fault-type spatial_fault --tasks $t --forecast-condition $3"; done; fi
}
ev() {
  IFS='|' read -r m ck cell args <<< "$1"
  local o=/workspace/f2/$m/$cell; mkdir -p /workspace/f2/$m
  [ -f "$o/summary.json" ] && return 0
  ./run.sh -m tools.eval_policy --checkpoint "$ck" --n-action-steps 10 --seeds $SEEDS $args --device cuda --out "$o" > "$o.log" 2>&1 \
    && echo "[$(date '+%F %T')] done $m/$cell" || echo "EVAL_FAILED $m/$cell"
}
export -f ev; export SEEDS INTENT_PYTHON MUJOCO_GL PYOPENGL_PLATFORM OMP_NUM_THREADS MKL_NUM_THREADS
( { cells IA-ACT_R3A /workspace/r3a_ckpt true 1; cells IA-ACT_R3A /workspace/r3a_ckpt masked 1; cells R-ACT-FT /workspace/ractft_ckpt true 0; } \
   | tr '\n' '\0' | xargs -0 -P 9 -I{} bash -c 'ev "$@"' _ {}; touch /workspace/STAGE_evalA; log "eval A done" ) &
EA=$!
wait $D1 $D2 $D3 $D4 $D5
mv /workspace/dl_tsf/train_set_full /workspace/train_set_full
"$INTENT_PYTHON" - <<'PY'
import pyarrow as pa, pyarrow.parquet as pq
p = '/workspace/train_set_full/D_forecast/train/meta/episodes/chunk-000/file-000.parquet'
t = pq.read_table(p); i = t.column_names.index('meta/episodes/file_index')
t = t.set_column(i, 'meta/episodes/file_index', pa.array([0] * len(t), type=t.schema.field(i).type)); pq.write_table(t, p)
print('FIXED_FILE_INDEX', len(t))
PY
SHARDS=(/workspace/dagger_r1_data/dagger_r1_shards_163eps/shards/*/hrc_forecast)
for d in /workspace/dagger_r2_data/dagger_r2/shards/*/hrc_forecast /workspace/dagger_r3_data/dagger_r3/shards/*/hrc_forecast; do
  [ -s "$d/meta/hrc_episodes.jsonl" ] && SHARDS+=("$d")
done
log "merging ${#SHARDS[@]} shards"
./run.sh -m tools.merge_dagger_ds10 --orig /workspace/train_set_full --dagger "${SHARDS[@]}" --out /workspace/train_set_r3a --keep /workspace/r3a_keep.json
grep -o '"added_episodes": [0-9]*' /workspace/train_set_r3a/MERGE_REPORT.json
OUT=/workspace/main/A-ACT-FT; mkdir -p /workspace/main
log "train A-ACT-FT -> 20000"
./run.sh -m tools.train_policy --policy-config configs/policy/m1_noh.yaml --train-config configs/policy/train_finetune_dg_r1.yaml \
  --train-set /workspace/train_set_r3a --output-dir "$OUT" --init-from /workspace/main_ckpts/A-ACT/checkpoints/060000/pretrained_model \
  --steps 20000 --lr 3e-5 --lr-backbone 1e-5 --lr-schedule cosine --val-every 5000 --val-max-batches 250 --num-workers 10 \
  --device cuda > "$OUT.train.log" 2>&1 && log "train done" || log "TRAIN_FAILED"
cd /workspace && tar czf aactft_ckpt.tgz main/A-ACT-FT/checkpoints/020000/pretrained_model main/A-ACT-FT/val_log.jsonl main/A-ACT-FT.train.log && touch /workspace/AACT_CKPT_READY
cd /workspace/hrc
wait $EA
cells A-ACT-FT "$OUT/checkpoints/020000/pretrained_model" true 0 | tr '\n' '\0' | xargs -0 -P 10 -I{} bash -c 'ev "$@"' _ {}
log "eval B done"
cd /workspace && tar czf f2_results.tgz f2 f2.log && touch /workspace/F2_DONE
log "F2_DONE"
