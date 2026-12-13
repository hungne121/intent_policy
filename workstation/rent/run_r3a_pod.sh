#!/usr/bin/env bash
# 51/QĐ-HL (05/12/2026): R3A on ONE pod. orig + R1 + R2 + R3 (quota keep.json of 50/QĐ-HL) minus the R3 C4/I1 episodes whose
# takeover started with an empty gripper below 0.79 m (the resume expert lifted to TRAVEL_Z first: labels conflicting with the
# demos' close). Fine-tune 10k from R2 10k; N1 true eval (n10) + temporal-ensembling eval (secondary) of R3A and R2.
#   inside /workspace/hrc:  setsid -f bash workstation/rent/run_r3a_pod.sh ; log /workspace/r3a.log
#   needs /workspace/r3_keep.json and /workspace/r3_all_rows.jsonl (scp from the laptop)
set -euo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/r3a.log 2>&1
trap 'echo "[$(date "+%F %T")] FAILED line $LINENO"; touch /workspace/FAILED' ERR
STEPS="${STEPS:-10000}"; P="${P:-11}"; NW="${NW:-12}"
export INTENT_PYTHON=/workspace/venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
K=kaggle
log() { echo "[$(date '+%F %T')] $*"; }
STEP_PAD=$(printf "%06d" "$STEPS")
CKR2=/workspace/r2_10k/IA-ACT_dag_r2/checkpoints/010000/pretrained_model
OUT=/workspace/main/IA-ACT_dag_r3a
SEEDS=$(seq -s ' ' 300800 300819)
log "start STEPS=$STEPS P=$P NW=$NW"
python3 -m pip install -q --break-system-packages kaggle
bash workstation/rent/setup_train_env.sh &
ENV_PID=$!
dl() { mkdir -p "$2"; $K datasets download -d "ddhung884/$1" -p "$2" --unzip -q && log "downloaded $1"; }
dl hrc-ds10-train-set-full /workspace/dl_tsf & D1=$!
dl hrc-ds10-dagger-r1-data /workspace/dagger_r1_data & D2=$!
dl hrc-ds10-dagger-r2-data /workspace/dagger_r2_data & D3=$!
dl hrc-ds10-dagger-r3-data /workspace/dagger_r3_data & D4=$!
dl hrc-ds10-dagger-r2-10000 /workspace/r2_10k & D5=$!
wait $D5; wait $ENV_PID
tail -n 1 /workspace/env.log | grep -q ENV_OK
ls "$CKR2/model.safetensors"
touch /workspace/STAGE_download; log "env + R2 checkpoint ready"

# temporal-ensembling eval of R2 (secondary condition) while the data is prepared and the model trains
te_job() {
  IFS='|' read -r m ck cell args <<< "$1"
  local o="/workspace/eval_te/$m/$cell"; mkdir -p "/workspace/eval_te/$m"
  ./run.sh -m tools.eval_policy --checkpoint "$ck" --n-action-steps 1 --temporal-ensemble-coeff 0.01 --seeds $SEEDS $args \
    --forecast-condition true --device cuda --out "$o" > "$o.log" 2>&1 && echo "[$(date '+%F %T')] te done $m/$cell" || echo "TE_FAILED $m/$cell"
}
export -f te_job; export SEEDS INTENT_PYTHON MUJOCO_GL PYOPENGL_PLATFORM OMP_NUM_THREADS MKL_NUM_THREADS
te_list() {   # $1 model name, $2 checkpoint
  for t in I1 I2 I3 C1 C2 C3 C4 W1 W2 W3; do echo "$1|$2|n1_${t}_true|--tasks $t"; done
  echo "$1|$2|n1_W1linger_true|--tasks W1 --variants linger_in_tray"
}
( te_list IA-ACT_dag_r2 "$CKR2" | tr '\n' '\0' | xargs -0 -P 6 -I{} bash -c 'te_job "$@"' _ {} ; touch /workspace/STAGE_te_r2 ) &
TE2=$!

wait $D1 $D2 $D3 $D4
mv /workspace/dl_tsf/train_set_full /workspace/train_set_full
"$INTENT_PYTHON" - <<'PY'
import pyarrow as pa, pyarrow.parquet as pq
p = '/workspace/train_set_full/D_forecast/train/meta/episodes/chunk-000/file-000.parquet'
t = pq.read_table(p)
i = t.column_names.index('meta/episodes/file_index')
t = t.set_column(i, 'meta/episodes/file_index', pa.array([0] * len(t), type=t.schema.field(i).type))
pq.write_table(t, p)
print('FIXED_FILE_INDEX', len(t))
PY
# keep = 50/QĐ-HL quota minus the R3 C4/I1 low empty-gripper takeovers; every R3 root listed
"$INTENT_PYTHON" - <<'PY'
import json, glob, os, collections
rows = {}
for l in open('/workspace/r3_all_rows.jsonl'):
    r = json.loads(l); rows[r['episode_id']] = r
old = {os.path.basename(os.path.dirname(k)): set(v) for k, v in json.load(open('/workspace/r3_keep.json')).items()}
keep, c = {}, collections.Counter()
for d in sorted(glob.glob('/workspace/dagger_r3_data/dagger_r3/shards/*/hrc_forecast')):
    p = os.path.join(d, 'meta/hrc_episodes.jsonl')
    if not (os.path.exists(p) and os.path.getsize(p)):
        continue
    keep[d] = []
    want = old.get(os.path.basename(os.path.dirname(d)), set())
    for l in open(p):
        e = json.loads(l); i = int(e['episode_index'])
        if i not in want:
            continue
        tk = rows[e['episode_id']]['takeover']
        low_empty = e['task_name'] in ('C4', 'I1') and not tk.get('attached') and tk['tcp'][2] < .79
        c[(e['task_name'], 'dropped' if low_empty else 'kept')] += 1
        if not low_empty:
            keep[d].append(i)
json.dump(keep, open('/workspace/r3a_keep.json', 'w'))
for k in sorted(c): print('R3A_KEEP', k[0], k[1], c[k], flush=True)
PY
SHARDS=(/workspace/dagger_r1_data/dagger_r1_shards_163eps/shards/*/hrc_forecast)
for d in /workspace/dagger_r2_data/dagger_r2/shards/*/hrc_forecast /workspace/dagger_r3_data/dagger_r3/shards/*/hrc_forecast; do
  [ -s "$d/meta/hrc_episodes.jsonl" ] && SHARDS+=("$d")
done
log "merging ${#SHARDS[@]} shards"
./run.sh -m tools.merge_dagger_ds10 --orig /workspace/train_set_full --dagger "${SHARDS[@]}" --out /workspace/train_set_r3a \
  --keep /workspace/r3a_keep.json
cat /workspace/train_set_r3a/MERGE_REPORT.json
touch /workspace/STAGE_merge

mkdir -p /workspace/main
log "train -> $STEPS"
./run.sh -m tools.train_policy \
  --policy-config configs/policy/ia_act_dg_active.yaml \
  --train-config configs/policy/train_finetune_dg_r1.yaml \
  --train-set /workspace/train_set_r3a --output-dir "$OUT" \
  --init-from "$CKR2" \
  --steps "$STEPS" --lr 3e-5 --lr-backbone 1e-5 --lr-schedule cosine \
  --val-every 5000 --val-max-batches 250 --num-workers "$NW" \
  --device cuda > "$OUT.train.log" 2>&1
touch "$OUT/TRAIN_DONE" /workspace/STAGE_train
log "train done"; tail -n 2 "$OUT/val_log.jsonl" || true
wait $TE2 || true

N1_TRUE_ONLY=1 MODELS="IA-ACT_dag_r3a" MAIN_DIR=/workspace/main STEP="$STEP_PAD" EVAL_OUT=/workspace/main_eval_r3a P="$P" \
  bash workstation/rent/run_main_eval.sh
touch /workspace/STAGE_eval; log "eval n10 done"
te_list IA-ACT_dag_r3a "$OUT/checkpoints/$STEP_PAD/pretrained_model" | tr '\n' '\0' | xargs -0 -P "$P" -I{} bash -c 'te_job "$@"' _ {}
touch /workspace/STAGE_te; log "eval te done"

U=/workspace/upload_r3a; rm -rf "$U"; mkdir -p "$U/IA-ACT_dag_r3a/checkpoints"
cp -r "$OUT/checkpoints/$STEP_PAD" "$U/IA-ACT_dag_r3a/checkpoints/"
cp "$OUT"/*.jsonl "$OUT"/*.json "$U/IA-ACT_dag_r3a/" 2>/dev/null || true
cp "$OUT.train.log" /workspace/r3a.log /workspace/r3a_keep.json /workspace/train_set_r3a/MERGE_REPORT.json "$U/"
tar czf "$U/eval_r3a.tar.gz" -C /workspace main_eval_r3a eval_te
printf '{"title": "HRC DS 1.0 IA-ACT DAgger R3A %s steps", "id": "ddhung884/hrc-ds10-dagger-r3a-%s", "licenses": [{"name": "other"}]}\n' \
  "$STEPS" "$STEPS" > "$U/dataset-metadata.json"
$K datasets create -p "$U" -r zip -q || log "WARN kaggle upload failed (results stay on the pod for scp)"
touch /workspace/ALL_DONE; log "ALL_DONE"
