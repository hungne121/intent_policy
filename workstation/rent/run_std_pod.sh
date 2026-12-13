#!/usr/bin/env bash
# 28/QĐ-KT sửa đổi 9 + 10 (13/12/2026): phase A ablation on the standardized set std-1213, group-sequential stop rule.
#   Every arm: from ImageNet ResNet18, main-table recipe (train_m0m1.yaml, batch 32, seed 1000), train_set_full restricted
#   to configs/policy/std_1213_keep.json (paired D_forecast / D_observed episodes, no C4, + N5 in D_forecast).
#   Looks at 20k / 40k / 60k: the checkpoint is copied to keep_ckpt/<arm>_<step>, then N1 on the val seeds
#   300860-300879 x 9 tasks runs in the background while training goes on to the next look.
#   The decision (O'Brien-Fleming, paired McNemar) is computed on the laptop (tools/std_stop_rule.py), which writes
#   /workspace/STOP_<arm> (the arm stops training: running segment is killed) and finally /workspace/TEST_GO with lines
#   '<arm> <step>' (test once on 300900-300939). Pod flags: LOOK_<arm>_<step>_DONE, ARMS_IDLE, STD_DONE.
#   ARMS = arms on this pod, e.g. "full unif_am" | "base dg" | "am aact" | "ract"; PU = p_u for unif_am if full is elsewhere.
set -uo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/std.log 2>&1
export INTENT_PYTHON=/workspace/venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NC=$(getconf _NPROCESSORS_ONLN); CQ=$(awk '{if ($1 != "max") print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ -n "$CQ" ] && [ "$CQ" -gt 0 ] && [ "$CQ" -lt "$NC" ] && NC=$CQ
RAMG=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo); CM=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); [ -n "$CM" ] && [ "$CM" != max ] && [ $((CM / 1073741824)) -lt "$RAMG" ] && RAMG=$((CM / 1073741824))
ARMS=(${ARMS:?set ARMS}); LOOKS=(${LOOKS:-20000 40000 60000}); NA=${#ARMS[@]}
NW=${NW:-$(( (NC / 2) / NA ))}; [ "$NW" -lt 2 ] && NW=2; [ "$NW" -gt 8 ] && NW=8      # half the CPUs train, half evaluate
PE=${PE:-$(( (NC - NW * NA) * 10 / 13 ))}; PR_=$(( (RAMG - 6 * NA) * 10 / 26 )); [ "$PR_" -lt "$PE" ] && PE=$PR_; [ "$PE" -gt 8 ] && PE=8; [ "$PE" -gt 8 ] && PE=8; [ "$PE" -lt 1 ] && PE=1
W=/workspace; KEEP=configs/policy/std_1213_keep.json; export W
log() { echo "[$(date '+%F %T')] $*"; echo "[$(date '+%F %T')] $*" >> $W/progress.log; }
log "start ARMS=${ARMS[*]} LOOKS=${LOOKS[*]} vCPU $NC RAM ${RAMG}G train workers/arm $NW eval procs $PE"

# ---------------------------------------------------------------- env + data
python3 -m pip install -q --break-system-packages kaggle
bash workstation/rent/setup_train_env.sh & E=$!
mkdir -p $W/dl_tsf; kaggle datasets download -d ddhung884/hrc-ds10-train-set-full -p $W/dl_tsf --unzip -q && log "downloaded train_set_full"
wait $E; tail -n 1 $W/env.log | grep -q ENV_OK || { log "STOPPED: ENV_FAILED"; touch $W/STD_DONE; exit 2; }
mv $W/dl_tsf/train_set_full $W/train_set_full 2>/dev/null || true
"$INTENT_PYTHON" - <<'PY'
import pyarrow as pa, pyarrow.parquet as pq
for ds in ('D_forecast','D_observed'):
    p = f'/workspace/train_set_full/{ds}/train/meta/episodes/chunk-000/file-000.parquet'
    t = pq.read_table(p); i = t.column_names.index('meta/episodes/file_index')
    t = t.set_column(i, 'meta/episodes/file_index', pa.array([0] * len(t), type=t.schema.field(i).type)); pq.write_table(t, p)
print('FIXED_FILE_INDEX')
PY
log "data ready"

declare -A PC=([ract]=configs/policy/m0.yaml [aact]=configs/policy/m1_noh.yaml
               [base]=configs/policy/ablation_scratch_1213/base.yaml [dg]=configs/policy/ablation_scratch_1213/dg.yaml
               [am]=configs/policy/ablation_scratch_1213/am.yaml [full]=configs/policy/ablation_scratch_1213/full.yaml
               [unif_am]=$W/unif_am_run.yaml)
mkdir -p $W/keep_ckpt $W/ev

ev() {   # "tag|ckpt|seeds|extra|cell|args"
  IFS='|' read -r tag ck seeds extra cell args <<< "$1"
  local o=$W/ev/$tag/$cell; mkdir -p $W/ev/$tag
  [ -f "$o/summary.json" ] && return 0
  ./run.sh -m tools.eval_policy --checkpoint "$ck" --n-action-steps 10 --seeds $seeds $args $extra --device cuda --out "$o" > "$o.log" 2>&1 \
    || { echo "EVAL_FAILED $tag/$cell"; echo "$tag $cell" >> $W/errors.txt; }
}
export -f ev; export INTENT_PYTHON MUJOCO_GL PYOPENGL_PLATFORM OMP_NUM_THREADS MKL_NUM_THREADS
TASKS9="I1 I2 I3 C1 C2 C3 W1 W2 W3"; V20=$(seq -s ' ' 300860 300879)
EVQ=$W/evq; mkdir -p $EVQ
# one eval worker pool for the whole pod: job files dropped in $EVQ are run in order, $PE at a time
( while [ ! -f $W/STD_DONE ]; do
    for f in $(ls $EVQ/*.jobs 2>/dev/null); do
      mv "$f" "$f.run"; tr '\n' '\0' < "$f.run" | xargs -0 -P "$PE" -I{} bash -c 'ev "$@"' _ {}; mv "$f.run" "$f.done"
      b=$(basename "$f" .jobs); touch $W/${b}_DONE; log "eval done $b"
    done; sleep 20; done ) & EQ=$!

look_jobs() { local m=$1 s=$2 ck=$W/keep_ckpt/${m}_$2
  for t in $TASKS9; do echo "look_${m}_${s}|$ck|$V20||n1_$t|--tasks $t"; done > $EVQ/LOOK_${m}_${s}.jobs; }

arm() { local m=$1 g=$2 s prev=0
  for s in "${LOOKS[@]}"; do
    [ -f $W/STOP_$m ] && { log "$m stopped by rule before $s"; break; }
    local rs=; [ "$prev" -gt 0 ] && rs=--resume
    [ "$prev" -eq 0 ] && [ -d $W/init/$m ] && rs="--init-from $W/init/$m"   # sửa đổi 13: continue a downloaded checkpoint
    CUDA_VISIBLE_DEVICES=$g ./run.sh -m tools.train_policy --policy-config ${PC[$m]} --train-config configs/policy/train_m0m1.yaml \
      --train-set $W/train_set_full --keep-episodes $KEEP --output-dir $W/abl/$m --steps $s --batch-size 32 --save-every 20000 \
      --val-every 20000 --num-workers $NW --device cuda --video-backend torchcodec $rs >> $W/ft_$m.log 2>&1 & echo $! > $W/pid_$m
    wait $(cat $W/pid_$m); rc=$?
    [ -f $W/STOP_$m ] && { log "$m stopped by rule during segment to $s"; break; }
    [ $rc -ne 0 ] && { log "TRAIN_FAILED $m at $s (rc $rc)"; echo "train $m" >> $W/errors.txt; break; }
    d=$W/abl/$m/checkpoints/$(printf %06d $s); [ -f $d/COMPLETE.json ] || { log "TRAIN_FAILED $m: no $d"; break; }
    T=$((s + ${OFFSET:-0})); cp -r $d/pretrained_model $W/keep_ckpt/${m}_$T; look_jobs $m $T; log "look $m $T: checkpoint kept, val eval queued"
    prev=$s
  done
  log "$m training loop ended"; touch $W/IDLE_$m; }

# kill a running segment as soon as the laptop writes STOP_<arm>
( while [ ! -f $W/STD_DONE ]; do for f in $W/STOP_*; do [ -e "$f" ] || continue; m=${f##*/STOP_}
    p=$(cat $W/pid_$m 2>/dev/null); [ -n "$p" ] && kill -0 $p 2>/dev/null && { pkill -P $p 2>/dev/null; kill $p 2>/dev/null; log "killed $m segment (STOP)"; }
  done; sleep 30; done ) &

NGPU=$(nvidia-smi -L | wc -l); i=0; AP=()
for m in "${ARMS[@]}"; do
  [ "$m" = unif_am ] && continue
  arm $m $(( i % NGPU )) & AP+=($!); i=$((i + 1))
done
if [[ " ${ARMS[*]} " == *" unif_am "* ]]; then
  pu=${PU:-}
  while [ -z "$pu" ]; do
    pu=$(grep -E '^step=([2-9][0-9]{3}|[0-9]{5,}) ' $W/ft_full.log 2>/dev/null | grep -o 'masked_share=[0-9.]*' | tail -1 | cut -d= -f2)
    [ -z "$pu" ] && sleep 30; done
  sed -E "s/^(\s*non_decision_forecast_drop:).*/\1 $pu/; s/^(\s*decision_forecast_drop:).*/\1 $pu/" \
      configs/policy/ablation_scratch_1213/unif_am.yaml > $W/unif_am_run.yaml
  echo "# p_u = $pu: realised masked share of 'full' after >= 2000 steps on std-1213" >> $W/unif_am_run.yaml
  log "unif_am p_u $pu"
  arm unif_am $(( i % NGPU )) & AP+=($!)
fi
( sleep 900; for m in "${ARMS[@]}"; do echo "$m $(grep -o 'steps/s=[0-9.]*' $W/ft_$m.log 2>/dev/null | tail -1)"; done > $W/THROUGHPUT
  log "THROUGHPUT $(tr '\n' ';' < $W/THROUGHPUT)" ) &
wait "${AP[@]}"; touch $W/ARMS_IDLE; log "all arms idle; waiting for TEST_GO"

# ---------------------------------------------------------------- test once (arms + steps chosen by the stop rule)
while [ ! -f $W/TEST_GO ]; do sleep 30; done
T40=$(seq -s ' ' 300900 300939); T20=$(seq -s ' ' 300900 300919)
while read -r m s; do [ -z "$m" ] && continue; ck=$W/keep_ckpt/${m}_$s
  for t in $TASKS9; do echo "test_$m|$ck|$T40|--allow-test|n1_$t|--tasks $t"; done
  echo "test_$m|$ck|$T40|--allow-test|n6_I3|--group N6 --tasks I3 --variants switch_before_commit switch_after_commit"
  if [ "$m" != aact ] && [ "$m" != ract ]; then
    for t in $TASKS9; do echo "test_${m}_mask|$ck|$T20|--allow-test --forecast-condition masked|n1_$t|--tasks $t"; done
    for t in I1 I3 C1 C3 W1 W2; do echo "test_$m|$ck|$T20|--allow-test|n5_$t|--group N5 --fault-type spatial_fault --tasks $t"; done
  fi
done < $W/TEST_GO > $EVQ/TEST.jobs
while [ ! -f $W/TEST_DONE ]; do sleep 30; done
cd $W && tar czf std_results.tgz ev progress.log std.log ft_*.log THROUGHPUT unif_am_run.yaml TEST_GO abl/*/val_log.jsonl abl/*/train_log.jsonl abl/*/run_meta.json keep_ckpt 2>/dev/null
touch $W/STD_DONE; log STD_DONE; kill $EQ 2>/dev/null
