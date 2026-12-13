#!/usr/bin/env bash
# 12/12/2026 (27/QĐ-KT, KET_QUA_KHAO_SAT_2026-12-12.md): one command on ONE pod (any 24 GB GPU; parallel sims follow vCPU / RAM):
#   P1  re-score the current checkpoints under eval-rules-2026-12-12 on seeds 300800-300819 (comparable with the thesis)
#       + their N1 success on the VALIDATION seeds 300860-300879 (per-task quotas of P2; never used for the thesis numbers)
#   P2  one DAgger round per model from ITS OWN rollouts, same rule for all three. PILOT first: one 8-seed chunk per model x
#       task, checked by workstation/rent/dag_check.py (expert success, expert failures, takeover excess, every label);
#       any failing cell -> the script STOPS (FT3_STOPPED, ft3_pilot.tgz), no automatic re-collection. Then the full batch,
#       checked again before the merge. Task t gets
#       quota_t = round((1 - CSR_val_t) x QUOTA) takeovers (tasks with a takeover expert: I1 I2 C1 C2 W1 W2 W3);
#       IA-ACT / A-ACT: forecast expert -> D_forecast; R-ACT: reactive expert (--expert-mode observed) -> D_observed
#   P3  fine-tune the three, same budget: STEPS steps, lr 1e-4 -> 1e-5 by cosine (cosine_ratio 0.1), backbone 1e-5 -> 1e-6,
#       batch 32, seed 1000, DAG x2, checkpoints every SAVE steps (all kept)
#   P4  checkpoint selection = 9-task macro CSR on the validation seeds 300860-300879 (N1, 11 cells)
#   P5  final test once on the test split 300900-300939: N1 + N6 I3 + N7 for the three selected models, + IA-ACT masked N1,
#       + IA-ACT N5 spatial true / masked
# Needs: repo at /workspace/hrc (this script inside), Kaggle token (~/.kaggle/kaggle.json), checkpoints copied from the laptop:
#   /workspace/ckpt/IA = outputs/hrc_ds_1_0/dag_r3a_10k/ckpt/pretrained_model
#   /workspace/ckpt/A  = outputs/hrc_ds_1_0/final2_1205/main/A-ACT-FT/checkpoints/020000/pretrained_model
#   /workspace/ckpt/R  = outputs/hrc_ds_1_0/final_1205/ractft/main/R-ACT-FT/checkpoints/030000/pretrained_model
#   /workspace/r3a_keep.json = outputs/hrc_ds_1_0/dag_r3a_10k/r3a_keep.json
# Log /workspace/ft3.log; progress (phase, group/model, task, done/total, errors) every 60 s in /workspace/progress.log, latest
# snapshot /workspace/progress_now.txt; stage flags /workspace/STAGE_*; final archive /workspace/ft3_results.tgz + flag FT3_DONE.
# Env: ABL=1 adds P6 (IA-ACT ablations nomask / nosample, same data, init and budget; test N1 + N6 + N7). curpose dropped (28/QĐ-KT sửa đổi 3).
#   LEAN=1 = cheap variant: no P1 re-score (only the validation run that sets the quotas), selection among 10k / 15k / 20k.
#   SKIP_TEST=1 = 28/QĐ-KT balancing round: no P5 test. Validation results already in /workspace/ev/val0_* are reused (ev skips them).
#   P (parallel sims, default min((vCPU - 2) / 1.3, (RAM - 4 GB) / 2.6 GB)), STEPS (20000), SAVE (5000), QUOTA (60), SKIP_P1=1.
set -uo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/ft3.log 2>&1
export INTENT_PYTHON=/workspace/venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# measured 12/12 on the laptop: one eval / collect process = 2.4 GB RAM, 1.3 cores, 0.33 GB VRAM
#   -> P = min((vCPU - 2) / 1.3, (RAM - 4) / 2.6): 2 cores and 4 GB kept for the shell, xargs and the reporter
# container limits (cgroup) win over the host numbers; getconf, not nproc: nproc obeys OMP_NUM_THREADS=1 set above (pod 12/12: P=1)
NC=$(getconf _NPROCESSORS_ONLN); CQ=$(awk '{if ($1 != "max") print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ -n "$CQ" ] && [ "$CQ" -gt 0 ] && [ "$CQ" -lt "$NC" ] && NC=$CQ
RAMG=$(awk '/MemTotal/{print int($2/1048576)}' /proc/meminfo); CM=$(cat /sys/fs/cgroup/memory.max 2>/dev/null); [ -n "$CM" ] && [ "$CM" != max ] && [ $((CM / 1073741824)) -lt "$RAMG" ] && RAMG=$((CM / 1073741824))
PC_=$(( (NC - 2) * 10 / 13 )); PR_=$(( (RAMG - 4) * 10 / 26 )); P=${P:-$(( PC_ < PR_ ? PC_ : PR_ ))}; [ "$P" -lt 1 ] && P=1
STEPS=${STEPS:-20000}; SAVE=${SAVE:-5000}; QUOTA=${QUOTA:-60}; [ "${LEAN:-0}" = 1 ] && SKIP_P1=1
# 28/QĐ-KT sửa đổi 2: steps may differ per model (equal per-task CSR is the goal, not equal steps)
declare -A ST=([IA]=${STEPS_IA:-$STEPS} [A]=${STEPS_A:-$STEPS} [R]=${STEPS_R:-$STEPS})
W=/workspace; K=kaggle; export W
log() { echo "[$(date '+%F %T')] $*"; echo "[$(date '+%F %T')] $*" >> $W/progress.log; }
phase() { echo "$1" > $W/PHASE; log "phase $1 start"; }
stop() {   # stop and report, never retry: $1 = reason
  log "STOPPED: $1"; touch $W/FT3_STOPPED
  (cd $W && tar czf ft3_pilot.tgz ft3.log progress.log quotas.json dagcheck_*.json dag ev/val0_* 2>/dev/null)
  touch $W/FT3_DONE; kill $PROG 2>/dev/null; exit 2; }
log "start P=$P (vCPU $NC, RAM ${RAMG} GB) STEPS=$STEPS SAVE=$SAVE QUOTA=$QUOTA LEAN=${LEAN:-0} ABL=${ABL:-0}"
echo P0 > $W/PHASE
python3 workstation/rent/ft3_progress.py --w $W --steps $STEPS 2>>$W/ft3.log & PROG=$!
for m in IA A R; do [ -f $W/ckpt/$m/model.safetensors ] || stop "MISSING $W/ckpt/$m"; done

# ---------------------------------------------------------------- P0 env + data (parallel)
python3 -m pip install -q --break-system-packages kaggle
bash workstation/rent/setup_train_env.sh & E=$!
dl() { mkdir -p "$2"; $K datasets download -d "ddhung884/$1" -p "$2" --unzip -q && log "downloaded $1"; }
dl hrc-ds10-train-set-full $W/dl_tsf & D1=$!
dl hrc-ds10-dagger-r1-data $W/dagger_r1_data & D2=$!
dl hrc-ds10-dagger-r2-data $W/dagger_r2_data & D3=$!
dl hrc-ds10-dagger-r3-data $W/dagger_r3_data & D4=$!
wait $E; tail -n 1 $W/env.log | grep -q ENV_OK || stop ENV_FAILED
log "env ready"

CELLS_N1() { for t in I1 I2 I3 C1 C2 C3 W1 W2 W3; do echo "n1_${t}|--tasks $t"; done
             echo "n1_W1linger|--tasks W1 --variants linger_in_tray"; echo "n1_W3contest|--tasks W3 --variants contest_middle"; }
CELLS_DIS() { echo "n6_I3|--group N6 --tasks I3 --variants switch_before_commit switch_after_commit"
              for t in I1 I2 I3 C1 W2 W3; do echo "n7_${t}|--group N7 --tasks $t"; done; }
CELLS_N5() { for t in I1 I3 C1 C3 W1 W2; do echo "n5_${t}|--group N5 --fault-type spatial_fault --tasks $t"; done; }
ev() {   # "tag|ckpt|seeds|extra|cell|args"
  IFS='|' read -r tag ck seeds extra cell args <<< "$1"
  local o=$W/ev/$tag/$cell; mkdir -p $W/ev/$tag
  [ -f "$o/summary.json" ] && return 0
  ./run.sh -m tools.eval_policy --checkpoint "$ck" --n-action-steps 10 --seeds $seeds $args $extra --device cuda --out "$o" > "$o.log" 2>&1 \
    || { echo "EVAL_FAILED $tag/$cell"; echo "$(cat $W/PHASE) $tag $cell" >> $W/errors.txt; }
}
export -f ev; export W INTENT_PYTHON MUJOCO_GL PYOPENGL_PLATFORM OMP_NUM_THREADS MKL_NUM_THREADS
jobs_for() {   # tag ckpt seeds extra cellfn...
  local tag=$1 ck=$2 seeds=$3 extra=$4; shift 4
  for fn in "$@"; do $fn | while IFS='|' read -r c a; do echo "$tag|$ck|$seeds|$extra|$c|$a"; done; done
}
run_jobs() { phase $1; tee $W/jobs_$1.txt | tr '\n' '\0' | xargs -0 -P "$P" -I{} bash -c 'ev "$@"' _ {}; }   # $1 = phase
VAL=$(seq -s ' ' 300860 300879); SELV=$(seq -s ' ' 300860 ${SEL_LAST:-300899}); THESIS=$(seq -s ' ' 300800 300819); TEST=$(seq -s ' ' 300900 300939)

# ---------------------------------------------------------------- P1 re-score + validation success of the current models
{ for m in IA A R; do jobs_for val0_$m $W/ckpt/$m "$VAL" "" CELLS_N1; done
  if [ "${SKIP_P1:-0}" != 1 ]; then
    for m in IA A R; do jobs_for rescore_$m $W/ckpt/$m "$THESIS" "" CELLS_N1 CELLS_DIS; done
    jobs_for rescore_IAmask $W/ckpt/IA "$THESIS" "--forecast-condition masked" CELLS_N1
    jobs_for rescore_IA $W/ckpt/IA "$THESIS" "" CELLS_N5; jobs_for rescore_IAmask $W/ckpt/IA "$THESIS" "--forecast-condition masked" CELLS_N5
  fi; } | run_jobs P1
touch $W/STAGE_P1; log "P1 done"

# ---------------------------------------------------------------- P2 quotas + DAgger round from each model's own rollouts
"$INTENT_PYTHON" - <<PY
import json, glob, os
W='$W'; Q=int('$QUOTA'); out={}; csr={}
# 28/QĐ-KT sửa đổi 1-2: only the target tasks of each model; quota = round(Q (1 - CSR)) + round(2 Q (best CSR of the task - CSR)):
# the model further below the best one on a task gets more takeovers
TARGETS=json.loads(os.environ.get('TARGETS') or '{"IA":["I2","C2","W3"],"A":["C1","C2","W3"],"R":["C1","C2","W3"]}')
for m in ('IA','A','R'):
    for t in ('I1','I2','C1','C2','W1','W2','W3'):
        n=s=0
        for f in glob.glob(f'{W}/ev/val0_{m}/n1_{t}*/summary.json'):
            a=json.load(open(f))[0]['aggregated']; n+=a['n_episodes']; s+=a['n_success']
        if n: csr.setdefault(m,{})[t]=s/n
for m in ('IA','A','R'):
    q={}
    for t in TARGETS.get(m, []):
        if t not in csr.get(m, {}): continue
        best=max(csr[x].get(t, 0.) for x in csr)
        q[t]=round((1-csr[m][t])*Q)+round(2*Q*(best-csr[m][t]))
    out[m]={t:v for t,v in q.items() if v>0}
json.dump(out,open(f'{W}/quotas.json','w'),indent=1); print('QUOTAS',json.dumps(out))
json.dump(csr,open(f'{W}/csr_val.json','w'),indent=1)
PY
dag() {   # "model|task|first_seed|n|mode"
  IFS='|' read -r m t s0 n mode <<< "$1"
  local o=$W/dag/$m/${t}_$s0; mkdir -p $W/dag/$m
  ./run.sh tools/dagger_collect.py --checkpoint $W/ckpt/$m --tasks $t --seed-list $(seq -s ' ' $s0 $((s0 + n - 1))) --root $o \
    --expert-mode $mode --device cuda > $o.log 2>&1 || { echo "COLLECT_FAILED $m $t $s0"; echo "$(cat $W/PHASE) $m $t" >> $W/errors.txt; }
}
export -f dag
plan() {   # $1 = pilot (first 8-seed chunk of every model x task) | full (the remaining chunks)
  "$INTENT_PYTHON" - "$1" <<PY
import json, math, sys
import yaml
q=json.load(open('$W/quotas.json')); pilot=sys.argv[1]=='pilot'; csr=json.load(open('$W/csr_val.json'))
dc=yaml.safe_load(open('configs/hrc/dagger.yaml')); EXC=dc.get('gate_exceptions') or {}; PCH=dc.get('pilot_chunks') or {}   # 28/QĐ-KT sửa đổi 4
for m,tq in q.items():
    mode='observed' if m=='R' else 'forecast'
    for t,k in tq.items():
        # 27/QĐ-KT #20: only failed rollouts give takeovers -> seeds ~ k / (failure share x expert acceptance 0.6, R2/R3 logs);
        # failure share from the validation run (floor 0.1); chunks of 8 seeds, at most 400
        acc=float(EXC.get(f'{m}/{t}',{}).get('acceptance', .6)); npil=int(PCH.get(f'{m}/{t}', 1))
        fail=max(.1, 1-csr.get(m,{}).get(t,0.)); n=min(400, math.ceil(k/(fail*acc))); n=8*max(math.ceil(n/8), npil)
        for s0 in range(300400, 300400+n, 8):
            if (s0 < 300400+8*npil)==pilot: print(f'{m}|{t}|{s0}|8|{mode}')
PY
}
run_dag() { phase $1; plan $2 | tee $W/jobs_$1.txt | tr '\n' '\0' | xargs -0 -P "$P" -I{} bash -c 'dag "$@"' _ {}; }
log "I3: no takeover expert (tools/dagger_collect.py takeover_expert) -> no I3 takeovers for any model"
run_dag P2_pilot pilot
"$INTENT_PYTHON" workstation/rent/dag_check.py --dag $W/dag --ev $W/ev --quotas $W/quotas.json --stage pilot --out $W/dagcheck_pilot.json \
  | tee -a $W/progress.log; [ "${PIPESTATUS[0]}" = 0 ] || stop "pilot DAgger batch failed the gate (dagcheck_pilot.json); full collection NOT started"
log "pilot DAgger batch passed the gate"
run_dag P2_full full
"$INTENT_PYTHON" workstation/rent/dag_check.py --dag $W/dag --ev $W/ev --quotas $W/quotas.json --stage full --out $W/dagcheck_full.json \
  | tee -a $W/progress.log; [ "${PIPESTATUS[0]}" = 0 ] || stop "full DAgger collection failed the gate (dagcheck_full.json); no merge / training"
touch $W/STAGE_P2a; log "P2 collect done"
wait $D1 $D2 $D3 $D4; mv $W/dl_tsf/train_set_full $W/train_set_full 2>/dev/null || true
"$INTENT_PYTHON" - <<'PY'
import pyarrow as pa, pyarrow.parquet as pq
for ds in ('D_forecast','D_observed'):
    p = f'/workspace/train_set_full/{ds}/train/meta/episodes/chunk-000/file-000.parquet'
    t = pq.read_table(p); i = t.column_names.index('meta/episodes/file_index')
    t = t.set_column(i, 'meta/episodes/file_index', pa.array([0] * len(t), type=t.schema.field(i).type)); pq.write_table(t, p)
print('FIXED_FILE_INDEX')
PY
# keep = first quota accepted episodes per task in seed order (39/QĐ-HL), + the R1-R3 episodes of R3A for IA / A
"$INTENT_PYTHON" - <<PY
import json, glob, os
W='$W'; q=json.load(open(f'{W}/quotas.json')); old=json.load(open(f'{W}/r3a_keep.json'))
for m in ('IA','A','R'):
    sub='hrc_observed' if m=='R' else 'hrc_forecast'; keep={} if m=='R' else dict(old)
    # R3A train set = original + all R1 + all R2 + the kept R3 episodes (run_final2_pod.sh); R-ACT has no earlier takeovers
    r12=[r for r in sorted(glob.glob(f'{W}/dagger_r1_data/dagger_r1_shards_163eps/shards/*/hrc_forecast')+glob.glob(f'{W}/dagger_r2_data/dagger_r2/shards/*/hrc_forecast'))
         if os.path.getsize(f'{r}/meta/hrc_episodes.jsonl') > 0]
    roots=[] if m=='R' else r12 + list(old)
    for t,k in q.get(m,{}).items():
        rows=[]
        for r in sorted(glob.glob(f'{W}/dag/{m}/{t}_*/{sub}')):
            f=f'{r}/meta/hrc_episodes.jsonl'
            if os.path.exists(f):
                for l in open(f):
                    e=json.loads(l)
                    if e.get('accepted', True): rows.append((e['seed'], os.path.realpath(r), e['episode_index']))
        for s, r, i in sorted(rows)[:k]:
            keep.setdefault(r, []).append(i)
            if r not in roots: roots.append(r)
    json.dump(keep, open(f'{W}/keep_{m}.json','w')); open(f'{W}/roots_{m}.txt','w').write('\n'.join(roots))
    print(m, 'new takeovers', sum(len(v) for r,v in keep.items() if r not in old))
PY
merge() { local m=$1 ds=$2
  [ -s $W/roots_$m.txt ] || { log "no takeovers for $m: base set only"; ln -sfn $W/train_set_full $W/ts_$m; return; }
  ./run.sh -m tools.merge_dagger_ds10 --orig $W/train_set_full --dagger $(cat $W/roots_$m.txt) --out $W/ts_$m --keep $W/keep_$m.json --dataset $ds \
    > $W/merge_$m.log 2>&1 || log "MERGE_FAILED $m"; }
phase P2_merge; merge IA D_forecast & merge A D_forecast & merge R D_observed & wait
grep -q MERGE_FAILED $W/ft3.log && stop "merge failed (merge_*.log)"
touch $W/STAGE_P2; log "P2 merge done"

# ---------------------------------------------------------------- P3 fine-tune, same recipe for the three (run together)
declare -A PC=([IA]=configs/policy/ia_act_dg_active.yaml [A]=configs/policy/m1_noh.yaml [R]=configs/policy/m0.yaml)
phase P3; NW=$(( (NC - 2) / 3 )); [ "$NW" -gt 8 ] && NW=8; TP=()
for m in IA A R; do
  ( ./run.sh -m tools.train_policy --policy-config ${PC[$m]} --train-config configs/policy/train_finetune_dg_r1.yaml \
      --train-set $W/ts_$m --output-dir $W/ft/$m --init-from $W/ckpt/$m --steps ${ST[$m]} --save-every $SAVE --val-every $SAVE \
      --val-max-batches 250 --lr 1e-4 --lr-backbone 1e-5 --lr-schedule cosine_ratio --lr-final-ratio 0.1 --num-workers $NW \
      --device cuda > $W/ft_$m.log 2>&1 || log "TRAIN_FAILED $m" ) & TP+=($!)
done
# train_policy keeps the latest two numbered checkpoints: copy every finished one for the selection
( while [ ! -f $W/STAGE_P3 ]; do for d in $W/ft/*/checkpoints/[0-9]*; do
    [ -f $d/COMPLETE.json ] || continue; m=$(basename $(dirname $(dirname $d))); s=$(basename $d)
    [ -d $W/keep_ckpt/$m/$s ] || { mkdir -p $W/keep_ckpt/$m; cp -r $d/pretrained_model $W/keep_ckpt/$m/$s; }; done; sleep 30; done ) & CP=$!
wait "${TP[@]}"; sleep 40; touch $W/STAGE_P3; wait $CP; log "P3 train done"
grep -q TRAIN_FAILED $W/ft3.log && stop "training failed (ft_*.log)"

# ---------------------------------------------------------------- P4 selection: lowest val L1 among the saved checkpoints
# 28/QĐ-KT sửa đổi 6: select by val loss (ACT practice; rule fixed before evaluation), LEAN = second half of the run only,
# then ONE validation rollout of each selected checkpoint (40 seeds 300860-300899) to check the per-task CSR balance
"$INTENT_PYTHON" - <<PY
import json, os
W='$W'; best={}; ST={'IA': int('${ST[IA]}'), 'A': int('${ST[A]}'), 'R': int('${ST[R]}')}; lean='${LEAN:-0}'=='1'
for m in ('IA','A','R'):
    rows=[json.loads(l) for l in open(f'{W}/ft/{m}/val_log.jsonl') if l.strip()]
    ok={int(r['step']): r['val_l1'] for r in rows if os.path.isdir(f"{W}/keep_ckpt/{m}/{int(r['step']):06d}")
        and int(r['step']) > 0 and (not lean or int(r['step']) >= ST[m] // 2)}
    s=min(ok, key=ok.get); best[m]=dict(step=f'{s:06d}', val_l1=ok[s], candidates=ok)
json.dump(best, open(f'{W}/selected.json','w'), indent=1); print('SELECTED', json.dumps(best))
PY
{ for m in IA A R; do s=$("$INTENT_PYTHON" -c "import json;print(json.load(open('$W/selected.json'))['$m']['step'])")
    jobs_for sel_${m}_$s $W/keep_ckpt/$m/$s "$SELV" "" CELLS_N1; done; } | run_jobs P4
touch $W/STAGE_P4; log "P4 selection done"

# ---------------------------------------------------------------- P5 final test (once) on 300900-300939
# 28/QĐ-KT: a CSR-balancing round stops after the validation selection (SKIP_TEST=1); the test split runs once at the end
sel() { "$INTENT_PYTHON" -c "import json;print(json.load(open('$W/selected.json'))['$1']['step'])"; }
if [ "${SKIP_TEST:-0}" != 1 ]; then
{ for m in IA A R; do jobs_for test_$m $W/keep_ckpt/$m/$(sel $m) "$TEST" "--allow-test" CELLS_N1 CELLS_DIS; done
  jobs_for test_IAmask $W/keep_ckpt/IA/$(sel IA) "$TEST" "--allow-test --forecast-condition masked" CELLS_N1
  jobs_for test_IA $W/keep_ckpt/IA/$(sel IA) "$TEST" "--allow-test" CELLS_N5
  jobs_for test_IAmask $W/keep_ckpt/IA/$(sel IA) "$TEST" "--allow-test --forecast-condition masked" CELLS_N5; } | run_jobs P5
fi
touch $W/STAGE_P5; log "P5 test done"

# ---------------------------------------------------------------- P6 (ABL=1 only) ablations of IA-ACT, same data / budget / init
if [ "${ABL:-0}" = 1 ]; then
  echo P6 > $W/PHASE; AB=(); for v in nomask nosample; do
    ( ./run.sh -m tools.train_policy --policy-config configs/policy/ablation_1212/ia_act_$v.yaml --train-config configs/policy/train_finetune_dg_r1.yaml \
        --train-set $W/ts_IA --output-dir $W/abl/$v --init-from $W/ckpt/IA --steps $STEPS --save-every $STEPS --val-every $STEPS --val-max-batches 250 \
        --lr 1e-4 --lr-backbone 1e-5 --lr-schedule cosine_ratio --lr-final-ratio 0.1 --num-workers $NW --device cuda > $W/abl_$v.log 2>&1 || log "TRAIN_FAILED abl $v" ) & AB+=($!)
  done; wait "${AB[@]}"
  { for v in nomask nosample; do jobs_for abl_$v $W/abl/$v/checkpoints/last/pretrained_model "$TEST" "--allow-test" CELLS_N1 CELLS_DIS; done; } | run_jobs P6
  touch $W/STAGE_P6; log "P6 ablation done"
fi
cd $W && tar czf ft3_results.tgz ev quotas.json selected.json dagcheck_*.json progress.log keep_ckpt ft/*/val_log.jsonl ft_*.log merge_*.log dag/*/*.log ft3.log $(ls -d abl/*/checkpoints/last abl_*.log 2>/dev/null) 2>/dev/null
echo DONE > $W/PHASE; touch $W/FT3_DONE; log FT3_DONE; sleep 2; kill $PROG 2>/dev/null
