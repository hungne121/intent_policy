#!/usr/bin/env bash
# 39/40/QĐ-HL gate F, FULLY AUTONOMOUS pod: env -> data -> train sets E0/E1/E2/E2m -> LR pilot -> 4 fine-tunes of M* 60k (2 at a time) ->
# closed-loop eval (base + 4 branches, 11 conditions, validation seeds) -> upload everything to HF -> exit. When this script ends the
# container ends and the pod is EXITED (compute billing stops); the pod-scoped key cannot delete a pod (17/11), so deletion is done later.
# Whatever happens (error, SIGTERM, T_MAX_S wall-clock cap) the EXIT trap uploads what exists and the script ends: the pod never idles.
# Needs env HF_TOKEN (write token of the train repo) and HF_TOKEN_DATA (read token of the collect repo); never echoed. Package unpacked in /workspace/hrc (workstation/rent/gate_f_start.sh does that).
#   gate F: merged set F (original + failure-rate corrective / takeover episodes) and control F0 (original only), lr 1e-5, trained together.
#   The token is read from env HF_TOKEN only (a RunPod secret reference), never echoed.
#   env: LR_LIST="1e-4 3e-5 1e-5"  PILOT_STEPS=1500  T_MAX_S=22000  SEEDS="300820 ... 300859"  NW=<eval workers>  TAG=<date>
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"; TAG="${TAG:-$(date +%F_%H%M)}"; LOG="$ROOT/run_gate_f.log"
MODE="${GATE_F_MODE:-full}"
T_MAX_S="${T_MAX_S:-$([ "$MODE" = canary ] && echo 1200 || echo 22000)}"
HF_CKPT_REPO="${HF_CKPT_REPO:-Hungdd88/hrc-train-20261118}"; HF_DATA_REPO="${HF_DATA_REPO:-Hungdd88/hrc-collect-20261118}"
case "$TAG" in canary_*) ;; *) [ "$MODE" = canary ] && TAG="canary_$TAG";; esac; export TAG MODE   # same tag in the outer, inner and final-upload shells
OUT="$ROOT/outputs/gate_f_$TAG"; mkdir -p "$OUT"; GC=/workspace/gc; mkdir -p "$GC" /workspace/data
T0=$(date +%s)
step() { echo; echo "===== [$(date '+%F %T')] +$(( $(date +%s) - T0 ))s $*"; echo "$(date '+%F %T') +$(( $(date +%s) - T0 ))s $*" >> "$OUT/stage_times.txt"; }
stop_pod() {   # try to stop this pod; the pod-scoped key may refuse (17/11: remove was Unauthorized), then the controller deletes it
    if command -v runpodctl >/dev/null 2>&1 && [ -n "${RUNPOD_POD_ID:-}" ]; then
        runpodctl stop pod "$RUNPOD_POD_ID" >>"$LOG" 2>&1 && echo "$(date '+%F %T') runpodctl stop ok" >>"$LOG" || echo "$(date '+%F %T') runpodctl stop FAILED" >>"$LOG"
    else echo "$(date '+%F %T') no runpodctl / pod id" >>"$LOG"; fi
}
if [ -z "${GC_INNER:-}" ]; then                       # outer shell: restart guard, hard wall-clock cap, then the final upload no matter what
    export GC_INNER=1
    if python3 - "$HF_CKPT_REPO" "gate_f_$TAG/FINISHED" <<'PY'
import os, sys
from huggingface_hub import HfApi
sys.exit(0 if HfApi(token=os.environ['HF_TOKEN']).file_exists(sys.argv[1], sys.argv[2], repo_type='model') else 1)
PY
    then echo "$(date '+%F %T') FINISHED flag exists on HF (container was restarted): not running again" >>"$LOG"; stop_pod; exit 0; fi
    timeout -k 120 "$T_MAX_S" bash "$0" "$@" >>"$LOG" 2>&1; rc=$?
    echo "$(date '+%F %T') INNER_EXIT rc=$rc (124 = T_MAX_S cap)" >>"$LOG"
    pkill -P $$ 2>/dev/null; sleep 5
    echo "finished rc=$rc $(date '+%F %T')" > "$OUT/FINISHED"
    bash "$0" --final-upload >>"$LOG" 2>&1
    echo "$(date '+%F %T') GATE_F_FINISHED rc=$rc" >>"$LOG"
    stop_pod
    "${INTENT_PYTHON:-python3}" - "$HF_CKPT_REPO" "$TAG" "$LOG" <<'PY' 2>/dev/null
import os, sys
from huggingface_hub import HfApi
HfApi(token=os.environ['HF_TOKEN']).upload_file(path_or_fileobj=sys.argv[3], path_in_repo=f'gate_f_{sys.argv[2]}/run_gate_f.log', repo_id=sys.argv[1], repo_type='model')
PY
    exit 0
fi
VENV=/workspace/venv
upload() {   # best effort: logs + small results + final checkpoints of the finished branches
    "${INTENT_PYTHON:-python3}" - "$OUT" "$HF_CKPT_REPO" "$TAG" <<'PY'
import os, sys
from pathlib import Path
from huggingface_hub import HfApi
out, repo, tag = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
api = HfApi(token=os.environ['HF_TOKEN'])
ign = ['**/training_state.pt', '**/checkpoints/0*/**', '**/trajectories/**', '**/*.mp4', '**/_filtered/**']
api.upload_folder(folder_path=str(out), repo_id=repo, repo_type='model', path_in_repo=f'gate_f_{tag}', ignore_patterns=ign,
                  commit_message=f'gate F {tag} progress')
for extra in ('run_gate_f.log',):
    p = Path('/workspace/hrc') / extra
    if p.exists():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f'gate_f_{tag}/{extra}', repo_id=repo, repo_type='model')
print('uploaded')
PY
}
if [ "${1:-}" = "--final-upload" ]; then
    export INTENT_PYTHON="$VENV/bin/python"; [ -x "$INTENT_PYTHON" ] || export INTENT_PYTHON=python3
    step "final upload"; upload || echo "final upload failed"; exit 0
fi
trap 'echo "GATE_F_INNER_ERROR line $LINENO"' ERR
done_stage() { touch "$GC/$1.done"; }; is_done() { [ -f "$GC/$1.done" ]; }

step "1/7 env (training recipe of run_eval_full.sh)"; nvidia-smi --query-gpu=name,memory.total --format=csv
CPUS=$(python3 -c "import os; q=open('/sys/fs/cgroup/cpu.max').read().split() if os.path.exists('/sys/fs/cgroup/cpu.max') else ['max']; print(int(int(q[0])/int(q[1])) if q[0]!='max' else os.cpu_count())")
NW="${NW:-$(( CPUS / 3 > 12 ? 12 : CPUS / 3 ))}"; [ "$NW" -ge 2 ] || NW=2; TRW=$(( CPUS / 4 > 8 ? 8 : CPUS / 4 )); [ "$TRW" -ge 2 ] || TRW=2
echo "cpus $CPUS eval workers $NW train workers/branch $TRW"
if ! is_done env; then
    apt-get update -qq && apt-get install -y -qq ffmpeg libegl1 libgl1 libopengl0 >/dev/null
    python3 -m pip install -q --break-system-packages uv
    [ -x "$VENV/bin/python" ] || python3 -m uv venv -q -p 3.12 "$VENV"
    grep -v -E '^(lerobot|cuda-bindings|cuda-pathfinder|cuda-toolkit|nvidia-|triton)' workstation/env/ur_bullet312.txt > /tmp/req.txt
    python3 -m uv pip install -q -p "$VENV/bin/python" --torch-backend cu128 -r /tmp/req.txt
    python3 -m uv pip install -q -p "$VENV/bin/python" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@64b23178d5348609c266250d3e1f511eba4c33ff"
    python3 -m uv pip install -q -p "$VENV/bin/python" mujoco==3.3.7
    python3 -m uv pip install -q -p "$VENV/bin/python" --reinstall --no-deps --index-url https://pypi.org/simple torchcodec==0.11.1
    done_stage env
fi
export INTENT_PYTHON="$VENV/bin/python"
"$INTENT_PYTHON" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))" || exit 11
VB=torchcodec; "$INTENT_PYTHON" -c "from torchcodec.decoders import VideoDecoder" 2>/dev/null || VB=pyav; echo "video backend $VB"

step "2/7 data: original train set, corrective cells, M* 60k checkpoint"
if ! is_done data; then
    "$INTENT_PYTHON" - <<'PY' || exit 12
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download
tok = os.environ['HF_TOKEN']                          # write token of the train repo (also reads it)
tok_data = os.environ.get('HF_TOKEN_DATA') or tok      # read token of the collect (data) repo
D = Path('/workspace/data')
import time
def snap(**kw):
    for k in range(5):
        try:
            return snapshot_download(**kw)
        except Exception as e:                                   # HF 499 / 5xx on bursts of small files: back off and retry (resumes)
            print('download retry', k, type(e).__name__, str(e)[:120], flush=True); time.sleep(10 * (k + 1))
    raise SystemExit('download failed after 5 tries')
snap(repo_id='Hungdd88/hrc-collect-20261118', repo_type='dataset', allow_patterns=['train_sets/train_set_w2fixed/*', 'corrective_1120/*', 'dagger_1122/*'],
     ignore_patterns=['**/hrc_sidecar/**'], local_dir=str(D / 'dl'), token=tok_data, max_workers=4)
if not (D / 'train_set_w2fixed').exists():
    shutil.move(str(D / 'dl/train_sets/train_set_w2fixed'), str(D / 'train_set_w2fixed'))
if not (D / 'corrective').exists():
    shutil.move(str(D / 'dl/corrective_1120'), str(D / 'corrective'))
if not (D / 'dagger').exists():
    shutil.move(str(D / 'dl/dagger_1122'), str(D / 'dagger'))
snap(repo_id='Hungdd88/hrc-train-20261118', repo_type='model', allow_patterns=['2026-11-19_mstar/M-star/checkpoints/last/*'],
     local_dir='/workspace/ckpt', token=tok, max_workers=4)
print('data ready')
PY
    done_stage data
fi
MS=/workspace/ckpt/2026-11-19_mstar/M-star/checkpoints/last/pretrained_model
TS=/workspace/data/train_set_w2fixed; CORR=/workspace/data/corrective
STEP0=$(grep -o '"step": [0-9]*' "$MS/run_meta.json" | head -1 | grep -o '[0-9]*$'); echo "checkpoint step $STEP0"
[ "$STEP0" = 60000 ] || { echo "checkpoint is not step 60000"; exit 13; }
[ -f "$TS/build_report.json" ] || echo '{}' > "$TS/build_report.json"

# ---- gate F (39/40/QĐ-HL): one merged train set (original + failure-rate corrective / takeover episodes), lr 1e-5, control F0 = original only
step "3/7 merged train set F (+ control F0)"
SETS=/workspace/data/f_sets
if ! is_done sets; then
    rm -rf "$SETS"
    ./run.sh -m tools.build_merged_set --orig "$TS" --corr-root "$CORR" --dag-root /workspace/data/dagger/ds/hrc_forecast --out "$SETS" || exit 14
    cp "$SETS/MERGE_REPORT.json" "$OUT/"
    done_stage sets
fi
train_one() {  # $1 branch  $2 lr  $3 steps  $4 outdir  $5 extra args
    ./run.sh -m tools.train_policy --policy-config configs/policy/m_star.yaml --train-config configs/policy/train_finetune_f.yaml \
        --train-set "$SETS/$1" --output-dir "$4" --init-from "$MS" --lr "$2" --steps "$3" --num-workers "$TRW" --video-backend "$VB" ${5:-}
}
LR="${LR:-1e-5}"; STEPS_N="${STEPS_N:-10000}"
SEEDS="${SEEDS:-$(seq -s ' ' 300820 300859)}"; SEEDS_REG="${SEEDS_REG:-$(seq -s ' ' 300820 300839)}"; SEEDS_EXTRA="${SEEDS_EXTRA:-$(seq -s ' ' 300840 300859)}"
EV="$OUT/eval"; mkdir -p "$EV"
chunks() { echo "$1" | tr ' ' '\n' | paste -sd' ' | xargs -n 10; }          # 10 seeds per line
run_jobs() {   # $1 label, jobs file already written; NW processes in parallel
    step "eval $1 ($(wc -l < "$2") jobs, $NW processes)"; xargs -P "$NW" -I{} bash -c '{}' < "$2"; touch "$GC/eval_$1.done"
}
eval_model() {   # $1 label (F | F0), 11 conditions: targeted (I2, I3, C2, W1, W2) 40 seeds, regression (C1, C3, I1) 20 seeds
    M="$1"; ck="$OUT/train/$M/checkpoints/last/pretrained_model"
    [ -d "$ck" ] || { echo "no checkpoint for $M, eval skipped"; return; }
    is_done "eval_$M" && return
    JOBS="/tmp/jobs_gf_$M.txt"; : > "$JOBS"
    E="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./run.sh -m tools.eval_policy --checkpoint $ck --n-action-steps 10"
    k=0; while read -r S; do k=$((k+1))
        for T in I2 I3 C2 W2; do echo "$E --seeds $S --tasks $T --out $EV/${M}_${T}_c$k > $EV/${M}_${T}_c$k.log 2>&1" >> "$JOBS"; done
        echo "$E --seeds $S --tasks W1 --variants nominal linger_in_tray --out $EV/${M}_W1_c$k > $EV/${M}_W1_c$k.log 2>&1" >> "$JOBS"
        echo "$E --seeds $S --group N6 --tasks I3 --variants switch_before_commit switch_after_commit --out $EV/${M}_I3_N6_c$k > $EV/${M}_I3_N6_c$k.log 2>&1" >> "$JOBS"
    done < <(chunks "$SEEDS")
    k=0; while read -r S; do k=$((k+1))
        for T in C1 C3 I1; do echo "$E --seeds $S --tasks $T --out $EV/${M}_${T}_c$k > $EV/${M}_${T}_c$k.log 2>&1" >> "$JOBS"; done
    done < <(chunks "$SEEDS_REG")
    run_jobs "$M" "$JOBS"
}
eval_base_extra() {   # the gate-C baseline (same GPU type, same checkpoint) has 20 seeds for C2 / W1 / W2: the extra 20 seeds make them 40
    is_done eval_base_extra && return
    JOBS="/tmp/jobs_gf_base.txt"; : > "$JOBS"
    E="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./run.sh -m tools.eval_policy --checkpoint $MS --n-action-steps 10"
    k=0; while read -r S; do k=$((k+1))
        for T in C2 W2; do echo "$E --seeds $S --tasks $T --out $EV/base_${T}_x$k > $EV/base_${T}_x$k.log 2>&1" >> "$JOBS"; done
        echo "$E --seeds $S --tasks W1 --variants nominal linger_in_tray --out $EV/base_W1_x$k > $EV/base_W1_x$k.log 2>&1" >> "$JOBS"
    done < <(chunks "$SEEDS_EXTRA")
    run_jobs base_extra "$JOBS"
}
step "5/7 fine-tune F and F0 (the same lr $LR, $STEPS_N steps, seed 1000), both on the one GPU at the same time (canary gate C showed VRAM 8-10 GB each)"
nvidia-smi --query-gpu=name,memory.total --format=csv
TRW=$(( TRW > 6 ? 6 : TRW ))         # two trainings at once: 6 data-loader workers each (RAM limit of the pod)
PIDS=""
for b in F F0; do
    if ! is_done "train_$b"; then
        ( while sleep 20; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader >> "$OUT/vram_samples_$b.txt"; done ) & SMP=$!
        ( train_one "$b" "$LR" "$STEPS_N" "$OUT/train/$b" "--save-every 2000" > "$OUT/train_$b.log" 2>&1 && touch "$GC/train_$b.done"; kill $SMP 2>/dev/null ) &
        PIDS="$PIDS $!"
    fi
done
[ -n "$PIDS" ] && wait $PIDS
for b in F F0; do is_done "train_$b" || echo "TRAIN_BRANCH_FAILED $b"; done
upload || true
eval_model F;  upload || true
eval_model F0; upload || true
eval_base_extra
step "7/7 upload"; upload || echo "upload failed"
echo "GATE_F_DONE"
