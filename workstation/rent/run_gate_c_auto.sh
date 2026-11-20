#!/usr/bin/env bash
# 37/QĐ-HL gate C, FULLY AUTONOMOUS pod: env -> data -> train sets E0/E1/E2/E2m -> LR pilot -> 4 fine-tunes of M* 60k (2 at a time) ->
# closed-loop eval (base + 4 branches, 11 conditions, validation seeds) -> upload everything to HF -> exit. When this script ends the
# container ends and the pod is EXITED (compute billing stops); the pod-scoped key cannot delete a pod (17/11), so deletion is done later.
# Whatever happens (error, SIGTERM, T_MAX_S wall-clock cap) the EXIT trap uploads what exists and the script ends: the pod never idles.
# Needs env HF_TOKEN (read + write, private repos). Package unpacked in /workspace/hrc (workstation/rent/gate_c_start.sh does that).
#   env: LR_LIST="1e-4 3e-5 1e-5"  PILOT_STEPS=1500  T_MAX_S=22000  SEEDS="300820 ... 300859"  NW=<eval workers>  TAG=<date>
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$PWD"; TAG="${TAG:-$(date +%F_%H%M)}"; LOG="$ROOT/run_gate_c.log"
T_MAX_S="${T_MAX_S:-22000}"
HF_CKPT_REPO="${HF_CKPT_REPO:-Hungdd88/hrc-train-20261118}"; HF_DATA_REPO="${HF_DATA_REPO:-Hungdd88/hrc-collect-20261118}"
OUT="$ROOT/outputs/gate_c_$TAG"; mkdir -p "$OUT"; GC=/workspace/gc; mkdir -p "$GC" /workspace/data
step() { echo; echo "===== [$(date '+%F %T')] $*"; }
if [ -z "${GC_INNER:-}" ]; then                       # outer shell: hard wall-clock cap, then the final upload no matter what
    export GC_INNER=1
    timeout -k 120 "$T_MAX_S" bash "$0" "$@" >>"$LOG" 2>&1; rc=$?
    echo "$(date '+%F %T') INNER_EXIT rc=$rc (124 = T_MAX_S cap)" >>"$LOG"
    pkill -P $$ 2>/dev/null; sleep 5
    bash "$0" --final-upload >>"$LOG" 2>&1
    echo "$(date '+%F %T') GATE_C_FINISHED rc=$rc" >>"$LOG"
    exit "$rc"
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
api.upload_folder(folder_path=str(out), repo_id=repo, repo_type='model', path_in_repo=f'gate_c_{tag}', ignore_patterns=ign,
                  commit_message=f'gate C {tag} progress')
for extra in ('run_gate_c.log',):
    p = Path('/workspace/hrc') / extra
    if p.exists():
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f'gate_c_{tag}/{extra}', repo_id=repo, repo_type='model')
print('uploaded')
PY
}
if [ "${1:-}" = "--final-upload" ]; then
    export INTENT_PYTHON="$VENV/bin/python"; [ -x "$INTENT_PYTHON" ] || export INTENT_PYTHON=python3
    step "final upload"; upload || echo "final upload failed"; exit 0
fi
trap 'echo "GATE_C_INNER_ERROR line $LINENO"' ERR
done_stage() { touch "$GC/$1.done"; }; is_done() { [ -f "$GC/$1.done" ]; }

step "1/7 env (training recipe of run_eval_full.sh)"; nvidia-smi --query-gpu=name,memory.total --format=csv
CPUS=$(python3 -c "import os; q=open('/sys/fs/cgroup/cpu.max').read().split() if os.path.exists('/sys/fs/cgroup/cpu.max') else ['max']; print(int(int(q[0])/int(q[1])) if q[0]!='max' else os.cpu_count())")
NW="${NW:-$(( CPUS / 2 > 18 ? 18 : CPUS / 2 ))}"; [ "$NW" -ge 2 ] || NW=2; TRW=$(( CPUS / 4 > 8 ? 8 : CPUS / 4 )); [ "$TRW" -ge 2 ] || TRW=2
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
tok = os.environ['HF_TOKEN']
D = Path('/workspace/data')
snapshot_download('Hungdd88/hrc-collect-20261118', repo_type='dataset', allow_patterns=['train_sets/train_set_w2fixed/*', 'corrective_1120/*'],
                  local_dir=str(D / 'dl'), token=tok, max_workers=8)
if not (D / 'train_set_w2fixed').exists():
    shutil.move(str(D / 'dl/train_sets/train_set_w2fixed'), str(D / 'train_set_w2fixed'))
if not (D / 'corrective').exists():
    shutil.move(str(D / 'dl/corrective_1120'), str(D / 'corrective'))
snapshot_download('Hungdd88/hrc-train-20261118', repo_type='model', allow_patterns=['2026-11-19_mstar/M-star/checkpoints/last/*'],
                  local_dir='/workspace/ckpt', token=tok, max_workers=8)
print('data ready')
PY
    done_stage data
fi
MS=/workspace/ckpt/2026-11-19_mstar/M-star/checkpoints/last/pretrained_model
TS=/workspace/data/train_set_w2fixed; CORR=/workspace/data/corrective
STEP0=$(grep -o '"step": [0-9]*' "$MS/run_meta.json" | head -1 | grep -o '[0-9]*$'); echo "checkpoint step $STEP0"
[ "$STEP0" = 60000 ] || { echo "checkpoint is not step 60000"; exit 13; }
[ -f "$TS/build_report.json" ] || echo '{}' > "$TS/build_report.json"

step "3/7 train sets E0 E1 E2 E2m"
SETS=/workspace/data/e_sets
if ! is_done sets; then
    rm -rf "$SETS"
    ./run.sh -m tools.build_e_sets --orig "$TS" --corr-root "$CORR" --clean "$CORR/MANIFEST_CLEAN.jsonl" --out "$SETS" || exit 14
    cp "$SETS/E_SETS_REPORT.json" "$OUT/"; for b in E0 E1 E2 E2m; do mkdir -p "$OUT/sets/$b"; cp "$SETS/$b/branch_report.json" "$OUT/sets/$b/"; done
    done_stage sets
fi
train_one() {  # $1 branch  $2 lr  $3 steps  $4 outdir  $5 extra args
    ./run.sh -m tools.train_policy --policy-config configs/policy/m_star.yaml --train-config configs/policy/train_finetune_e.yaml \
        --train-set "$SETS/$1" --output-dir "$4" --init-from "$MS" --lr "$2" --steps "$3" --num-workers "$TRW" --video-backend "$VB" ${5:-}
}
step "4/7 LR pilot on E2 data (rule fixed before the run: largest LR whose val L1 stays <= 1.05 x the checkpoint's val L1)"
LR_LIST="${LR_LIST:-1e-4 3e-5 1e-5}"; PILOT_STEPS="${PILOT_STEPS:-1500}"
if ! is_done pilot; then
    for lr in $LR_LIST; do
        d="$OUT/pilot/lr_$lr"; mkdir -p "$d"
        ( train_one E2 "$lr" "$PILOT_STEPS" "$d" "--val-every $PILOT_STEPS --save-every $PILOT_STEPS" > "$d/train.log" 2>&1 ) &
    done
    wait
    done_stage pilot
fi
LR=$("$INTENT_PYTHON" - "$OUT/pilot" "$LR_LIST" <<'PY'
import json, sys
from pathlib import Path
base = 0.0575      # val L1 of M* 60k at step 60000 (outputs/train_mstar_final/logs/val_log.jsonl), whole val split
res = {}
for lr in sys.argv[2].split():
    f = Path(sys.argv[1]) / f'lr_{lr}' / 'val_log.jsonl'
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    if rows: res[lr] = rows[-1]['val_l1']
ok = [lr for lr, v in res.items() if v <= 1.05 * base]
pick = max(ok, key=float) if ok else min(res, key=float)
Path(sys.argv[1], 'choice.json').write_text(json.dumps(dict(val_l1=res, baseline_val_l1=base, tolerance=1.05, chosen=pick, rule='largest lr with val_l1 <= 1.05 x baseline, else the smallest lr')))
print(pick)
PY
)
echo "chosen LR $LR"; [ -n "$LR" ] || exit 15; upload || true

step "5/7 fine-tunes: E0 + E1 together, then E2 + E2m together (10000 steps each, lr $LR)"
for pair in "E0 E1" "E2 E2m"; do
    for b in $pair; do
        if ! is_done "train_$b"; then
            ( train_one "$b" "$LR" 10000 "$OUT/train/$b" "--save-every 2000" > "$OUT/train_$b.log" 2>&1 && touch "$GC/train_$b.done" ) &
        fi
    done
    wait
    for b in $pair; do is_done "train_$b" || echo "TRAIN_BRANCH_FAILED $b"; done
    upload || true
done

step "6/7 closed-loop evaluation: base M* 60k + E0 E1 E2 E2m, 11 conditions, seeds $SEEDS"
SEEDS="${SEEDS:-$(seq -s ' ' 300820 300859)}"; EV="$OUT/eval"; mkdir -p "$EV"; JOBS=/tmp/jobs_gc.txt; : > "$JOBS"
for M in base E0 E1 E2 E2m; do
    ck="$MS"; [ "$M" != base ] && ck="$OUT/train/$M/checkpoints/last/pretrained_model"
    [ -d "$ck" ] || { echo "no checkpoint for $M, skipped"; continue; }
    E="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./run.sh -m tools.eval_policy --checkpoint $ck --n-action-steps 10 --seeds $SEEDS"
    for T in C1 C2 C3 I1 I2 W2; do echo "$E --tasks $T --out $EV/${M}_$T > $EV/${M}_$T.log 2>&1" >> "$JOBS"; done
    echo "$E --tasks I3 --out $EV/${M}_I3 > $EV/${M}_I3.log 2>&1" >> "$JOBS"
    echo "$E --tasks W1 --variants nominal linger_in_tray --out $EV/${M}_W1 > $EV/${M}_W1.log 2>&1" >> "$JOBS"
    echo "$E --group N6 --tasks I3 --variants switch_before_commit switch_after_commit --out $EV/${M}_I3_N6 > $EV/${M}_I3_N6.log 2>&1" >> "$JOBS"
done
wc -l "$JOBS"; xargs -P "$NW" -I{} bash -c '{}' < "$JOBS"
echo "episodes written: $(cat "$EV"/*/*/episodes.jsonl 2>/dev/null | wc -l)"
step "7/7 upload"; upload || echo "upload failed"
echo "GATE_C_DONE"
