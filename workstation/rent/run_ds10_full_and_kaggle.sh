#!/usr/bin/env bash
# 01/12/2026: Build hrc-ds-1.0 train_set_full (10 tasks, incl. HF + laptop + Kaggle k4-k6 + W2 val)
# with tight disk hygiene (80 GB /workspace) and archive train_set_full.tar to private Kaggle dataset
# ddhung884/hrc-ds10-train-set-full so every future pod downloads it in ~2 min ($0/month).
#
# Run on pod inside /workspace/hrc (with /root/.hf_token and /root/.kaggle/access_token present):
#   nohup bash workstation/rent/run_ds10_full_and_kaggle.sh > /workspace/ds10_full.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/ds10_full.log 2>&1
trap 'echo "[$(date "+%F %T")] DATA_FAILED line $LINENO"' ERR
step() { echo; echo "===== [$(date '+%F %T')] $*"; df -h /workspace / | tail -2; }

HF_REPO=Hungdd88/hrc-collect-20261118
NEW="shards_ds10a shards_ds10b shards_ds10c shards_ds10e shards_w3a"
OLDW="shards_tu shards_tu2 shards_w2val_repair"
DATA=/workspace/data
VENV=/workspace/venv
mkdir -p "$DATA/hf" "$DATA/shards" "$DATA/dups" "$DATA/kaggle_tmp"

step "1 env (torch cu128 + lerobot + mujoco + torchcodec + kaggle)"
apt-get update -qq && apt-get install -y -qq ffmpeg libegl1 libgl1 libopengl0 >/dev/null
python3 -m pip install -q --break-system-packages uv
[ -x "$VENV/bin/python" ] || python3 -m uv venv -q -p 3.12 "$VENV"
grep -v -E '^(lerobot|cuda-bindings|cuda-pathfinder|cuda-toolkit|nvidia-|triton)' workstation/env/ur_bullet312.txt > /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --torch-backend cu128 -r /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@64b23178d5348609c266250d3e1f511eba4c33ff"
python3 -m uv pip install -q -p "$VENV/bin/python" mujoco==3.3.7 kaggle
python3 -m uv pip install -q -p "$VENV/bin/python" --reinstall --no-deps --index-url https://pypi.org/simple torchcodec==0.11.1
export INTENT_PYTHON="$VENV/bin/python"
"$INTENT_PYTHON" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
echo ENV_OK

step "2 Kaggle k4-k6 direct download (pod 1Gbps)"
for k in k4 k5 k6; do
  if [ -f "$DATA/shards/.done_kaggle_$k" ]; then
    echo "kaggle_$k already extracted"
    continue
  fi
  rm -rf "$DATA/kaggle_tmp/$k" && mkdir -p "$DATA/kaggle_tmp/$k" "$DATA/shards/kaggle_$k"
  "$VENV/bin/kaggle" kernels output "ddhung884/intent-hrc-collect-$k" -p "$DATA/kaggle_tmp/$k"
  tar xf "$DATA/kaggle_tmp/$k/collect_intent-hrc-collect-$k.tar" -C "$DATA/shards/kaggle_$k"
  rm -rf "$DATA/kaggle_tmp/$k"
  touch "$DATA/shards/.done_kaggle_$k"
  echo "kaggle_$k: $(ls -d "$DATA/shards/kaggle_$k"/*/ 2>/dev/null | wc -l) roots"
done

step "3 HF shards (prefix-by-prefix, delete tar right after extract)"
for pf in $NEW $OLDW; do
  if [ -f "$DATA/shards/.done_$pf" ]; then
    echo "$pf already extracted"
    continue
  fi
  for try in $(seq 1 30); do
    HF_TOKEN="$(cat /root/.hf_token)" "$INTENT_PYTHON" - "$HF_REPO" "$pf" "$DATA/hf" <<'EOF' && break
import os, sys
from huggingface_hub import snapshot_download
repo, pf, out = sys.argv[1:4]
snapshot_download(repo_id=repo, repo_type='dataset', allow_patterns=[f'{pf}/*.tar'], local_dir=out,
                  token=os.environ['HF_TOKEN'], max_workers=4)
EOF
    echo "HF $pf try $try failed, waiting 300 s"; sleep 300
  done
  mkdir -p "$DATA/shards/$pf"
  for t in "$DATA/hf/$pf"/*.tar; do
    [ -f "$t" ] || continue
    tar xf "$t" -C "$DATA/shards/$pf"
    rm -f "$t"
  done
  rm -rf "$DATA/hf/$pf"
  touch "$DATA/shards/.done_$pf"
  echo "$pf: $(ls -d "$DATA/shards/$pf"/*/ 2>/dev/null | wc -l) roots"
done
rm -rf "$DATA/hf"

step "4 filter W1/W2 (QD-DL-88)"
for pf in $OLDW; do
  for d in "$DATA/shards/$pf"/*/; do
    [ -d "$d" ] || continue
    case "$(basename "$d")" in
      *_W1_*|*_W2_*|w2_val*) ;;
      *) rm -rf "$d" ;;
    esac
  done
done
for d in "$DATA/shards/shards_ds10e"/*_W1_*/ "$DATA/shards/shards_ds10e"/*_W2_*/; do
  [ -d "$d" ] && rm -rf "$d"
done
echo "filtered"

step "5 wait for laptop shards (/workspace/LAPTOP_DONE)"
while [ ! -f /workspace/LAPTOP_DONE ]; do sleep 20; done
ls -d "$DATA/shards"/laptop_*/ | while read d; do echo "$d $(ls -d "$d"*/ 2>/dev/null | wc -l) roots"; done

step "6 one copy per shard name (laptop -> HF -> kaggle)"
"$INTENT_PYTHON" - "$DATA/shards" <<'EOF'
import sys, shutil
from pathlib import Path
src = Path(sys.argv[1])
seen = {}
removed = 0
order = (
    sorted(src.glob('laptop_*'))
    + [src / p for p in ('shards_ds10a', 'shards_ds10b', 'shards_ds10c', 'shards_ds10e', 'shards_w3a',
                         'shards_tu', 'shards_tu2', 'shards_w2val_repair')]
    + sorted(src.glob('kaggle_*'))
)
for folder in order:
    if not folder.exists():
        continue
    for r in sorted(folder.glob('*/')):
        if not (r / 'DONE').exists():
            continue
        if r.name in seen:
            shutil.rmtree(r)
            removed += 1
        else:
            seen[r.name] = folder.name
print('unique roots', len(seen), 'duplicates removed', removed)
EOF

step "7 build train_set_full (10 tasks)"
SRCS=$(ls -d "$DATA/shards"/*/ | tr '\n' ' ')
if [ ! -f "$DATA/train_set_full/manifest.jsonl" ]; then
  ./run.sh -m tools.build_train_set --src $SRCS --out "$DATA/train_set_full"
fi
./run.sh -m tools.check_train_data --root "$DATA/train_set_full" --out "$DATA/check_full" > "$DATA/check_full.json" 2>&1 || true
"$INTENT_PYTHON" -c "
import json
r = json.load(open('$DATA/train_set_full/build_report.json'))
print('build_report keys:', list(r.keys()))
for k in list(r.keys())[:6]:
    print(' ', k, ':', r[k])
"

step "8 archive train_set_full.tar to Kaggle Private Dataset (ddhung884/hrc-ds10-train-set-full)"
STAGE=/workspace/kaggle_ds_stage
rm -rf "$STAGE" && mkdir -p "$STAGE"
tar cf "$STAGE/train_set_full.tar" -C "$DATA" train_set_full
ls -lh "$STAGE/train_set_full.tar"
cat > "$STAGE/dataset-metadata.json" <<'EOF'
{
  "title": "hrc-ds10-train-set-full",
  "id": "ddhung884/hrc-ds10-train-set-full",
  "licenses": [{"name": "other"}]
}
EOF
"$VENV/bin/kaggle" datasets create -p "$STAGE" || "$VENV/bin/kaggle" datasets version -p "$STAGE" -m "update train_set_full $(date '+%F %T')"
echo "[$(date '+%F %T')] KAGGLE_ARCHIVED"
rm -rf "$STAGE"
echo "[$(date '+%F %T')] DATA_AND_ARCHIVE_DONE"
