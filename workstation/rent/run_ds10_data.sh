#!/usr/bin/env bash
# 30/11/2026 (QD-DL-88, nhat_ky_trao_doi.tex): hrc-ds-1.0 train sets on a pod.
#   bash workstation/rent/run_ds10_data.sh        (in the unpacked code folder /workspace/hrc; /root/.hf_token present)
# Steps: env (the run_train_m0m1.sh recipe) -> HF shards, each prefix extracted into its OWN folder (old and new W1 shards
# share names) -> filter (W1/W2 only from the hrc-ds-0.5 top-ups shards_tu*, no W1/W2 from ds10e, QD-DL-88) -> laptop shards
# (scp'd to $DATA/shards/laptop_<A1|A2|A3|L5>) -> one copy per shard name (duplicates moved to $DATA/dups) -> two builds:
# $DATA/train_set_full (10 tasks) and $DATA/train_set_dl (I3 C4 W3, decision-loss study) -> data check.
# Log: /workspace/ds10_data.log; last line DATA_DONE (DATA_FAILED line <n> on an error).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/ds10_data.log 2>&1
trap 'echo "DATA_FAILED line $LINENO"' ERR
step() { echo; echo "===== [$(date '+%F %T')] $*"; }
HF_REPO=Hungdd88/hrc-collect-20261118
NEW="shards_ds10a shards_ds10b shards_ds10c shards_ds10e shards_w3a"
OLDW="shards_tu shards_tu2 shards_w2val_repair"
DATA=/workspace/data; VENV=/workspace/venv; mkdir -p "$DATA/hf" "$DATA/shards" "$DATA/dups"

step "1 env"
apt-get update -qq && apt-get install -y -qq ffmpeg libegl1 libgl1 libopengl0 >/dev/null
python3 -m pip install -q --break-system-packages uv
[ -x "$VENV/bin/python" ] || python3 -m uv venv -q -p 3.12 "$VENV"
grep -v -E '^(lerobot|cuda-bindings|cuda-pathfinder|cuda-toolkit|nvidia-|triton)' workstation/env/ur_bullet312.txt > /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --torch-backend cu128 -r /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@64b23178d5348609c266250d3e1f511eba4c33ff"
python3 -m uv pip install -q -p "$VENV/bin/python" mujoco==3.3.7
python3 -m uv pip install -q -p "$VENV/bin/python" --reinstall --no-deps --index-url https://pypi.org/simple torchcodec==0.11.1
export INTENT_PYTHON="$VENV/bin/python"
"$INTENT_PYTHON" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
echo ENV_OK

step "2 HF shards"
# 30/11: HF answers 429 (1000 requests / 5 min) -> 4 workers, wait 5 min and resume (downloaded files are kept)
for try in $(seq 1 30); do
HF_TOKEN="$(cat /root/.hf_token)" "$INTENT_PYTHON" - "$HF_REPO" "$NEW $OLDW" "$DATA/hf" <<'EOF' && break
import os, sys
from huggingface_hub import snapshot_download
repo, prefix, out = sys.argv[1:4]
snapshot_download(repo_id=repo, repo_type='dataset', allow_patterns=[f'{x}/*.tar' for x in prefix.split()], local_dir=out,
                  token=os.environ['HF_TOKEN'], max_workers=4)
EOF
echo "HF try $try failed, waiting 300 s"; sleep 300
done
for pf in $NEW $OLDW; do
    mkdir -p "$DATA/shards/$pf"
    for t in "$DATA/hf/$pf"/*.tar; do tar xf "$t" -C "$DATA/shards/$pf"; done
    echo "$pf: $(ls -d "$DATA/shards/$pf"/*/ 2>/dev/null | wc -l) roots"
done

step "3 filter (QD-DL-88)"
for pf in $OLDW; do for d in "$DATA/shards/$pf"/*/; do case "$(basename "$d")" in *_W1_*|*_W2_*|w2_val*) ;;   # 30/11: w2_val_repair = the W2 val episodes of train_set_w2fixed
 *) mv "$d" "$DATA/dups/${pf}__$(basename "$d")";; esac; done; done
for d in "$DATA/shards/shards_ds10e"/*_W1_*/ "$DATA/shards/shards_ds10e"/*_W2_*/; do [ -d "$d" ] && mv "$d" "$DATA/dups/ds10e__$(basename "$d")"; done
echo "filtered"

step "4 wait for laptop shards (/workspace/LAPTOP_DONE)"
while [ ! -f /workspace/LAPTOP_DONE ]; do sleep 30; done
ls -d "$DATA/shards"/laptop_*/ | while read d; do echo "$d $(ls -d "$d"*/ | wc -l) roots"; done

step "5 one copy per shard name"
"$INTENT_PYTHON" - "$DATA/shards" "$DATA/dups" <<'EOF'
import sys, shutil
from pathlib import Path
src, dups = Path(sys.argv[1]), Path(sys.argv[2]); seen = {}; moved = 0
# laptop first (complete local copies), then the pod prefixes in collection order
order = sorted(src.glob('laptop_*')) + [src / p for p in ('shards_ds10a', 'shards_ds10b', 'shards_ds10c', 'shards_ds10e', 'shards_w3a',
                                                          'shards_tu', 'shards_tu2', 'shards_w2val_repair')]
for folder in order:
    for r in sorted(folder.glob('*/')) if folder.exists() else []:
        if not (r / 'DONE').exists(): continue
        if r.name in seen:
            shutil.move(str(r), str(dups / f'{folder.name}__{r.name}')); moved += 1
        else:
            seen[r.name] = folder.name
print('unique roots', len(seen), 'duplicates moved', moved)
EOF

step "6 build train sets"
SRCS=$(ls -d "$DATA/shards"/*/ | tr '\n' ' ')
[ -f "$DATA/train_set_full/manifest.jsonl" ] || ./run.sh -m tools.build_train_set --src $SRCS --out "$DATA/train_set_full"
[ -f "$DATA/train_set_dl/manifest.jsonl" ] || ./run.sh -m tools.build_train_set --src $SRCS --out "$DATA/train_set_dl" --tasks I3 C4 W3
for s in full dl; do
    ./run.sh -m tools.check_train_data --root "$DATA/train_set_$s" --out "$DATA/check_$s" > "$DATA/check_$s.json" 2>&1 || true
    echo "$s: $(python3 -c "import json;r=json.load(open('$DATA/train_set_$s/build_report.json'));print({k:r[k] for k in list(r)[:3]})" 2>/dev/null)"
done
echo DATA_DONE
