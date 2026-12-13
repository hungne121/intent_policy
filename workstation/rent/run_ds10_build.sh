#!/usr/bin/env bash
# 30/11/2026: steps 4-6 of run_ds10_data.sh (after its steps 1-3 ran), with the decision-loss set FIRST so the study can
# start while the 10-task set builds. Log /workspace/ds10_data.log; markers DL_SET_DONE, then DATA_DONE (DATA_FAILED on error).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/ds10_data.log 2>&1
trap 'echo "DATA_FAILED line $LINENO"' ERR
step() { echo; echo "===== [$(date '+%F %T')] $*"; }
export INTENT_PYTHON=/workspace/venv/bin/python
DATA=/workspace/data
step "4 wait for laptop shards (/workspace/LAPTOP_DONE)"
while [ ! -f /workspace/LAPTOP_DONE ]; do sleep 30; done
step "5 one copy per shard name"
"$INTENT_PYTHON" - "$DATA/shards" "$DATA/dups" <<'PY'
import sys, shutil
from pathlib import Path
src, dups = Path(sys.argv[1]), Path(sys.argv[2]); seen = {}; moved = 0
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
PY
SRCS=$(ls -d "$DATA/shards"/*/ | tr '\n' ' ')
step "6a build train_set_dl (I3 C4 W3)"
[ -f "$DATA/train_set_dl/manifest.jsonl" ] || ./run.sh -m tools.build_train_set --src $SRCS --out "$DATA/train_set_dl" --tasks I3 C4 W3
echo DL_SET_DONE
step "6b build train_set_full (10 tasks)"
[ -f "$DATA/train_set_full/manifest.jsonl" ] || ./run.sh -m tools.build_train_set --src $SRCS --out "$DATA/train_set_full"
for s in dl full; do
    ./run.sh -m tools.check_train_data --root "$DATA/train_set_$s" --out "$DATA/check_$s" > "$DATA/check_$s.log" 2>&1 || echo "check $s failed (see $DATA/check_$s.log)"
done
echo DATA_DONE
