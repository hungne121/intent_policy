#!/usr/bin/env bash
# 30/11/2026: training env only (= step 1 of run_ds10_data.sh) for the extra study pods. Log /workspace/env.log, last line ENV_OK.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/env.log 2>&1
VENV=/workspace/venv
apt-get update -qq && apt-get install -y -qq ffmpeg libegl1 libgl1 libopengl0 rsync >/dev/null
python3 -m pip install -q --break-system-packages uv
[ -x "$VENV/bin/python" ] || python3 -m uv venv -q -p 3.12 "$VENV"
grep -v -E '^(lerobot|cuda-bindings|cuda-pathfinder|cuda-toolkit|nvidia-|triton)' workstation/env/ur_bullet312.txt > /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --torch-backend cu128 -r /tmp/req.txt
python3 -m uv pip install -q -p "$VENV/bin/python" --no-deps "lerobot @ git+https://github.com/huggingface/lerobot.git@64b23178d5348609c266250d3e1f511eba4c33ff"
python3 -m uv pip install -q -p "$VENV/bin/python" mujoco==3.3.7
python3 -m uv pip install -q -p "$VENV/bin/python" --reinstall --no-deps --index-url https://pypi.org/simple torchcodec==0.11.1
"$VENV/bin/python" -c "import torch; assert torch.cuda.is_available(); print('torch', torch.__version__, torch.cuda.get_device_name(0))"
echo ENV_OK
