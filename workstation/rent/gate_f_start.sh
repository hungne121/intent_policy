#!/usr/bin/env bash
# Container start command of the gate-F pod (39/40/QĐ-HL). Pod env: HF_TOKEN, HF_TOKEN_DATA (RunPod secrets), TAG, T_MAX_S, LR.
set +x
mkdir -p /workspace/hrc && cd /workspace
python3 -m pip install -q --break-system-packages huggingface_hub
python3 - <<'PY'
import os, subprocess
from huggingface_hub import hf_hub_download
p = hf_hub_download('Hungdd88/hrc-train-20261118', 'gate_c_pkg/hrc_gate_c_pkg.tar.gz', repo_type='model', token=os.environ['HF_TOKEN'], local_dir='/workspace/dl')
subprocess.run(['tar', 'xzf', p, '-C', '/workspace/hrc'], check=True)
PY
cd /workspace/hrc && bash workstation/rent/run_gate_f_auto.sh
echo "gate_f_start: runner returned $?"
