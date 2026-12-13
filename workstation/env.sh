# Sourced by workstation/rent/*.sh: conda env, private Hugging Face repo, rendering.
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniforge3")"
export INTENT_PYTHON="${INTENT_PYTHON:-$CONDA_BASE/envs/ur_bullet312/bin/python}"     # run.sh
export HF_REPO="${HF_REPO:-Hungdd88/intent-policy}"        # private dataset repo: inputs/, runs/
export MUJOCO_GL=egl
log() { echo "[$(date '+%F %T')] $*"; }
