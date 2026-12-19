#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$ROOT/.deps:$ROOT:${PYTHONPATH:-}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export XDG_CACHE_HOME="$ROOT/.cache"
# ROS (python3.10) pytest plugins leak in through PYTHONPATH and break pytest on python3.12.
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir -p "$ROOT/.cache"
cd "$ROOT"
# Python: $INTENT_PYTHON, else the conda env `ur_bullet312` if present, else python3 on PATH.
PY="${INTENT_PYTHON:-}"
if [ -z "$PY" ]; then
  for c in "$HOME/miniforge3/envs/ur_bullet312/bin/python" "$HOME/miniconda3/envs/ur_bullet312/bin/python"; do
    [ -x "$c" ] && PY="$c" && break
  done
fi
exec "${PY:-python3}" "$@"
