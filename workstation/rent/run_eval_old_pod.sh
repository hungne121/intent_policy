#!/usr/bin/env bash
# 13/12/2026 (28/QĐ-KT sửa đổi 13): old main-table 60k checkpoints (R-ACT, A-ACT, IA-ACT_a0; train_set_full) evaluated on the
# std-1213 look seeds 300860-300879, N1 9 tasks, current eval rules. Checkpoints in /workspace/old60k/<name>/pretrained_model.
# Results /workspace/ev/look_old_<tag>_60000/n1_<task>; flag /workspace/EVAL_DONE; packed /workspace/old60k_ev.tgz.
set -uo pipefail
cd "$(dirname "$0")/../.."
exec >>/workspace/eval.log 2>&1
export INTENT_PYTHON=/workspace/venv/bin/python MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
NC=$(getconf _NPROCESSORS_ONLN); CQ=$(awk '{if ($1 != "max") print int($1 / $2)}' /sys/fs/cgroup/cpu.max 2>/dev/null); [ -n "$CQ" ] && [ "$CQ" -gt 0 ] && [ "$CQ" -lt "$NC" ] && NC=$CQ
P=${P:-$(( (NC - 2) * 10 / 13 ))}; [ "$P" -lt 1 ] && P=1
echo "[$(date '+%F %T')] start P=$P vCPU $NC"
bash workstation/rent/setup_train_env.sh; tail -n 1 /workspace/env.log | grep -q ENV_OK || { echo ENV_FAILED; touch /workspace/EVAL_DONE; exit 2; }
python3 -m pip install -q --break-system-packages kaggle
for m in R-ACT A-ACT IA-ACT_a0; do [ -f /workspace/old60k/$m/pretrained_model/model.safetensors ] && continue; mkdir -p /workspace/old60k/$m/pretrained_model
  for f in config.json model.safetensors policy_preprocessor.json policy_postprocessor.json policy_preprocessor_step_3_normalizer_processor.safetensors policy_postprocessor_step_0_unnormalizer_processor.safetensors run_meta.json; do
    curl -sfL -H "Authorization: Bearer $(cat /root/.kaggle/access_token)" "https://www.kaggle.com/api/v1/datasets/download/ddhung884/hrc-ds10-main-ckpts?fileName=$m/checkpoints/060000/pretrained_model/$f" -o /workspace/old60k/$m/pretrained_model/$f || echo "MISSING $m $f"; done; done
ls -la /workspace/old60k/*/pretrained_model | head -40
S=$(seq -s ' ' 300860 300879)
for m in R-ACT:old_ract A-ACT:old_aact IA-ACT_a0:old_base; do for t in I1 I2 I3 C1 C2 C3 W1 W2 W3; do echo "${m%%:*} ${m##*:} $t"; done; done \
  | xargs -P "$P" -L 1 bash -c 'o=/workspace/ev/look_${1}_60000/n1_$2; [ -f $o/summary.json ] && exit 0; mkdir -p $(dirname $o); ./run.sh -m tools.eval_policy --checkpoint /workspace/old60k/$0/pretrained_model --n-action-steps 10 --seeds '"$S"' --tasks $2 --device cuda --out $o > $o.log 2>&1 || echo "EVAL_FAILED $0 $2"'
cd /workspace && tar czf old60k_ev.tgz ev eval.log && touch EVAL_DONE && echo "[$(date '+%F %T')] EVAL_DONE"
