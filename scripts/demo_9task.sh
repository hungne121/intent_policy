#!/usr/bin/env bash
# Demo 9 nhiệm vụ (14/12/2026): IA-ACT R3A, seed đã kiểm là thành công, hạng A (docs/HUONG_DAN_KIEM_TRA.md).
#   bash scripts/demo_9task.sh            # chạy lần lượt cả 9, tự bắt đầu sau 2 s, tự đóng sau 3 s
#   bash scripts/demo_9task.sh C2         # chỉ một task, bấm SPACE để bắt đầu
# Thêm DEVICE=cuda nếu CUDA chạy được (kết quả từng seed đã kiểm trên CPU).
cd "$(dirname "$0")/.."
declare -A SEED=([I1]=300900 [I2]=300900 [I3]=300900 [C1]=300900 [C2]=300901 [C3]=300900 [W1]=300900 [W2]=300900 [W3]=300903)
DEV=${DEVICE:-cpu}
if [ -n "${1:-}" ]; then
  ./run.sh -m tools.demo_live --task "$1" --seed "${SEED[$1]}" --device "$DEV"
else
  for t in I1 I2 I3 C1 C2 C3 W1 W2 W3; do
    ./run.sh -m tools.demo_live --task $t --seed ${SEED[$t]} --device "$DEV" --autostart
  done
fi
