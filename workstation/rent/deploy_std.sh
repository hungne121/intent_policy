#!/usr/bin/env bash
# 28/QĐ-KT sửa đổi 10 (13/12/2026): deploy + start run_std_pod.sh on a fresh pod: HOST PORT "ARMS" [PU]
set -uo pipefail
cd "$(dirname "$0")/../.."
H=$1; PORT=$2; ARMS=$3; PU=${4:-}
O="-i $HOME/.ssh/id_runpod -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30"
PKG=$(ls -t outputs/hrc_ds_1_0/rent/hrc_collect_*.tar.gz | head -1); echo "package $PKG"
until ssh $O -p $PORT root@$H true 2>/dev/null; do sleep 10; done
scp $O -P $PORT $PKG root@$H:/root/pkg.tar.gz && ssh $O -p $PORT root@$H "mkdir -p /root/.kaggle" \
  && scp $O -P $PORT $HOME/.kaggle/access_token root@$H:/root/.kaggle/access_token
[ -n "${INIT_CKPT:-}" ] && ssh $O -p $PORT root@$H "mkdir -p /workspace/init" && scp -r $O -P $PORT "$INIT_CKPT" root@$H:/workspace/init/$ARMS
ssh $O -p $PORT root@$H "chmod 600 /root/.kaggle/access_token; mkdir -p /workspace/hrc && tar xzf /root/pkg.tar.gz --no-same-owner -C /workspace/hrc && rm -rf /workspace/hrc/lerobot && cd /workspace/hrc && ARMS='$ARMS' PU='$PU' NW='${NW:-}' PE='${PE:-}' LOOKS='${LOOKS:-20000 40000}' OFFSET='${OFFSET:-0}' setsid nohup bash workstation/rent/run_std_pod.sh > /root/std_launch.log 2>&1 < /dev/null & sleep 5; echo started" 2>&1 | grep -v -i setlocale
echo DEPLOYED $H "$ARMS" $(date +%H:%M)
