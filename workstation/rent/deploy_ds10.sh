#!/usr/bin/env bash
# 29/11 (QD-DL-83): deploy the newest hrc_collect package to a fresh pod and start a shard list with the gate.
#   bash workstation/rent/deploy_ds10.sh HOST PORT VER LIST P T_MAX_H
set -uo pipefail
cd "$(dirname "$0")/../.."
H=$1; PORT=$2; VER=$3; LIST=$4; PP=$5; TM=$6
O="-i $HOME/.ssh/id_runpod -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -o ServerAliveInterval=30"
PKG=$(ls -t outputs/hrc_ds_1_0/rent/hrc_collect_*.tar.gz | head -1); echo "package $PKG"
until ssh $O -p $PORT root@$H true 2>/dev/null; do sleep 10; done
scp -q $O -P $PORT $PKG root@$H:/root/pkg.tar.gz && scp -q $O -P $PORT $HOME/.cache/huggingface/token root@$H:/root/.hf_token
scp -q $O -P $PORT $LIST root@$H:/root/list_$VER.txt
scp -q $O -P $PORT workstation/rent/pod_cleaner.sh root@$H:/root/cleaner.sh
ssh $O -p $PORT root@$H "chmod 600 /root/.hf_token; mkdir -p /root/hrc /root/hrc_d1 && tar xzf /root/pkg.tar.gz -C /root/hrc && tar xzf /root/pkg.tar.gz -C /root/hrc_d1 && rm -rf /root/hrc_d1/lerobot && cd /root/hrc && bash workstation/rent/setup_collect.sh > /root/setup.log 2>&1; tail -1 /root/setup.log; cd /root/hrc_d1 && EXTRA_ARGS=--gate T_MAX_H=$TM P=$PP VER=$VER LIST=/root/list_$VER.txt bash workstation/rent/launch_d1.sh; (setsid nohup bash /root/cleaner.sh > /root/out/cleaner.log 2>&1 < /dev/null &); sleep 20; echo collects \$(pgrep -fc '[t]ools.collect')" 2>&1 | grep -v -i setlocale
echo "DEPLOYED $H $VER $(date +%H:%M)"
