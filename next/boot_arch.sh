#!/usr/bin/env bash
# Local bootstrap of a fresh Lium pod for ROUND 3 (pod_arch.sh). Run from Git bash on the laptop:
#   bash next/boot_arch.sh <ssh port> <host> [LANES]
# 1. probes the pod (GPU, RAM, /mnt volume), 2. starts the dataset download detached (/root/dl.log -> DL_DONE),
# 3. installs pyarrow/psutil, 4. uploads next/*.py *.sh folds/, 5. labels from the volume if mounted, else uploaded,
# 6. launches pod_arch.sh detached, 7. starts the local watcher pull_arch.sh detached (runs/pod_arch_<date>/pull.log).
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}; LANES=${3:-"ctrl tfm mingru hyb"}; GPUS=${4:-"0"}; SCRIPT=${5:-pod_arch.sh}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_arch_${PORT}
rm -f "$KH"
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
cd "$N" || exit 1
echo "== probe"
$SSH 'nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; nproc; free -g | sed -n 2p; df -hT | grep -E "s3fs|fuse" || echo "(no volume mounted)"; ls /mnt/connectome/labels 2>/dev/null | head -5; python3 -c "import torch; print(torch.__version__)"' 2>&1 | grep -v "^Warning"
echo "== dataset download (detached)"
$SSH 'cat > /root/dl.sh <<"EOF"
#!/usr/bin/env bash
cd /root
echo "[$(date +%T)] DL_START" >> /root/dl.log
curl -sL https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz --no-same-owner 2>/dev/null
echo "[$(date +%T)] tar exit=$?" >> /root/dl.log
ls -la /root/wnn_connectome_starterpack/datasets >> /root/dl.log 2>&1
echo "[$(date +%T)] DL_DONE" >> /root/dl.log
EOF
chmod +x /root/dl.sh; mkdir -p /root/wnn_connectome_starterpack/next/labels /root/wnn_connectome_starterpack/next/runs; echo ok'
$SSH 'setsid nohup bash /root/dl.sh < /dev/null > /root/dl.out 2>&1 & disown; echo download-launched' &
sleep 8; kill %1 2>/dev/null
echo "== installs"
$SSH 'pip install -q pyarrow psutil 2>&1 | grep -v -i warning | tail -1; python3 -c "import pyarrow, psutil, torch; print(pyarrow.__version__, torch.__version__)"'
echo "== upload code"
s=$(date +%s)
tar cf - *.py *.sh folds/ | $SSH 'tar xf - --no-same-owner -C /root/wnn_connectome_starterpack/next && ls /root/wnn_connectome_starterpack/next | wc -l'
echo "code upload $(( $(date +%s) - s )) s"
echo "== labels"
if $SSH 'test -f /mnt/connectome/labels/trainC_causal_mean.npy -a -f /mnt/connectome/labels/trainLA_LAe2e_la.npy'; then
  $SSH 'cp /mnt/connectome/labels/trainC_causal_mean.npy /mnt/connectome/labels/trainLA_LAe2e_la.npy /root/wnn_connectome_starterpack/next/labels/ && ls -la /root/wnn_connectome_starterpack/next/labels/'
  echo "labels copied from the volume"
else
  echo "volume labels missing -> uploading 1.6 GB from the laptop (slow)"
  s=$(date +%s)
  tar cf - labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy | $SSH 'tar xf - --no-same-owner -C /root/wnn_connectome_starterpack/next && ls -la /root/wnn_connectome_starterpack/next/labels/'
  echo "label upload $(( $(date +%s) - s )) s"
fi
echo "== md5 of the labels on the pod vs local"
md5sum labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy | awk '{print $1}'
$SSH 'cd /root/wnn_connectome_starterpack/next && md5sum labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy' | awk '{print $1}'
echo "== launch $SCRIPT (LANES=$LANES GPUS=$GPUS)"
$SSH "cd /root/wnn_connectome_starterpack/next && chmod +x *.sh && LANES='$LANES' GPUS='$GPUS' setsid nohup bash $SCRIPT < /dev/null > runs/${SCRIPT%.sh}.out 2>&1 & disown; sleep 1; ps aux | grep -c '[p]od_arch'; cat /root/dl.log 2>/dev/null"
echo "BOOT_DONE (start the local watcher/finisher separately: finish_arch*.sh via Start-Process)"
