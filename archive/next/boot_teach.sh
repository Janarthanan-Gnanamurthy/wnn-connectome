#!/usr/bin/env bash
# Local bootstrap of a fresh Lium pod for ROUND 5 (pod_teach.sh). Run from Git bash on the laptop:
#   bash next/boot_teach.sh <ssh port> <host> ["<gpu ids>"]        e.g. bash next/boot_teach.sh 40310 216.81.245.140 "0 1"
# 1. probes the pod, 2. starts the dataset download detached (/root/dl.log -> DL_DONE), 3. pip installs,
# 4. uploads next/*.py *.sh folds/ + the 4 causal-teacher checkpoints (metadata + epoch005.pt, ~22 MB),
# 5. copies the causal labels from the /mnt volume when present and identical to the laptop's (else the chain
#    rebuilds them on the pod, ~10 min of GPU), 6. launches pod_teach.sh detached and checks it is running,
# 7. writes runs/pod_teach_<date>/watch.sh (the local watcher with this pod's address baked in).
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}; GPUS=${3:-"0"}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_teach_${PORT}
rm -f "$KH"
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
cd "$N" || exit 1
CAUSAL="runs/T0_trainonly_s42_20261026_193451 runs/T0_trainonly_s43_20261026_225336 runs/Tms_trainonly_s11_20261026_231736 runs/Traw_trainonly_s12_20261026_234932"

echo "== probe"
$SSH 'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; echo "cpus $(nproc)"; free -g | sed -n 2p; df -h /root | tail -1; df -hT | grep -E "s3fs|fuse" || echo "(no volume mounted)"; python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"' 2>&1 | grep -v "^Warning"

echo "== dataset download (detached)"
$SSH "mkdir -p $P/labels $P/runs; cat > /root/dl.sh <<'EOF'
#!/usr/bin/env bash
cd /root
if [ -f /root/wnn_connectome_starterpack/datasets/valid.parquet ]; then echo \"[\$(date +%T)] dataset already present\" >> /root/dl.log; echo \"[\$(date +%T)] DL_DONE\" >> /root/dl.log; exit 0; fi
echo \"[\$(date +%T)] DL_START\" >> /root/dl.log
curl -sL https://files.wundernn.io/wnn_connectome_starterpack.tar.gz | tar -xz --no-same-owner 2>/dev/null
echo \"[\$(date +%T)] tar exit=\$?\" >> /root/dl.log
ls -la /root/wnn_connectome_starterpack/datasets >> /root/dl.log 2>&1
echo \"[\$(date +%T)] DL_DONE\" >> /root/dl.log
EOF
chmod +x /root/dl.sh; echo dl.sh-written"
$SSH "nohup setsid bash /root/dl.sh < /dev/null > /root/dl.out 2>&1 &"
sleep 3
$SSH "pgrep -f dl.sh > /dev/null && echo download-running || cat /root/dl.log"

echo "== installs"
$SSH 'pip install -q pyarrow psutil 2>&1 | grep -v -i warning | tail -1; python3 -c "import pyarrow, psutil, torch, numpy; print(\"pyarrow\", pyarrow.__version__, \"numpy\", numpy.__version__)"'

echo "== upload code + causal-teacher checkpoints"
s=$(date +%s)
files=""
for d in $CAUSAL; do files="$files $d/config.json $d/split.json $d/summary.json $d/metrics.jsonl $d/checkpoints/epoch005.pt"; done
tar cf - *.py *.sh folds/ $files | $SSH "tar xf - --no-same-owner -C $P && ls $P/*.py | wc -l && ls $P/runs"
echo "upload $(( $(date +%s) - s )) s"

echo "== causal labels"
if $SSH 'test -f /mnt/connectome/labels/trainC_causal_mean.npy'; then
  lm=$(md5sum labels/trainC_causal_mean.npy | awk '{print $1}')
  $SSH "cp /mnt/connectome/labels/trainC_causal_mean.npy /mnt/connectome/labels/trainC_causal_mean.json $P/labels/ 2>/dev/null; cp /mnt/connectome/labels/trainC_manifest.json /mnt/connectome/labels/trainC_done.npy $P/labels/ 2>/dev/null; true"
  pm=$($SSH "md5sum $P/labels/trainC_causal_mean.npy" | awk '{print $1}')
  if [ "$lm" = "$pm" ]; then $SSH "touch $P/labels/TRAINC.READY"; echo "causal labels copied from the volume (md5 $pm)";
  else $SSH "rm -f $P/labels/trainC_*"; echo "volume labels differ from the laptop's -> the chain rebuilds them"; fi
else
  echo "no volume labels -> the chain rebuilds them on the pod"
fi

echo "== launch pod_teach.sh (GPUS=$GPUS)"
# ';' not '&&': with '&&' the trailing '&' backgrounds the whole list, whose subshell keeps the ssh channel open
# until the chain ends (lesson of 2026-10-29, repeated 2026-11-04)
$SSH "cd $P; chmod +x *.sh; GPUS='$GPUS' nohup setsid bash pod_teach.sh < /dev/null > runs/pod_teach.out 2>&1 &"
sleep 5
$SSH "pgrep -f pod_teach.sh > /dev/null && echo chain-running; cat $P/runs/teach_chain.log 2>/dev/null; tail -2 /root/dl.log 2>/dev/null"

D=$N/runs/pod_teach_$(date +%Y%m%d)
mkdir -p "$D"
cat > "$D/watch.sh" <<EOF
#!/usr/bin/env bash
# local watcher for this pod (written by boot_teach.sh); start detached from PowerShell:
#   Start-Process -WindowStyle Hidden "C:\\Program Files\\Git\\bin\\bash.exe" -ArgumentList "$D/watch.sh"
exec bash $N/pull_teach.sh $PORT $HOST $KH $D >> $D/watch.out 2>&1
EOF
chmod +x "$D/watch.sh"
echo "BOOT_DONE: watcher script $D/watch.sh"
