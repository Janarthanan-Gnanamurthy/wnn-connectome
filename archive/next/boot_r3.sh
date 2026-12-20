#!/usr/bin/env bash
# Local bootstrap of a fresh Lium pod (ROUND 3 originally; CHAIN env selects the pod chain script, default pod_r3.sh). From Git bash on the laptop:
#   bash next/boot_r3.sh <ssh port> <host> [<lium pod name to remove after the pull>]
#   env RUN_HL=0 / RUN_GTA=0 / LANE2=0 are passed to the pod chain.
# 1. probe, 2. dataset download detached (/root/dl.sh -> /root/dl.log DL_DONE), 3. pip installs, 4. code (next/*.py *.sh
# folds/ labels/*_MD5.json), 5. the two LB-best label files (md5-checked), 6. launch pod_r3.sh detached,
# 7. write the local watcher runs/pod_r3_<date>/watch.sh (pull_r3.sh; start it detached from PowerShell).
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}; PODNAME=${3:-}
RUN_HL=${RUN_HL:-1}; RUN_GTA=${RUN_GTA:-1}; LANE2=${LANE2:-1}; CHAIN=${CHAIN:-pod_r3.sh}; PULL=${PULL:-pull_r3.sh}
RUN=${RUN:-pod_r3_$(date +%Y%m%d)}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_r3_${PORT}
rm -f "$KH"
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
cd "$N" || exit 1

echo "== probe"
$SSH 'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; echo "cpus $(nproc)"; free -g | sed -n 2p; df -h /root | tail -1; python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"' 2>&1 | grep -v "^Warning" || { echo "BOOT_FAILED: ssh"; exit 1; }

echo "== dataset download (detached)"
$SSH "mkdir -p $P/labels $P/runs" || exit 1
$SSH "cat > /root/dl.sh" < runs/pod_iswap_20261111/dl.sh
$SSH "chmod +x /root/dl.sh; nohup setsid bash /root/dl.sh < /dev/null > /root/dl.out 2>&1 &"
sleep 3
$SSH "pgrep -f dl.sh > /dev/null && echo download-running || cat /root/dl.log"

echo "== installs"
$SSH 'pip install -q pyarrow psutil pandas scipy 2>&1 | grep -v -i warning | tail -1; python3 -c "import pyarrow, psutil, torch, numpy, pandas, scipy; print(\"pyarrow\", pyarrow.__version__, \"numpy\", numpy.__version__)"'

echo "== upload code"
s=$(date +%s)
tar cf - *.py *.sh folds/ labels/LABGTA_MD5.json | $SSH "tar xf - --no-same-owner -C $P && ls $P/*.py | wc -l"
echo "upload $(( $(date +%s) - s )) s"

echo "== labels"
tar cf - labels/trainBig2_causal_mean.json labels/trainBig2_done.npy labels/trainBig2_manifest.json \
         labels/trainLA_LAe2e_la.json labels/trainLA_LAe2e_done.npy labels/trainLA_LAe2e_manifest.json \
  | $SSH "tar xf - --no-same-owner -C $P" || { echo "BOOT_FAILED: label sidecars"; exit 1; }
s=$(date +%s)
bash upload_chunks.sh "$HOST" "$PORT" "$KH" "$P/labels" 16 labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy \
  | tail -4 || { echo "BOOT_FAILED: label upload"; exit 1; }
for f in trainBig2_causal_mean trainLA_LAe2e_la; do
  lm=$(md5sum labels/$f.npy | awk '{print $1}'); pm=$($SSH "md5sum $P/labels/$f.npy" | awk '{print $1}')
  [ "$lm" = "$pm" ] && echo "$f md5 ok" || { echo "BOOT_FAILED: $f md5 ($lm vs $pm)"; exit 1; }
done
echo "labels $(( $(date +%s) - s )) s"

echo "== launch $CHAIN"
$SSH "cd $P; chmod +x *.sh; RUN_HL=$RUN_HL RUN_GTA=$RUN_GTA LANE2=$LANE2 nohup setsid bash $CHAIN < /dev/null > runs/${CHAIN%.sh}.out 2>&1 &"
sleep 5
$SSH "sleep 3; ls -t $P/runs/*_chain.log 2>/dev/null | head -1 | xargs tail -2; tail -2 /root/dl.log 2>/dev/null"

D=$N/runs/$RUN
mkdir -p "$D"
cat > "$D/watch.sh" <<EOW
#!/usr/bin/env bash
# local watcher for this pod (written by boot_r3.sh)
REMOVE_POD="$PODNAME" exec bash $N/$PULL $PORT $HOST $KH $D >> $D/watch.out 2>&1
EOW
chmod +x "$D/watch.sh"
echo "BOOT_DONE: watcher script $D/watch.sh (status $D/status.txt; pull log $D/pull.log; pod removal after the pull: ${PODNAME:-OFF})"
