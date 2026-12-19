#!/usr/bin/env bash
# Local bootstrap of a fresh Lium pod for the teacher-annealing round (pod_anneal.sh). From Git bash on the laptop:
#   bash next/boot_anneal.sh <ssh port> <host> [<lium pod name to remove after the pull>]
#   env LANES="A1:320:0.1:1.0 A5:320:0.1:0.5 A1d:320:0.2:1.0" (tag:hidden:dropout:alpha_end) overrides the lanes
#   (all 3x320 on purpose, user 2026-11-11: "3x384 doesn't fit under the platform time limit" -- highway 3x384 int8 ~60 min)
# 1. probe, 2. dataset download detached (/root/dl.sh -> /root/dl.log DL_DONE), 3. pip installs, 4. code (next/*.py *.sh
# folds/), 5. the two LB-best label files (md5-checked), 6. the control checkpoint(s), 7. launch pod_anneal.sh detached,
# 8. write the local watcher runs/pod_anneal_<date>/watch.sh (pull_anneal.sh; start it detached from PowerShell).
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}; PODNAME=${3:-}
LANES=${LANES:-"A1:320:0.1:1.0 A5:320:0.1:0.5 A1d:320:0.2:1.0"}
TAGS=$(for s in $LANES; do printf '%s ' "${s%%:*}"; done)
RUN=pod_anneal_$(date +%Y%m%d)
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_anneal_${PORT}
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
$SSH 'pip install -q pyarrow psutil matplotlib 2>&1 | grep -v -i warning | tail -1; python3 -c "import pyarrow, psutil, torch, numpy; print(\"pyarrow\", pyarrow.__version__, \"numpy\", numpy.__version__)"'

echo "== upload code"
s=$(date +%s)
tar cf - *.py *.sh folds/ | $SSH "tar xf - --no-same-owner -C $P && ls $P/*.py | wc -l"
echo "upload $(( $(date +%s) - s )) s"

echo "== labels"
# small sidecars in one tar stream; the two 848 MB arrays via upload_chunks.sh (16 parallel ssh streams: one stream can
# be throttled to ~0.3-2 MB/s per connection, lium-pod memory 2026-11-08); it md5-checks on the pod itself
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

echo "== control checkpoints"
CTRL="runs/DBT_L3H320_s42_20261108_004503"                       # the LB-best pretrain (5090)
case " $LANES " in *:384:*) CTRL="$CTRL runs/DRA_W384_s42_20261111_032842";; esac   # 3x384 control only if a lane is 384
tar cf - $(for r in $CTRL; do echo "$r/config.json $r/log.txt $r/checkpoints/epoch007.pt"; done) | $SSH "tar xf - --no-same-owner -C $P"
for r in $CTRL; do
  lm=$(md5sum $r/checkpoints/epoch007.pt | awk '{print $1}'); pm=$($SSH "md5sum $P/$r/checkpoints/epoch007.pt" | awk '{print $1}')
  [ "$lm" = "$pm" ] && echo "$r ok" || { echo "BOOT_FAILED: $r md5"; exit 1; }
done

echo "== launch pod_anneal.sh (LANES=$LANES)"
# ';' not '&&': with '&&' the trailing '&' backgrounds the whole list and the ssh call blocks until the chain ends
$SSH "cd $P; chmod +x *.sh; rm -f runs/anneal_chain.log; LANES='$LANES' nohup setsid bash pod_anneal.sh < /dev/null > runs/pod_anneal.out 2>&1 &"
sleep 5
$SSH "pgrep -f pod_anneal.sh > /dev/null && echo chain-running; cat $P/runs/anneal_chain.log 2>/dev/null; tail -2 /root/dl.log 2>/dev/null"

D=$N/runs/$RUN
mkdir -p "$D"
cat > "$D/watch.sh" <<EOW
#!/usr/bin/env bash
# local watcher for this pod (written by boot_anneal.sh)
TAGS="$TAGS" REMOVE_POD="$PODNAME" exec bash $N/pull_anneal.sh $PORT $HOST $KH $D >> $D/watch.out 2>&1
EOW
chmod +x "$D/watch.sh"
# Git bash has no setsid: start the watcher detached from PowerShell so it outlives this shell:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList "<D>/watch.sh"
echo "BOOT_DONE: watcher script $D/watch.sh (pull log $D/pull.log; pod removal after the pull: ${PODNAME:-OFF})"
