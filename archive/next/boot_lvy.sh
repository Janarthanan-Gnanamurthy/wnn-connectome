#!/usr/bin/env bash
# Local bootstrap of a fresh Lium pod for STEP 2 (pod_lvy.sh). Run from Git bash on the laptop:
#   bash next/boot_lvy.sh <ssh port> <host> ["<gpu ids>"]          e.g. bash next/boot_lvy.sh 40310 216.81.245.140 "0 1"
# 1. probes the pod, 2. gets the dataset detached (/root/dl.log -> DL_DONE): copied from the /mnt volume when
#    /mnt/connectome/starterpack/COPY_OK exists AND USE_VOLUME_DATASET=1 (the volume reads at ~6 MB/s, so the
#    download, ~14 min at ~60 MB/s, is the default), 3. pip installs,
# 4. uploads next/*.py *.sh folds/, 5. puts the two label files in place (copied from the /mnt volume when identical to
#    the laptop's, else uploaded, ~1.7 GB), 6. launches pod_lvy.sh detached and checks it runs,
# 7. writes runs/pod_lvy_<date>/watch.sh (the local watcher with this pod's address baked in).
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}; GPUS=${3:-"0"}
CHAIN=${CHAIN:-pod_lvy.sh}; ARMS=${ARMS:-"LVy LVs"}; TAGS=${TAGS:-$ARMS}; RUN=${RUN:-pod_lvy_$(date +%Y%m%d)}
# the /mnt volume reads at ~6 MB/s (measured 2026-11-04) vs ~60 MB/s for the download: dataset from the volume only on request
UVD=${USE_VOLUME_DATASET:-0}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_lvy_${PORT}
rm -f "$KH"
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
cd "$N" || exit 1

echo "== probe"
$SSH 'nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader; echo "cpus $(nproc)"; free -g | sed -n 2p; df -h /root | tail -1; df -hT | grep -E "s3fs|fuse" || echo "(no volume mounted)"; python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available())"' 2>&1 | grep -v "^Warning"

echo "== dataset download (detached)"
$SSH "mkdir -p $P/labels $P/runs/stair_20261104; cat > /root/dl.sh <<'EOS'
#!/usr/bin/env bash
cd /root
if [ -f /root/wnn_connectome_starterpack/datasets/valid.parquet ]; then echo \"[\$(date +%T)] dataset already present\" >> /root/dl.log; echo \"[\$(date +%T)] DL_DONE\" >> /root/dl.log; exit 0; fi
V=/mnt/connectome/starterpack
if [ $UVD = 1 ] && [ -f \$V/COPY_OK ]; then
  echo \"[\$(date +%T)] COPY_FROM_VOLUME start\" >> /root/dl.log
  mkdir -p /root/wnn_connectome_starterpack/datasets
  cp -r --no-preserve=all \$V/utils.py \$V/README.md \$V/METRIC.md \$V/requirements.txt \$V/baseline \$V/docs /root/wnn_connectome_starterpack/
  cp --no-preserve=all \$V/datasets/*.parquet /root/wnn_connectome_starterpack/datasets/
  ok=1
  for f in datasets/train.parquet datasets/valid.parquet datasets/valid_mask.parquet utils.py; do
    [ \"\$(stat -c %s \$V/\$f)\" = \"\$(stat -c %s /root/wnn_connectome_starterpack/\$f 2>/dev/null)\" ] || ok=0
  done
  if [ \$ok -eq 1 ]; then echo \"[\$(date +%T)] copied from the volume\" >> /root/dl.log; echo \"[\$(date +%T)] DL_DONE\" >> /root/dl.log; exit 0; fi
  echo \"[\$(date +%T)] volume copy size mismatch -> downloading\" >> /root/dl.log
fi
echo \"[\$(date +%T)] DL_START\" >> /root/dl.log
cd /root
for try in 1 2 3 4 5 6; do      # 2026-11-08 lessons: IPv4 (the IPv6 route served a bad cert), HTTP/1.1, RESUMABLE file download
  curl -4 --http1.1 -sSL --retry 5 -C - -o /root/ds.tar.gz https://files.wundernn.io/wnn_connectome_starterpack.tar.gz >> /root/dl.log 2>&1
  [ \"\$(stat -c %s /root/ds.tar.gz 2>/dev/null)\" = 33737976954 ] && break
  echo \"[\$(date +%T)] partial \$(stat -c %s /root/ds.tar.gz 2>/dev/null) bytes, retry \$try\" >> /root/dl.log; sleep 10
done
tar -xzf /root/ds.tar.gz --no-same-owner 2>> /root/dl.log
echo \"[\$(date +%T)] tar exit=\$?\" >> /root/dl.log
ok=1
for spec in datasets/train.parquet:29240219011 datasets/valid.parquet:5615509128 datasets/valid_mask.parquet:91972846; do
  f=\${spec%%:*}; want=\${spec##*:}
  [ \"\$(stat -c %s /root/wnn_connectome_starterpack/\$f 2>/dev/null)\" = \"\$want\" ] || ok=0
done
ls -la /root/wnn_connectome_starterpack/datasets >> /root/dl.log 2>&1
if [ \$ok -eq 1 ]; then rm -f /root/ds.tar.gz; echo \"[\$(date +%T)] DL_DONE\" >> /root/dl.log
else echo \"[\$(date +%T)] DL_FAILED (size check)\" >> /root/dl.log; fi
EOS
chmod +x /root/dl.sh; echo dl.sh-written"
$SSH "nohup setsid bash /root/dl.sh < /dev/null > /root/dl.out 2>&1 &"
sleep 3
$SSH "pgrep -f dl.sh > /dev/null && echo download-running || cat /root/dl.log"

echo "== installs"
$SSH 'pip install -q pyarrow psutil matplotlib 2>&1 | grep -v -i warning | tail -1; python3 -c "import pyarrow, psutil, torch, numpy; print(\"pyarrow\", pyarrow.__version__, \"numpy\", numpy.__version__)"'

echo "== upload code"
s=$(date +%s)
tar cf - *.py *.sh folds/ | $SSH "tar xf - --no-same-owner -C $P && ls $P/*.py | wc -l"
echo "upload $(( $(date +%s) - s )) s"

echo "== labels"
for base in ${LABELS:-trainC_causal_mean:trainC trainLA_LAe2e_la:trainLA_LAe2e}; do   # LABELS env: "<file stem>:<meta stem> ..."
  f=${base%%:*}; stem=${base##*:}
  files="labels/$f.npy labels/$f.json labels/${stem}_done.npy labels/${stem}_manifest.json"
  lm=$(md5sum labels/$f.npy | awk '{print $1}')
  got=0
  if $SSH "test -f /mnt/connectome/labels/$f.npy"; then     # read the volume ONCE: copy, then checksum the local copy
    s=$(date +%s)
    $SSH "cd /mnt/connectome && cp $files $P/labels/ 2>/dev/null"
    pm=$($SSH "md5sum $P/labels/$f.npy" | awk '{print $1}')
    if [ "$lm" = "$pm" ]; then got=1; echo "$f copied from the volume, md5 ok ($(( $(date +%s) - s )) s)";
    else $SSH "rm -f $P/labels/$f.*"; echo "$f: volume copy differs -> upload"; fi
  fi
  if [ $got -eq 0 ]; then
    s=$(date +%s); echo "$f: uploading ($(du -h labels/$f.npy | cut -f1)) ..."
    tar cf - $files | $SSH "tar xf - --no-same-owner -C $P"
    pm=$($SSH "md5sum $P/labels/$f.npy" | awk '{print $1}')
    [ "$lm" = "$pm" ] && echo "$f uploaded, md5 ok ($(( $(date +%s) - s )) s)" || echo "$f UPLOAD MISMATCH ($lm vs $pm)"
  fi
done

echo "== launch $CHAIN (GPUS=$GPUS)"
# ';' not '&&': with '&&' the trailing '&' backgrounds the whole list and the ssh call blocks until the chain ends
$SSH "cd $P; chmod +x *.sh; rm -f runs/lvy_chain.log; GPUS='$GPUS' nohup setsid bash $CHAIN < /dev/null > runs/pod_lvy.out 2>&1 &"
sleep 5
$SSH "pgrep -f $CHAIN > /dev/null && echo chain-running; cat $P/runs/lvy_chain.log 2>/dev/null; tail -2 /root/dl.log 2>/dev/null"

D=$N/runs/$RUN
mkdir -p "$D"
cat > "$D/watch.sh" <<EOW
#!/usr/bin/env bash
# local watcher for this pod (written by boot_lvy.sh); start detached from PowerShell:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList "$D/watch.sh"
ARMS="$ARMS" TAGS="$TAGS" DIRPAT="${DIRPAT:-}" exec bash $N/pull_lvy.sh $PORT $HOST $KH $D >> $D/watch.out 2>&1
EOW
chmod +x "$D/watch.sh"
echo "BOOT_DONE: watcher script $D/watch.sh"
