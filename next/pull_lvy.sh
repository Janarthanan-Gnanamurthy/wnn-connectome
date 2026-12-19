#!/usr/bin/env bash
# Local watcher for STEP 2: every 3 min copies the pod's chain log + progress lines to <dir>/pull.log; when the chain
# writes LVY_DONE it pulls the run directories (logs, metrics, checkpoints) into next/runs/, the level posteriors into
# next/runs/stair_20261104/, decodes both arms locally (look_lab.py decode: LVpre filter + settling window) and writes
# PULL_DONE. It never touches the pod's lifetime (removing the pod is the user's call).
#   bash next/pull_lvy.sh <port> <host> <known_hosts> <local dir>
set -uo pipefail
PORT=$1; HOST=$2; KH=$3; D=$4
K=/c/Users/janag/Downloads/lium_ed25519
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
ARMS=${ARMS:-"LVy LVs"}              # run-name stems on the pod: D_<arm>_s42_*, ft<arm>_H_*
TAGS=${TAGS:-$ARMS}                   # posterior tags: runs/stair_20261104/logp_<tag>_c*.npy
mkdir -p "$D"
note() { echo "[$(date +%F' '%T)] $*" >> "$D/pull.log"; }
note "watcher start"
while true; do
  st=$($SSH "cat $P/runs/lvy_chain.log 2>/dev/null; for f in $P/runs/lvy_*_try*.log; do [ -f \$f ] && echo \"\$(basename \$f): \$(grep -E 'batch [0-9]+/|eval \(256' \$f | tail -1)\"; done; tail -1 /root/dl.log 2>/dev/null" 2>/dev/null)
  if [ -n "$st" ]; then echo "$st" > "$D/status.txt"; note "status refreshed ($(echo "$st" | grep -c START) starts)"; else note "pod unreachable"; fi
  if echo "$st" | grep -q LVY_DONE; then
    note "LVY_DONE seen -> pulling"
    dirs=${DIRPAT:-}; [ -n "$dirs" ] || for a in $ARMS; do dirs="$dirs runs/D_${a}_s42_2* runs/ft${a}_H_2*"; done
    lps=""; for t in $TAGS; do lps="$lps runs/stair_20261104/logp_${t}_c*.npy"; done
    $SSH "cd $P && tar cf - runs/lvy_*.log runs/lvy_chain.log \$(ls -d $dirs 2>/dev/null)" | tar xf - -C "$N" && note "run dirs pulled"
    $SSH "cd $P && tar cf - \$(ls $lps 2>/dev/null)" | tar xf - -C "$N" && note "posteriors pulled"
    cp "$N"/runs/lvy_chain.log "$D/" 2>/dev/null
    cd "$N" || exit 1
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONIOENCODING=utf-8
    for arm in $TAGS; do
      if ls runs/stair_20261104/logp_${arm}_c3.npy > /dev/null 2>&1; then
        ../venv/Scripts/python.exe -B look_lab.py decode --tag $arm > "$D/decode_$arm.log" 2>&1 && note "decoded $arm" || note "decode $arm FAILED"
      else
        note "no posteriors for $arm"
      fi
    done
    note "PULL_DONE"
    exit 0
  fi
  sleep 180
done
