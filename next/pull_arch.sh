#!/usr/bin/env bash
# Local watcher for ROUND 3 (pod_arch.sh): copies logs / metrics / configs every pass, each fine-tune and pretrain OOF
# prediction file once, and at the end the best fine-tune checkpoint per lane. Stops after ARCH_DONE + a final pass.
# usage: pull_arch.sh <port> <host> <known_hosts_file> [local_dir]
PORT=${1:?port}; HOST=${2:?host}; KH=${3:?known_hosts file}
K=/c/Users/janag/Downloads/lium_ed25519
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
R=/root/wnn_connectome_starterpack/next/runs
D=${4:-/d/wnn_connectome_starterpack/next/runs/pod_arch_$(date +%Y%m%d)}
mkdir -p "$D"
cd "$D" || exit 1
PAT=${PAT:-'CTRL_D256_2* TFM256L4_2* MGU256L4_2* HYB256_2* ft*_H_2*'}     # run dirs to fetch metadata for
PRES=${PRES:-'CTRL_D256_2* TFM256L4_2* MGU256L4_2* HYB256_2*'}            # pretrain dirs (last checkpoint pulled at the end)
DONE=${DONE:-ARCH_DONE}; CHAIN=${CHAIN:-arch_chain.log}                   # chain log + its final marker
final=0
while true; do
  $SSH "cd $R && tar cf - *.log \$(ls -d $PAT 2>/dev/null | sed 's|\$|/metrics.jsonl|') \$(ls -d $PAT 2>/dev/null | sed 's|\$|/config.json|') \$(ls -d $PAT 2>/dev/null | sed 's|\$|/arch.json|') \$(ls -d $PAT 2>/dev/null | sed 's|\$|/hybrid.json|') 2>/dev/null" 2>/dev/null | tar xf - 2>/dev/null
  for f in $($SSH "cd $R && ls */oof/ema_epoch0*_pred.npy */oof/groups.npy 2>/dev/null"); do
    [ -s "$f" ] && continue
    mkdir -p "$(dirname "$f")"
    $SSH "cat $R/$f" > "$f.part" 2>/dev/null && mv "$f.part" "$f"
  done
  echo "[$(date +%T)] pass done, $(ls -1 */oof/*.npy 2>/dev/null | wc -l) oof files local" >> pull.log
  [ $final -eq 1 ] && break
  grep -q "$DONE" "$CHAIN" 2>/dev/null && final=1 && continue
  sleep 240
done
for d in $(ls -d ft*/ 2>/dev/null); do
  d=${d%/}
  ep=$(/d/wnn_connectome_starterpack/venv/Scripts/python.exe -c "import json,sys; m=[json.loads(l) for l in open(sys.argv[1])]; print(max(m, key=lambda r: r['wp'])['epoch'])" "$d/metrics.jsonl" 2>/dev/null)
  [ -n "$ep" ] || continue
  f=$(printf "%s/checkpoints/epoch%03d.pt" "$d" "$ep")
  mkdir -p "$d/checkpoints"
  $SSH "cat $R/$f" > "$f.part" 2>/dev/null && mv "$f.part" "$f"
done
for d in $(ls -d $PRES 2>/dev/null); do     # last pretrain checkpoint too
  f=$($SSH "ls $R/$d/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1")
  [ -n "$f" ] || continue
  mkdir -p "$d/checkpoints"
  $SSH "cat $f" > "$d/checkpoints/$(basename "$f").part" 2>/dev/null && mv "$d/checkpoints/$(basename "$f").part" "$d/checkpoints/$(basename "$f")"
done
echo "[$(date +%T)] PULL_DONE" >> pull.log
