#!/usr/bin/env bash
# Compact ROUND 5 status from the pod: chain events, every run's latest training line and per-epoch evaluations.
# usage: bash next/teach_status.sh [port] [host]
PORT=${1:-40050}; HOST=${2:-45.13.107.249}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_teach_${PORT}
ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -p $PORT root@$HOST '
cd /root/wnn_connectome_starterpack/next/runs || exit 1
echo "pod time $(date +%T) | GPU $(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader) | RAM used $(free -g | awk "/Mem/{print \$3}") GB"
echo "== chain (last 12 events)"; tail -12 teach_chain.log
echo "== running"
for f in $(ls -t teach_*_try*.log 2>/dev/null); do
  name=${f#teach_}; name=${name%.log}
  done=$(grep -c "END ${name%_try*} " teach_chain.log)
  last=$(grep -E "epoch [0-9]+/[0-9]+ batch" "$f" | tail -1 | sed -E "s/^\[([0-9:]+)\] /\1 /; s/ lr [^ ]+//; s/ gpu .*//; s/ \| soft.*//")
  [ -n "$last" ] && [ "$done" = 0 ] && echo "  $name: $last"
done
echo "== per-epoch evaluations on H (WP)"
for f in teach_*_try*.log; do
  name=${f#teach_}; name=${name%_try*.log}
  grep -h -E "epoch [0-9]+ (teacher )?eval" "$f" | sed -E "s/^\[([0-9:]+)\] /\1 /; s/ \(t0 [^)]*\)//g; s/ \| vs base.*//; s/\(256 seqs[^)]*\)//; s/ \([0-9.]+s\)//" | sed "s/^/  $name: /"
done' 2>&1 | grep -v "^Warning"
