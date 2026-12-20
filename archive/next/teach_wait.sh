#!/usr/bin/env bash
# Wait until the pod's chain log has >= N lines matching PATTERN, or MAX seconds pass (polls every 2 min).
# usage: bash next/teach_wait.sh "<grep -E pattern>" <N> <max seconds>
PAT=${1:?pattern}; N=${2:?count}; MAX=${3:-1800}
K=/c/Users/janag/Downloads/lium_ed25519; KH=/c/Users/janag/.ssh/known_hosts_lium_teach_40050
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -p 40050 root@45.13.107.249"
t0=$(date +%s)
while true; do
  c=$($SSH "cat /root/wnn_connectome_starterpack/${CHAIN_DIRS:-next}/runs/teach_chain.log 2>/dev/null | grep -c -E '$PAT'" 2>/dev/null | tail -1)
  c=${c:-0}
  if [ "$c" -ge "$N" ]; then echo "EVENT: $c lines match '$PAT' after $(( $(date +%s) - t0 )) s"; exit 0; fi
  if [ $(( $(date +%s) - t0 )) -ge "$MAX" ]; then echo "TIMEOUT: $c/$N lines match '$PAT' after $MAX s"; exit 0; fi
  sleep 120
done
