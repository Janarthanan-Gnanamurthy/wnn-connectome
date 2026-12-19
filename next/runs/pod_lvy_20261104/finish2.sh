#!/usr/bin/env bash
# STEP 2 finisher v2 (replaces finish.sh at 20:55): watcher (pull + local decode) -> wait for the dataset copy to the
# /mnt volume (COPY_DONE, max 90 min) -> remove the pod lunar-hawk-45 (user OK: "remove it automatically when done").
N=/d/wnn_connectome_starterpack/next
D=$N/runs/pod_lvy_20261104
LIUM="/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe"
K=/c/Users/janag/Downloads/lium_ed25519
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=/c/Users/janag/.ssh/known_hosts_lium_lvy_40050 -o ConnectTimeout=30 -p 40050 root@45.13.107.249"
note() { echo "[$(date +%F' '%T)] $*" >> "$D/finish.log"; }
note "finisher v2 start (also waits for the dataset copy to /mnt)"
bash "$D/watch.sh"
n=$(ls $N/runs/stair_20261104/logp_LV[ys]_c*.npy 2>/dev/null | wc -l)
if [ "$n" -lt 8 ] && ! grep -q "failed" "$D/lvy_chain.log" 2>/dev/null; then
  note "only $n/8 posterior files after the pull -> one more pull attempt"
  bash "$D/watch.sh"
  n=$(ls $N/runs/stair_20261104/logp_LV[ys]_c*.npy 2>/dev/null | wc -l)
fi
note "posterior files locally: $n/8; waiting for the dataset copy"
t0=$(date +%s)
while true; do
  c=$($SSH "tail -3 /root/copy_ds.log" 2>/dev/null)
  echo "$c" | grep -q COPY_DONE && { note "copy finished: $(echo "$c" | tr '\n' ' ')"; break; }
  [ $(( $(date +%s) - t0 )) -ge 5400 ] && { note "copy not done after 90 min: $(echo "$c" | tr '\n' ' ') -> removing anyway"; break; }
  sleep 120
done
"$LIUM" rm lunar-hawk-45 -y --name-only >> "$D/finish.log" 2>&1 && note "POD_REMOVED" || note "pod removal FAILED (safety net at ~23:33 still scheduled)"
"$LIUM" ps 2>&1 | grep -E "Pods|lunar" >> "$D/finish.log"
note "FINISH_DONE"
