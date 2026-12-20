#!/usr/bin/env bash
# STEP 2 finisher (user OK 2026-11-04: "remove it automatically when done"): runs the watcher (pull + local decode),
# checks the pulled results, then removes the pod lunar-hawk-45. A server-side safety net removes it at ~3 h anyway.
N=/d/wnn_connectome_starterpack/next
D=$N/runs/pod_lvy_20261104
LIUM="/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe"
note() { echo "[$(date +%F' '%T)] $*" >> "$D/finish.log"; }
note "finisher start"
bash "$D/watch.sh"
n=$(ls $N/runs/stair_20261104/logp_LV[ys]_c*.npy 2>/dev/null | wc -l)
if [ "$n" -lt 8 ] && ! grep -q "failed" "$D/lvy_chain.log" 2>/dev/null; then
  note "only $n/8 posterior files after the pull -> one more pull attempt"
  bash "$D/watch.sh"
  n=$(ls $N/runs/stair_20261104/logp_LV[ys]_c*.npy 2>/dev/null | wc -l)
fi
note "posterior files locally: $n/8; removing the pod"
"$LIUM" rm lunar-hawk-45 -y --name-only >> "$D/finish.log" 2>&1 && note "POD_REMOVED" || note "pod removal FAILED (safety net at ~3 h still scheduled)"
"$LIUM" ps 2>&1 | grep -E "Pods|lunar" >> "$D/finish.log"
note "FINISH_DONE"
