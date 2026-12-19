#!/usr/bin/env bash
# Local watcher for pod_r3.sh. Every 3 min: <dir>/status.txt = the pod's chain logs + each step log's latest progress line;
# at R3_DONE pulls runs/labhl_results.zip + runs/labgta_results.zip (md5 vs the pod's record) + the chain/step logs,
# unpacks the zips into next/ (run dirs land in next/runs/), writes PULL_DONE. With REMOVE_POD=<lium pod name> it removes
# the pod after both zips arrived intact (user's call; otherwise the pod is left running).
#   bash next/pull_r3.sh <port> <host> <known_hosts> <local dir>
set -uo pipefail
PORT=$1; HOST=$2; KH=$3; D=$4
K=/c/Users/janag/Downloads/lium_ed25519
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
mkdir -p "$D/podlogs"
note() { echo "[$(date +%F' '%T)] $*" >> "$D/pull.log"; }
note "WATCH_START"
while true; do
  st=$($SSH "cd $P; cat runs/r3_chain.log runs/r3b_chain.log runs/r3c_chain.log runs/r3d_chain.log runs/r4_chain.log runs/r5_chain.log runs/r6_chain.log runs/r7_chain.log runs/r7b_chain.log runs/r8_chain.log runs/r9_chain.log runs/labhl_chain.log runs/labgta_chain.log 2>/dev/null; for f in runs/labhl_pre_*try*.log runs/labhl_ft*_try*.log runs/labgta_pre_*try*.log runs/labgta_ft*_try*.log; do [ -f \$f ] && echo \"\$(basename \$f): \$(grep -E 'batch [0-9]+/|eval \(' \$f | tail -1)\"; done; tail -1 /root/dl.log 2>/dev/null" 2>/dev/null)
  if [ -n "$st" ]; then echo "$st" > "$D/status.txt"; else note "pod unreachable"; fi
  alldone=1; for mk in R3_DONE ${WAIT_MARKERS:-}; do echo "$st" | grep -q "$mk" || alldone=0; done
  if [ $alldone -eq 1 ]; then
    ok=1
    for z in labhl_results.zip labgta_results.zip ${EXTRA_ZIPS:-}; do
      want=$(echo "$st" | grep "runs/$z " | tail -1 | awk '{print $4}')
      [ -z "$want" ] && { note "$z not produced on the pod"; continue; }
      if [ -f "$D/early/$z" ] && [ "$(md5sum "$D/early/$z" | cut -c1-32)" = "$want" ]; then cp "$D/early/$z" "$D/$z"; note "$z reused from the early pull"
      else $SSH "cat $P/runs/$z" > "$D/$z" || ok=0; fi
      got=$(md5sum "$D/$z" | cut -c1-32)
      if [ "$got" = "$want" ]; then
        note "pulled $z (md5 ok)"; (cd "$N" && unzip -q -o "$D/$z") && note "unpacked $z into next/" || { note "unzip FAILED $z"; ok=0; }
      else
        note "$z MD5 MISMATCH ($got vs $want)"; ok=0
      fi
    done
    $SSH "cd $P && tar cf - runs/r3_chain.log runs/r3b_chain.log runs/r3c_chain.log runs/r3d_chain.log runs/r4_chain.log runs/r5_chain.log runs/r6_chain.log runs/r7_chain.log runs/r7b_chain.log runs/r8_chain.log runs/r9_chain.log runs/labhl_*.log runs/labm_*.log runs/labr_*.log runs/labp_*.log runs/labq_*.log runs/labq2_*.log runs/labs_*.log runs/labg_*.log runs/labgta_*.log runs/r3_*.out runs/pod_r3b.out 2>/dev/null" | tar xf - -C "$D/podlogs" \
      && note "pod logs pulled"
    if [ -n "${REMOVE_POD:-}" ]; then
      if [ $ok -eq 1 ]; then
        PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm "$REMOVE_POD" -y >> "$D/pull.log" 2>&1 \
          && note "POD_REMOVED $REMOVE_POD" || note "POD_KEPT (lium rm failed -- remove it by hand)"
      else
        note "POD_KEPT: a results zip is missing or corrupt"
      fi
    fi
    note "PULL_DONE"
    exit 0
  fi
  sleep 180
done
