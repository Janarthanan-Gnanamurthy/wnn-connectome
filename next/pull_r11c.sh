#!/usr/bin/env bash
# Local watcher for pod_r11.sh + pod_r11b.sh + pod_r11c.sh (waits for R11_DONE, R11B_DONE AND R11C_DONE; pulls labb_results.zip, labb2_results.zip, labb3_results.zip). Every 3 min: <dir>/status.txt = the pod's r11 chain log + each step log's latest progress
# line; at R11_DONE pulls runs/labb_results.zip (md5 vs the pod's record), unpacks it into next/ (run dirs land in
# next/runs/), pulls the step logs, writes PULL_DONE. With REMOVE_POD=<lium pod name> it removes the pod after the zip
# arrived intact (otherwise the pod is left running).
#   bash next/pull_r11.sh <port> <host> <known_hosts> <local dir>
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
fails=0
while true; do
  st=$($SSH "cd $P; cat runs/r11_chain.log runs/r11b_chain.log runs/r11c_chain.log 2>/dev/null; for f in runs/labb_pre_*try*.log runs/labb_ft_*try*.log runs/labb_ftd25_*try*.log runs/labb_fte5_*try*.log; do [ -f \$f ] && echo \"\$(basename \$f): \$(grep -E 'batch [0-9]+/|eval \(|wp' \$f | tail -1)\"; done; tail -1 /root/dl.log 2>/dev/null" 2>/dev/null)
  if [ -n "$st" ]; then echo "$st" > "$D/status.txt"; fails=0
  else fails=$((fails + 1)); note "pod unreachable"; [ $fails -ge 3 ] && note "SSH FAILING"; fi
  if echo "$st" | grep -q R11_DONE && echo "$st" | grep -q R11B_DONE && echo "$st" | grep -q R11C_DONE; then
    ok=1
    for z in labb_results.zip labb2_results.zip labb3_results.zip; do
    want=$(echo "$st" | grep "runs/$z " | tail -1 | awk '{print $4}')
    if [ -z "$want" ]; then note "$z not produced on the pod"; ok=0
    else
      $SSH "cat $P/runs/$z" > "$D/$z" || ok=0
      got=$(md5sum "$D/$z" | cut -c1-32)
      if [ "$got" = "$want" ]; then
        note "pulled $z (md5 ok)"; (cd "$N" && unzip -q -o "$D/$z") && note "unpacked $z into next/" || { note "unzip FAILED $z"; ok=0; }
      else note "$z MD5 MISMATCH ($got vs $want)"; ok=0; fi
    fi
    done
    $SSH "cd $P && tar cf - runs/r11_chain.log runs/r11b_chain.log runs/r11c_chain.log runs/labb_*.log runs/pod_r11.out runs/pod_r11b.out runs/pod_r11c.out 2>/dev/null" | tar xf - -C "$D/podlogs" && note "pod logs pulled"
    if [ -n "${REMOVE_POD:-}" ]; then
      if [ $ok -eq 1 ]; then
        PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm "$REMOVE_POD" -y >> "$D/pull.log" 2>&1 \
          && note "POD_REMOVED $REMOVE_POD" || note "POD_KEPT (lium rm failed -- remove it by hand)"
      else note "POD_KEPT: results zip missing or corrupt"; fi
    fi
    note "PULL_DONE"; exit 0
  fi
  sleep 180
done
