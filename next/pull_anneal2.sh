#!/usr/bin/env bash
# Local watcher for pod_anneal.sh. Every 3 min: copies the pod's chain log + each lane's latest progress line to
# <dir>/status.txt; pulls each lane's run dirs when LANE_<tag>_DONE appears (per-file md5 check: hashes only, C-sorted
# paths, so Windows md5sum's '*' marker cannot cause a false mismatch as on 2026-11-11); at ANNEAL2_DONE pulls the logs +
# all-valid results, runs anneal_report.py and writes PULL_DONE. With REMOVE_POD=<lium pod name> it removes the pod
# after every lane was pulled (user's call; otherwise the pod is left running).
#   bash next/pull_anneal.sh <port> <host> <known_hosts> <local dir>
set -uo pipefail
PORT=$1; HOST=$2; KH=$3; D=$4
K=/c/Users/janag/Downloads/lium_ed25519
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
TAGS=${TAGS:-"A5"}
mkdir -p "$D/podlogs"
note() { echo "[$(date +%F' '%T)] $*" >> "$D/pull.log"; }
fp() { find "$@" -type f | LC_ALL=C sort | xargs md5sum | awk '{print $1}' | md5sum | cut -c1-12; }
declare -A got
pull_tag() {
  local tag=$1 dirs d ok=1 rm lo
  dirs=$($SSH "cd $P && ls -d runs/ANN_${tag}_s42_2* runs/ftANN_${tag}_H_2* 2>/dev/null") || return 1
  [ -z "$dirs" ] && return 1
  for d in $dirs; do
    $SSH "cd $P && tar cf - $d" | tar xf - -C "$N" || ok=0
    rm=$($SSH "cd $P && find $d -type f | LC_ALL=C sort | xargs md5sum | awk '{print \$1}' | md5sum | cut -c1-12")
    lo=$(cd "$N" && fp "$d")
    if [ "$rm" = "$lo" ]; then note "pulled $d (md5 ok)"; else note "pulled $d MD5 MISMATCH ($rm vs $lo)"; ok=0; fi
  done
  return $((1 - ok))
}
note "WATCH_START (tags $TAGS)"
while true; do
  st=$($SSH "cat $P/runs/anneal2_chain.log 2>/dev/null; for f in $P/runs/ann2_pre_*.log $P/runs/ann2_ft_*.log; do [ -f \$f ] && echo \"\$(basename \$f): \$(grep -E 'batch [0-9]+/|eval \(' \$f | tail -1)\"; done; tail -1 /root/dl.log 2>/dev/null" 2>/dev/null)
  if [ -n "$st" ]; then echo "$st" > "$D/status.txt"; else note "pod unreachable"; fi
  echo "$st" | grep -E '^\[' > "$D/podlogs/anneal2_chain.log.tmp" && mv "$D/podlogs/anneal2_chain.log.tmp" "$D/podlogs/anneal2_chain.log"
  for tag in $TAGS; do
    if [ -z "${got[$tag]:-}" ] && echo "$st" | grep -q "LANE_${tag}_DONE"; then
      pull_tag "$tag" && { got[$tag]=1; note "PULLED_$tag"; } || note "PULL_FAILED_$tag (retry next round)"
    fi
  done
  if echo "$st" | grep -q ANNEAL2_DONE; then
    for tag in $TAGS; do [ -z "${got[$tag]:-}" ] && pull_tag "$tag" && got[$tag]=1 && note "PULLED_$tag (late)"; done
    $SSH "cd $P && tar cf - runs/allvalid_anneal2 runs/allvalid_anneal2.out runs/anneal2_chain.log runs/ann2_pre_*.log runs/ann2_ft_*.log 2>/dev/null" \
      | tar xf - -C "$D/podlogs" && note "pod logs + all-valid results pulled"
    ( cd "$N" && PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1 ../venv/Scripts/python.exe -B anneal_report.py \
        "$D/podlogs/runs/allvalid_anneal2" > "$D/REPORT.txt" 2>&1 ) && note "report written ($D/REPORT.txt)" || note "report FAILED"
    all=1; for tag in $TAGS; do [ -n "${got[$tag]:-}" ] || all=0; done
    if [ -n "${REMOVE_POD:-}" ]; then
      if [ $all -eq 1 ]; then
        PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm "$REMOVE_POD" -y >> "$D/pull.log" 2>&1 \
          && note "POD_REMOVED $REMOVE_POD" || note "POD_KEPT (lium rm failed -- remove it by hand)"
      else
        note "POD_KEPT: not every lane was pulled"
      fi
    fi
    note "PULL_DONE"
    exit 0
  fi
  sleep 180
done
