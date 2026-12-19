#!/usr/bin/env bash
# Laptop-side finisher for pod_td.sh + pod_w384.sh (three lanes; waits for TD_DONE AND LANE_W384T_DONE before the final pull + removal).
# usage: bash finish_bigt.sh <pod name> <host> <port> "<lane tags>"     e.g. ... "L4H256 L3H320"
# Every 3 min: copy the chain + step logs; on LANE_<tag>_DONE pull that lane (lane_list.sh) and md5-verify every file.
# After TD_DONE: if every lane's fine-tune epoch-2 checkpoint is pulled and verified -> bigt_report.py, then
# `lium rm` the pod; otherwise keep it (POD_KEPT).
# log runs/pod_bigt_<date>/finish.log: PULLED_<tag> / PULL_FAILED_<tag>, REPORT_DONE, POD_REMOVED | POD_KEPT, FINISH_DONE
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
POD=$1; HOST=$2; PORT=$3; TAGS=$4
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes
     -o UserKnownHostsFile=C:/Users/janag/.ssh/known_hosts_lium_td_$PORT -o ConnectTimeout=20
     -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p "$PORT" "root@$HOST")
P=/root/wnn_connectome_starterpack/next
L=runs/pod_td_20261108
mkdir -p "$L/logs"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/finish.log"; }
declare -A got
pull_logs() {
  "${SSH[@]}" "cd $P && tar cf - runs/td_chain.log runs/td_*.log runs/td.out 2>/dev/null" 2>/dev/null \
    | tar xf - --no-same-owner -C "$L/logs" 2>/dev/null
  [ -f "$L/logs/runs/td_chain.log" ] && cp "$L/logs/runs/td_chain.log" "$L/td_chain.log"
}
pull_lane() {   # tag
  local tag=$1
  "${SSH[@]}" "cd $P && bash lane_list.sh DTD_${tag}_s42 ftDTD_${tag}_H 7 'td_*_${tag}_try*.log' > /tmp/lane_list_$tag.txt && md5sum \$(cat /tmp/lane_list_$tag.txt) > /tmp/lane_md5_$tag.txt" \
    || return 1
  "${SSH[@]}" "cat /tmp/lane_md5_$tag.txt" > "$L/md5_$tag.txt" || return 1
  "${SSH[@]}" "cd $P && tar cf - -T /tmp/lane_list_$tag.txt" | tar xf - --no-same-owner || return 1
  md5sum -c --quiet "$L/md5_$tag.txt" >> "$L/finish.log" 2>&1 || return 1
  grep -q "ftDTD_${tag}_H_.*/checkpoints/epoch002.pt" "$L/md5_$tag.txt"
}
all_got() { for t in $TAGS; do [ -n "${got[$t]:-}" ] || return 1; done; return 0; }
say "finisher start (pod $POD $HOST:$PORT, lanes $TAGS)"
while true; do
  pull_logs
  for tag in $TAGS; do
    if [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/td_chain.log" 2>/dev/null; then
      if pull_lane "$tag"; then got[$tag]=1; say "PULLED_$tag ($(wc -l < "$L/md5_$tag.txt") files, md5 verified)"
      else say "PULL_FAILED_$tag (retry next round)"; fi
    fi
  done
  if grep -q TD_DONE "$L/td_chain.log" 2>/dev/null && grep -q LANE_W384T_DONE "$L/td_chain.log"; then
    for tag in $TAGS; do               # one more try for a lane whose pull failed
      [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/td_chain.log" && pull_lane "$tag" && got[$tag]=1 && say "PULLED_$tag (late)"
    done
    if all_got; then
      CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B td_report.py > "$L/REPORT.txt" 2>&1 \
        && say "REPORT_DONE" || say "REPORT_FAILED (see $L/REPORT.txt)"
      if "$LIUM" rm "$POD" -y >> "$L/finish.log" 2>&1; then say "POD_REMOVED"; else say "POD_KEPT (lium rm failed)"; fi
    else
      say "POD_KEPT: lane results incomplete ($(for t in $TAGS; do echo -n "$t=${got[$t]:-no} "; done)); see $L/td_chain.log"
    fi
    say "FINISH_DONE"
    exit 0
  fi
  sleep 180
done
