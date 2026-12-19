#!/usr/bin/env bash
# Laptop-side finisher for pod_depth.sh on pod gentle-fox-ec (user-approved auto-removal, 2026-11-07).
# Every 3 min: copy the chain + step logs; when LANE_<tag>_DONE appears, pull that lane (depth_list.sh) and verify
# every pulled file's md5 against the pod. After DEPTH_DONE: if both lanes have fine-tune epoch-2 checkpoints
# pulled and verified -> H report, then `lium rm` the pod; otherwise keep the pod (POD_KEPT) for a fix.
# log runs/pod_depth_20261107/finish.log: PULLED_<tag> / PULL_FAILED_<tag>, REPORT_DONE, POD_REMOVED | POD_KEPT, FINISH_DONE
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
POD=gentle-fox-ec
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes
     -o UserKnownHostsFile=C:/Users/janag/.ssh/known_hosts_lium_l4_40098 -o ConnectTimeout=20
     -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p 40098 root@79.116.20.134)
P=/root/wnn_connectome_starterpack/next
L=runs/pod_depth_20261107
mkdir -p "$L/logs"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/finish.log"; }
declare -A got
pull_logs() {
  "${SSH[@]}" "cd $P && tar cf - runs/depth_chain.log runs/depth_*.log runs/depth.out 2>/dev/null" 2>/dev/null \
    | tar xf - --no-same-owner -C "$L/logs" 2>/dev/null
  [ -f "$L/logs/runs/depth_chain.log" ] && cp "$L/logs/runs/depth_chain.log" "$L/depth_chain.log"
}
pull_lane() {   # tag pretrain_epochs
  local tag=$1 ep=$2
  "${SSH[@]}" "cd $P && bash depth_list.sh $tag $ep > /tmp/depth_list_$tag.txt && md5sum \$(cat /tmp/depth_list_$tag.txt) > /tmp/depth_md5_$tag.txt" \
    || return 1
  "${SSH[@]}" "cat /tmp/depth_md5_$tag.txt" > "$L/md5_$tag.txt" || return 1
  "${SSH[@]}" "cd $P && tar cf - -T /tmp/depth_list_$tag.txt" | tar xf - --no-same-owner || return 1
  md5sum -c --quiet "$L/md5_$tag.txt" >> "$L/finish.log" 2>&1 || return 1
  grep -q "ftD256${tag}_H_.*/checkpoints/epoch002.pt" "$L/md5_$tag.txt"
}
say "finisher start (pod $POD)"
while true; do
  pull_logs
  for spec in L3e12:12 L4:7; do
    tag=${spec%%:*}; ep=${spec##*:}
    if [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/depth_chain.log" 2>/dev/null; then
      if pull_lane "$tag" "$ep"; then got[$tag]=1; say "PULLED_$tag ($(wc -l < "$L/md5_$tag.txt") files, md5 verified)"
      else say "PULL_FAILED_$tag (retry next round)"; fi
    fi
  done
  if grep -q DEPTH_DONE "$L/depth_chain.log" 2>/dev/null; then
    for spec in L3e12:12 L4:7; do       # one more try for a lane whose pull failed
      tag=${spec%%:*}; ep=${spec##*:}
      [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/depth_chain.log" && pull_lane "$tag" "$ep" && got[$tag]=1 && say "PULLED_$tag (late)"
    done
    if [ -n "${got[L3e12]:-}" ] && [ -n "${got[L4]:-}" ]; then
      CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B depth_report.py > "$L/REPORT.txt" 2>&1 \
        && say "REPORT_DONE" || say "REPORT_FAILED (see $L/REPORT.txt)"
      if "$LIUM" rm "$POD" -y >> "$L/finish.log" 2>&1; then say "POD_REMOVED"; else say "POD_KEPT (lium rm failed)"; fi
    else
      say "POD_KEPT: lane results incomplete (L3e12=${got[L3e12]:-no} L4=${got[L4]:-no}); see $L/depth_chain.log"
    fi
    say "FINISH_DONE"
    exit 0
  fi
  sleep 180
done
