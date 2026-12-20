#!/usr/bin/env bash
# Laptop-side finisher for pod_lat.sh (user-approved auto-removal, 2026-11-08).
# usage: bash finish_lat.sh <pod name> <host> <port>
# Every 3 min: copy the chain + step logs. Once LABELS_DONE: pull the look-ahead teacher (final student + teacher
# checkpoints, logs) and the new label file trainLA_LAT3_la.npy (+ sidecars), md5-verified. On LANE_<tag>_DONE: pull the lane.
# After LAT_DONE: everything verified -> lat_report.py, then `lium rm`. Gate failed -> pull the teacher logs, `lium rm`.
# Any other failure -> keep the pod (POD_KEPT) for a fix.
# log runs/pod_lat_20261108/finish.log: PULLED_*, REPORT_DONE, POD_REMOVED | POD_KEPT, FINISH_DONE
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
POD=$1; HOST=$2; PORT=$3
TAGS="A B"
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes
     -o UserKnownHostsFile=C:/Users/janag/.ssh/known_hosts_lium_lat_$PORT -o ConnectTimeout=20
     -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p "$PORT" "root@$HOST")
P=/root/wnn_connectome_starterpack/next
L=runs/pod_lat_20261108
mkdir -p "$L/logs"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/finish.log"; }
declare -A got
pull_logs() {
  "${SSH[@]}" "cd $P && tar cf - runs/lat_chain.log runs/lat_*.log runs/lat.out 2>/dev/null" 2>/dev/null \
    | tar xf - --no-same-owner -C "$L/logs" 2>/dev/null
  [ -f "$L/logs/runs/lat_chain.log" ] && cp "$L/logs/runs/lat_chain.log" "$L/lat_chain.log"
}
pull_list() {   # name, remote command printing the file list (run from next/)
  local nm=$1 cmd=$2
  "${SSH[@]}" "cd $P && { $cmd; } > /tmp/pl_$nm.txt && md5sum \$(cat /tmp/pl_$nm.txt) > /tmp/pm_$nm.txt" || return 1
  "${SSH[@]}" "cat /tmp/pm_$nm.txt" > "$L/md5_$nm.txt" || return 1
  "${SSH[@]}" "cd $P && tar cf - -T /tmp/pl_$nm.txt" | tar xf - --no-same-owner || return 1
  md5sum -c --quiet "$L/md5_$nm.txt" >> "$L/finish.log" 2>&1
}
TEACHER_CMD='t=$(ls -d runs/LAT3_s44_2* | sort | tail -1); find $t -maxdepth 1 -type f; ls $t/checkpoints/epoch005.pt $t/checkpoints/teacher_epoch005.pt; ls labels/trainLA_LAT3_*'
GATE_CMD='t=$(ls -d runs/LAT3_s44_2* 2>/dev/null | sort | tail -1); [ -n "$t" ] && find $t -maxdepth 1 -type f; ls runs/lat_*.log'
lane_cmd() { echo "bash lane_list.sh DLAT_$1_s42 ftDLAT_$1_H 7 'lat_*_$1_try*.log'"; }
all_got() { for t in $TAGS; do [ -n "${got[$t]:-}" ] || return 1; done; return 0; }
say "finisher start (pod $POD $HOST:$PORT)"
while true; do
  pull_logs
  if [ -z "${got[T]:-}" ] && grep -q LABELS_DONE "$L/lat_chain.log" 2>/dev/null; then
    if pull_list T "$TEACHER_CMD"; then got[T]=1; say "PULLED_TEACHER+LABELS ($(wc -l < "$L/md5_T.txt") files, md5 verified)"
    else say "PULL_FAILED_TEACHER (retry next round)"; fi
  fi
  for tag in $TAGS; do
    if [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/lat_chain.log" 2>/dev/null; then
      if pull_list "$tag" "$(lane_cmd "$tag")" && grep -q "ftDLAT_${tag}_H_.*/checkpoints/epoch002.pt" "$L/md5_$tag.txt"; then
        got[$tag]=1; say "PULLED_$tag ($(wc -l < "$L/md5_$tag.txt") files, md5 verified)"
      else say "PULL_FAILED_$tag (retry next round)"; fi
    fi
  done
  if grep -q LAT_DONE "$L/lat_chain.log" 2>/dev/null; then
    if grep -q "LAT_DONE (gate failed)" "$L/lat_chain.log"; then
      pull_list G "$GATE_CMD" && say "PULLED_GATE_LOGS"
      say "GATE_FAILED: $(grep TEACHER_DONE "$L/lat_chain.log" | tail -1 | cut -c22-)"
      if "$LIUM" rm "$POD" -y >> "$L/finish.log" 2>&1; then say "POD_REMOVED"; else say "POD_KEPT (lium rm failed)"; fi
      say "FINISH_DONE"; exit 0
    fi
    [ -z "${got[T]:-}" ] && grep -q LABELS_DONE "$L/lat_chain.log" && pull_list T "$TEACHER_CMD" && got[T]=1 && say "PULLED_TEACHER+LABELS (late)"
    for tag in $TAGS; do
      [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/lat_chain.log" && pull_list "$tag" "$(lane_cmd "$tag")" && got[$tag]=1 && say "PULLED_$tag (late)"
    done
    if all_got && [ -n "${got[T]:-}" ]; then
      CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B lat_report.py > "$L/REPORT.txt" 2>&1 \
        && say "REPORT_DONE" || say "REPORT_FAILED (see $L/REPORT.txt)"
      if "$LIUM" rm "$POD" -y >> "$L/finish.log" 2>&1; then say "POD_REMOVED"; else say "POD_KEPT (lium rm failed)"; fi
    else
      say "POD_KEPT: results incomplete (T=${got[T]:-no} A=${got[A]:-no} B=${got[B]:-no}); see $L/lat_chain.log"
    fi
    say "FINISH_DONE"
    exit 0
  fi
  sleep 180
done
