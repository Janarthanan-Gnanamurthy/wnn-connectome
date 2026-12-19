#!/usr/bin/env bash
# Laptop-side finisher for pod_regA.sh (same logic as finish_bigt.sh; pod auto-removal only with the user's OK).
# usage: bash finish_regA.sh <pod name> <host> <port> "<tag:epochs ...>"   e.g. ... "A1_crop:7 A2_do25e10:10 A3_cropdo10:10"
# Every 3 min: copy the chain + step logs; on LANE_<tag>_DONE pull that lane (lane_list.sh) and md5-verify every file.
# After REGA_DONE: if every lane's fine-tune epoch-2 checkpoint is pulled -> regA_report.py (ft e1-3 non-fine H vs the
# LB-best) + eval_all_valid.py on the pulled pretrain checkpoints (all-valid non-fine vs the LB-best pretrain), then
# `lium rm` the pod; otherwise keep it (POD_KEPT).
# log runs/pod_regA_<date>/finish.log: PULLED_<tag> / PULL_FAILED_<tag>, REPORT_DONE, ALLVALID_DONE, POD_REMOVED | POD_KEPT, FINISH_DONE
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
POD=$1; HOST=$2; PORT=$3; SPECS=$4
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes
     -o UserKnownHostsFile=C:/Users/janag/.ssh/known_hosts_lium_regA_$PORT -o ConnectTimeout=20
     -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -p "$PORT" "root@$HOST")
P=/root/wnn_connectome_starterpack/next
L=runs/pod_regA_$(date +%Y%m%d)
mkdir -p "$L/logs"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/finish.log"; }
declare -A got epochs
TAGS=""
for s in $SPECS; do t=${s%%:*}; epochs[$t]=${s#*:}; TAGS="$TAGS $t"; done
pull_logs() {
  "${SSH[@]}" "cd $P && tar cf - runs/regA_chain.log runs/regA_*.log runs/regA.out 2>/dev/null" 2>/dev/null \
    | tar xf - --no-same-owner -C "$L/logs" 2>/dev/null
  [ -f "$L/logs/runs/regA_chain.log" ] && cp "$L/logs/runs/regA_chain.log" "$L/regA_chain.log"
}
pull_lane() {   # tag
  local tag=$1 ep=${epochs[$1]}
  "${SSH[@]}" "cd $P && bash lane_list.sh DRA_${tag}_s42 ftDRA_${tag}_H $ep 'regA_*_${tag}_try*.log' > /tmp/lane_list_$tag.txt && md5sum \$(cat /tmp/lane_list_$tag.txt) > /tmp/lane_md5_$tag.txt" \
    || return 1
  "${SSH[@]}" "cat /tmp/lane_md5_$tag.txt" > "$L/md5_$tag.txt" || return 1
  "${SSH[@]}" "cd $P && tar cf - -T /tmp/lane_list_$tag.txt" | tar xf - --no-same-owner || return 1
  md5sum -c --quiet "$L/md5_$tag.txt" >> "$L/finish.log" 2>&1 || return 1
  grep -q "ftDRA_${tag}_H_.*/checkpoints/epoch002.pt" "$L/md5_$tag.txt"
}
all_got() { for t in $TAGS; do [ -n "${got[$t]:-}" ] || return 1; done; return 0; }
say "finisher start (pod $POD $HOST:$PORT, lanes$TAGS)"
while true; do
  pull_logs
  for tag in $TAGS; do
    if [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/regA_chain.log" 2>/dev/null; then
      if pull_lane "$tag"; then got[$tag]=1; say "PULLED_$tag ($(wc -l < "$L/md5_$tag.txt") files, md5 verified)"
      else say "PULL_FAILED_$tag (retry next round)"; fi
    fi
  done
  if grep -q REGA_DONE "$L/regA_chain.log" 2>/dev/null; then
    for tag in $TAGS; do
      [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" "$L/regA_chain.log" && pull_lane "$tag" && got[$tag]=1 && say "PULLED_$tag (late)"
    done
    if all_got; then
      if "$LIUM" rm "$POD" -y >> "$L/finish.log" 2>&1; then say "POD_REMOVED"; else say "POD_KEPT (lium rm failed)"; fi
      CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B regA_report.py $SPECS > "$L/REPORT.txt" 2>&1 \
        && say "REPORT_DONE" || say "REPORT_FAILED (see $L/REPORT.txt)"
      CK=()
      for tag in $TAGS; do
        pre=$(ls -d runs/DRA_${tag}_s42_2* 2>/dev/null | sort | tail -1)
        last=$(ls "$pre"/checkpoints/epoch0*.pt 2>/dev/null | sort | tail -1)
        [ -n "$last" ] && CK+=(--ckpt "$tag=$last=regA $tag")
      done
      PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B eval_all_valid.py --out "$L/allvalid" --models L3H320_big2,L4H256_big2 "${CK[@]}" > "$L/allvalid.out" 2>&1 \
        && say "ALLVALID_DONE (see $L/allvalid/REPORT.md)" || say "ALLVALID_FAILED (see $L/allvalid.out)"
    else
      say "POD_KEPT: lane results incomplete ($(for t in $TAGS; do echo -n "$t=${got[$t]:-no} "; done)); see $L/regA_chain.log"
    fi
    say "FINISH_DONE"
    exit 0
  fi
  sleep 180
done
