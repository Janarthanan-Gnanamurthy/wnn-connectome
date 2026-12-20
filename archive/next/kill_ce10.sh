#!/bin/bash
# 2026-11-12: stop the 10-epoch lane's HL-CE fine-tune (pod_r3d.sh runs the squared-error one instead); until R3B_DONE.
cd /root/wnn_connectome_starterpack/next
PAT="[f]tHL_H90a75e10"
while ! grep -q R3B_DONE runs/r3b_chain.log 2>/dev/null; do
  if pgrep -f "$PAT" > /dev/null; then pkill -f "$PAT"; echo "[$(date +%T)] killed the 10-epoch HL-CE fine-tune" >> runs/kill_ce10.log; fi
  sleep 3
done
echo "[$(date +%T)] KILL_CE10_DONE" >> runs/kill_ce10.log
