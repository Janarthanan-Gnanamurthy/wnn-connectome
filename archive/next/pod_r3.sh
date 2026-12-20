#!/usr/bin/env bash
# ROUND 3 on a fresh RTX 5090 pod (2026-11-12): HL-Gauss loss (lab_hl.py) + Gated Truth Annealing (lab_gta.py), both on the
# LB-best 3x320 recipe with the previous soft labels, each with its 2 lanes and both fine-tunes (regular + self-target):
#   HL H90 (CE weight 1.0), HL H90w02 (0.2), GTA G40 (tau 0.4), GTA G25 (tau 0.25)  -> 4 concurrent lanes on GPU 0.
#   RUN_HL=0 / RUN_GTA=0 skip a family; LANE2=0 runs one lane per family.
# Expects (boot_r3.sh): dataset via /root/dl.sh (DL_DONE), labels/trainBig2_causal_mean.npy + trainLA_LAe2e_la.npy.
# Log: runs/r3_chain.log (R3_START, HL_DONE / GTA_DONE, R3_DONE); the runners' own logs runs/labhl_* / runs/labgta_*;
# results runs/labhl_results.zip + runs/labgta_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r3_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system
RUN_HL=${RUN_HL:-1}; RUN_GTA=0; LANE2=${LANE2:-1}     # user 2026-11-12: GTA dropped; HL lanes H90 (soft) + H90a75 (75% true)
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
say "R3_START hl=$RUN_HL gta=$RUN_GTA lane2=$LANE2"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || { say "FAILED: dataset download"; say "R3_DONE"; exit 1; }
say "dataset ok"
L2=""; [ "$LANE2" = 1 ] && L2="--lane2"
pids=()
if [ "$RUN_HL" = 1 ]; then
  python3 -u lab_hl.py --sat $L2 > runs/r3_hl.out 2>&1 &
  pids+=($!); say "HL runner started (pid $!)"; sleep 90
fi
if [ "$RUN_GTA" = 1 ]; then
  python3 -u lab_gta.py --sat $L2 > runs/r3_gta.out 2>&1 &
  pids+=($!); say "GTA runner started (pid $!)"
fi
for p in "${pids[@]}"; do wait "$p"; done
grep -q LABHL_DONE runs/labhl_chain.log 2>/dev/null && say "HL_DONE $(grep -c FAILED runs/labhl_chain.log) failures"
grep -q LABGTA_DONE runs/labgta_chain.log 2>/dev/null && say "GTA_DONE $(grep -c FAILED runs/labgta_chain.log) failures"
for z in runs/labhl_results.zip runs/labgta_results.zip; do [ -f "$z" ] && say "$z $(md5sum "$z" | cut -c1-32) $(stat -c %s "$z")"; done
say "R3_DONE"
