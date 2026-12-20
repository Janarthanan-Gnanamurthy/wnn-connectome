#!/usr/bin/env bash
# Phase A2: an end-to-end look-ahead teacher (jy447-style: trunk trained jointly with the future reader, gamma 1, student on
# hard labels alpha 1). Waits for phaseA_teachers.sh to finish so only one job uses the GPU. Writes only a new runs/ dir + logs.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseA_chain.log
until grep -q PHASE_A_DONE "$LOG" 2>/dev/null; do sleep 30; done
echo "[$(date +%T)] START LAe2e_s44" >> "$LOG"
"$PY" -B train_cola.py --name LAe2e_s44 --no-include-valid --batch 32 --epochs 5 --seed 44 --gamma 1.0 --alpha-final 1.0 \
  --teacher-lr 1e-3 --K 25 --fp16-pkg > runs/phaseA_LAe2e_s44.log 2>&1
rc=$?
echo "[$(date +%T)] END LAe2e_s44 exit=$rc" >> "$LOG"
echo "[$(date +%T)] PHASE_A2_DONE" >> "$LOG"
