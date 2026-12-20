#!/usr/bin/env bash
# Phase B3: the cross-fitted look-ahead labels scored WORSE on R than the train-only teacher's labels
# (0.7721 vs 0.7768, paired CI excludes 0), so run the final fine-tunes with the train-only look-ahead labels too.
# Waits for phaseB_pipeline.sh. Writes only new runs/ dirs + logs.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseB_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
step() {
  local name=$1; shift
  say "START $name"
  "$PY" -B "$@" > "runs/phaseB_$name.log" 2>&1
  local rc=$?
  say "END $name exit=$rc"
}
until grep -q -E "PHASE_B_DONE|PHASE_B_FAILED" "$LOG" 2>/dev/null; do sleep 30; done
T0=runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt
D1=$(ls -d runs/D1_s42_LAe2e_2* 2>/dev/null | sort | tail -1)/checkpoints/epoch005.pt
LA=labels/validLA_LAe2e_la.npy
test -f "$D1" || { say "B3: MISSING $D1"; say "PHASE_B3_FAILED"; exit 1; }
step ftD1_H_la ft_distill.py --init "$D1" --fold H --labels "$LA" --alpha 0.2 --lr 1e-4 --name ftD1_H_la_LAe2e --fp16-pkg
step ftT0_H_la ft_distill.py --init "$T0" --fold H --labels "$LA" --alpha 0.2 --lr 1e-4 --name ftT0_H_la_LAe2e --fp16-pkg
step ftD1_H_hard ft_valid.py --init "$D1" --fold H --lr 1e-4 --name ftD1_H_hard --fp16-pkg
say "PHASE_B3_DONE"
