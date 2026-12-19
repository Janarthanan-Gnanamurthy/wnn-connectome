#!/usr/bin/env bash
# Phase A of the label pipeline: train-only teachers, one GPU job at a time.
#   A1_s42  : CoLA (co-trained look-ahead teacher, K=25, stop-gradient, alpha 1->0.5) -> look-ahead teacher + CoLA student
#   T0_s43  : causal teacher, same recipe as T0 (seed 43)
#   Tms_s11 : causal teacher, multiscale EMA inputs 0.1/0.01/0.002
#   Traw_s12: causal teacher, raw_std inputs, plain GRU blocks, no norms, wmse_pearson loss
# T0 (seed 42) already exists: runs/T0_trainonly_s42_20261026_193451. Writes only new runs/ dirs + logs.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseA_chain.log
run() {
  local name=$1; shift
  echo "[$(date +%T)] START $name" >> "$LOG"
  "$PY" -B "$@" > "runs/phaseA_$name.log" 2>&1
  local rc=$?
  echo "[$(date +%T)] END $name exit=$rc" >> "$LOG"
}
run A1_s42 train_cola.py --name A1_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --gamma 0 --alpha-final 0.5 --alpha-ramp-epochs 1 --teacher-lr 1e-3 --K 25 --fp16-pkg
run T0_s43 train_member.py --name T0_trainonly_s43 --no-include-valid --batch 32 --seed 43 --fp16-pkg
run Tms_s11 train_member.py --name Tms_trainonly_s11 --no-include-valid --batch 32 --seed 11 --input multiscale --ema-alphas 0.1,0.01,0.002 --fp16-pkg
run Traw_s12 train_member.py --name Traw_trainonly_s12 --no-include-valid --batch 32 --seed 12 --input raw_std --block plain --no-in-norm --no-out-norm --loss wmse_pearson --fp16-pkg
echo "[$(date +%T)] PHASE_A_DONE" >> "$LOG"
