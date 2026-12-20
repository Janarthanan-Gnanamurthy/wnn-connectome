#!/usr/bin/env bash
# Deep-transition GRU pilot (user-approved 2026-10-27): paired 2-epoch runs, identical recipe/seed/data/labels
# (the LB-best distillation labels), H128 x 2 layers, batch 32, train.parquet only, eval on H each epoch.
#   control : train_distill.py            (stock model)
#   DT2     : train_dt.py, DT_DEPTH=2      (two tied nonlinear micro-steps per row)
# Gate at epoch 2: dH >= +0.003 go (scale to 2x256), +0.001..0.003 ambiguous, < +0.001 kill.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
COMMON="--no-include-valid --batch 32 --seed 42 --epochs 2 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none"
echo "[$(date +%T)] START DTP_ctrl"
"$PY" -B train_distill.py --name DTP_ctrl_h128 $COMMON > runs/dtp_ctrl.log 2>&1
echo "[$(date +%T)] END DTP_ctrl exit=$?"
echo "[$(date +%T)] START DTP_dt2"
DT_DEPTH=2 "$PY" -B train_dt.py --name DTP_dt2_h128 $COMMON > runs/dtp_dt2.log 2>&1
echo "[$(date +%T)] END DTP_dt2 exit=$?"
grep -h -E "eval \(" runs/dtp_ctrl.log runs/dtp_dt2.log | cut -c1-140
echo "[$(date +%T)] DTP_DONE"
