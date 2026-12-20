#!/usr/bin/env bash
# i0-only pilot (user-approved 2026-10-29): paired 2-epoch distilled pretrains, identical recipe/seed/data/labels to
# the deep-transition pilot control (DTP_ctrl_h128, 2026-10-27: H 0.66849 / 0.67068), H128 x 2, batch 32, train only.
#   I0P_i0only : train_distill.py --drop-cols 52:104   (i1 block zeroed in training and eval)
#   I0P_ctrl   : train_distill.py                      (fresh control, same code state)
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
COMMON="--no-include-valid --batch 32 --seed 42 --epochs 2 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none"
echo "[$(date +%T)] START I0P_i0only"
"$PY" -B train_distill.py --name I0P_i0only_h128 $COMMON --drop-cols 52:104 > runs/i0p_i0only.log 2>&1
echo "[$(date +%T)] END I0P_i0only exit=$?"
echo "[$(date +%T)] START I0P_ctrl"
"$PY" -B train_distill.py --name I0P_ctrl_h128 $COMMON > runs/i0p_ctrl.log 2>&1
echo "[$(date +%T)] END I0P_ctrl exit=$?"
grep -h -E "eval \(" runs/i0p_i0only.log runs/i0p_ctrl.log | cut -c1-140
echo "[$(date +%T)] I0P_DONE"
