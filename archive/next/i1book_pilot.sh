#!/usr/bin/env bash
# i1-BOOK-drop pilot (user-approved 2026-11-05). Feature ablation on the LB-best showed the i1 order book (cols 52..95:
# i1 bid/ask prices + volumes) carries ~0 signal (scrambling it: -0.001..+0.000 overall, +0.002..+0.004 on coarse ticks)
# while i1 TRADES (cols 96..103) matter. Paired 2-epoch H128x2 distilled pretrains, same recipe as i0_pilot.sh:
#   I1B_drop : train_distill.py --drop-cols 52:96   (i1 book zeroed in training and eval; i1 trades kept)
#   I1B_ctrl : train_distill.py                      (fresh control on today's code)
# Gate: drop - ctrl >= +0.002 on H at epoch 2 (paired).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
COMMON="--no-include-valid --batch 32 --seed 42 --epochs 2 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none"
echo "[$(date +%T)] START I1B_drop"
"$PY" -B train_distill.py --name I1B_drop_h128 $COMMON --drop-cols 52:96 > runs/i1b_drop.log 2>&1
echo "[$(date +%T)] END I1B_drop exit=$?"
echo "[$(date +%T)] START I1B_ctrl"
"$PY" -B train_distill.py --name I1B_ctrl_h128 $COMMON > runs/i1b_ctrl.log 2>&1
echo "[$(date +%T)] END I1B_ctrl exit=$?"
grep -h -E "eval \(" runs/i1b_drop.log runs/i1b_ctrl.log | cut -c1-140
echo "[$(date +%T)] I1B_DONE"
