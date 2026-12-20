#!/usr/bin/env bash
# Per-target specialist pilot (user request 2026-11-05: "train two separate models each for t0 and t1 and combine").
# Same recipe as i1book_pilot.sh / i0_pilot.sh (2-epoch H128x2 distilled pretrain, seed 42, train only); the only
# change is the loss: --target-weights 2,0 (t0 only) or 0,2 (t1 only) via softlabels.compute_loss_soft.
# Combined prediction = t0 from TGT0, t1 from TGT1; compared with the shared control runs/I1B_ctrl_h128_* (same recipe,
# reproduces the Oct-29 control bit for bit). Gate: combined - control >= +0.002 on H at epoch 2 (paired).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
COMMON="--no-include-valid --batch 32 --seed 42 --epochs 2 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none"
echo "[$(date +%T)] START TGT0"
"$PY" -B train_distill.py --name TGT0_only_h128 $COMMON --target-weights 2,0 > runs/tgt0.log 2>&1
echo "[$(date +%T)] END TGT0 exit=$?"
echo "[$(date +%T)] START TGT1"
"$PY" -B train_distill.py --name TGT1_only_h128 $COMMON --target-weights 0,2 > runs/tgt1.log 2>&1
echo "[$(date +%T)] END TGT1 exit=$?"
grep -h -E "eval \(" runs/tgt0.log runs/tgt1.log | cut -c1-140
echo "[$(date +%T)] TGT_DONE"
