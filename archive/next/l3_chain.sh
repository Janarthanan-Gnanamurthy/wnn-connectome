#!/usr/bin/env bash
# 3x256 GRU (user-approved 2026-10-27): the LB-0.66235 recipe with --layers 3, nothing else changed.
#   1. pretrain  = D256_s42 command (train only, batch 64, lr 6e-4, 7 epochs, 0.5 causal4 + 0.5 LA25 labels) + --layers 3
#   2. fine-tune = ftD256_H command (H fold, lr 1e-4, 6 epochs, chunk 1000) from the pretrain's epoch 7
# References (2x256): pretrain H 0.6711/0.6737/0.6749/0.6755/0.6753/0.6758/0.6760; fine-tune 0.6768/0.6792/0.67979/...
# Gate: fine-tuned best epoch >= 0.6818 (+0.002) -> packaging (engine2 / 3-layer engine) and an upload decision.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
echo "[$(date +%T)] START L3_pretrain"
"$PY" -B train_distill.py --name D256L3_s42 --no-include-valid --hidden 256 --layers 3 --batch 64 --lr 6e-4 --epochs 7 \
    --seed 42 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 \
    --alpha 0.0 --no-export --base-cache none > runs/l3_pretrain.log 2>&1
rc=$?
echo "[$(date +%T)] END L3_pretrain exit=$rc"
PRE=$(ls -d runs/D256L3_s42_* | sort | tail -n 1)
CK=$PRE/checkpoints/epoch007.pt
if [ $rc -ne 0 ] || [ ! -f "$CK" ]; then echo "[$(date +%T)] no $CK, stopping"; echo "[$(date +%T)] L3_DONE"; exit 1; fi
echo "[$(date +%T)] START L3_ft from $CK"
"$PY" -B ft_valid.py --init "$CK" --fold H --lr 1e-4 --name ftD256L3_H --no-export --base-cache none > runs/l3_ft.log 2>&1
echo "[$(date +%T)] END L3_ft exit=$?"
grep -h -E "eval \(" runs/l3_pretrain.log runs/l3_ft.log | cut -c1-140
echo "[$(date +%T)] L3_DONE"
