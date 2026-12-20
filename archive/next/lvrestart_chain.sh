#!/usr/bin/env bash
# Warm restart of the 10-epoch hypersphere fine-tune (user request "continue the training"): resume epoch 10 (EMA weights +
# its AdamW moments), 5 more epochs, peak lr 3e-5 (a third of the original), cosine to the floor, seed 43, H held out.
cd /d/wnn_connectome_starterpack/next || exit 1
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=runs/lv_20261104/chain_restart.log
echo "[$(date +%F' '%T)] START ftLVproto10r_H" >> $LOG
../venv/Scripts/python.exe -B ft_valid.py --init runs/ftLVproto10_H_20261105_001343/checkpoints/epoch010.pt --fold H --lr 3e-5 \
    --epochs 5 --seed 43 --lambda-level 1.0 --name ftLVproto10r_H --no-export --base-cache none > runs/lv_20261104/ftLVproto10r_H.log 2>&1
echo "[$(date +%F' '%T)] END ftLVproto10r_H exit=$?" >> $LOG
echo "[$(date +%F' '%T)] RESTART_DONE" >> $LOG
