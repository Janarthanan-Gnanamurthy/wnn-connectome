#!/usr/bin/env bash
# Step 1 (user-approved 2026-11-12): self-adaptive-target fine-tune of the LB-best pretrain, laptop GPU, one job at a time.
# Same settings as the LB-best fine-tune (ftDBT_L3H320_H: lr 1e-4, 6 epochs, batch 32, u 0.1) + --self-beta.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
INIT=runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt
for B in 0.5 0.8; do
  T=ftSAT_b${B/./}_H
  say "START $T (self-beta $B, warm 1, ramp 1)"
  ../venv/Scripts/python.exe -u ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 6 --name $T --no-export \
    --base-cache none --self-beta $B --self-warm 1 --self-ramp 1 > runs/sat_20261112/$T.out 2>&1 \
    && say "DONE $T $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/${T}_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
    || say "FAILED $T"
done
say "SAT_DONE"
