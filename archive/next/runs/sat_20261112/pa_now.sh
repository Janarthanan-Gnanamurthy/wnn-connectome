#!/usr/bin/env bash
# 2026-11-12 user: "yes start the previous-level finetune now in parallel" -- runs beside step 1 (both ~2.4 GB VRAM).
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
T=ftPA_03_H
say "START $T (prev-aux 0.3, in parallel with step 1)"
../venv/Scripts/python.exe -u ft_valid.py --init runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt --fold H \
  --lr 1e-4 --epochs 6 --name $T --no-export --base-cache none --prev-aux 0.3 > runs/sat_20261112/$T.out 2>&1 \
  && say "DONE $T $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/${T}_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  || say "FAILED $T"
say "PA_DONE"
