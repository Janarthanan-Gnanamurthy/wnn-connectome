#!/usr/bin/env bash
# Queued 2026-11-12 (user: "yes queue it"): previous-level aux-head fine-tune of the LB-best pretrain, starts after
# step 1 (SAT_DONE in chain.log) so only one GPU job runs at a time. Same recipe as the LB-best ft + --prev-aux 0.3.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
until grep -q SAT_DONE $L 2>/dev/null; do sleep 30; done
T=ftPA_03_H
say "START $T (prev-aux 0.3)"
../venv/Scripts/python.exe -u ft_valid.py --init runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt --fold H \
  --lr 1e-4 --epochs 6 --name $T --no-export --base-cache none --prev-aux 0.3 > runs/sat_20261112/$T.out 2>&1 \
  && say "DONE $T $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/${T}_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  || say "FAILED $T"
say "PA_DONE"
