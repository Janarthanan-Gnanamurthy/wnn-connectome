#!/usr/bin/env bash
# Overnight v8 (10:30). The W256LA50 fine-tune on R reached H 0.6784, against 0.6798 for the LB-0.66235 model, so its
# all-valid fine-tune was dropped. Remaining queue, one GPU job at a time, never submits:
#  1. session b1's lattice-head fine-tune LBF1_ft_T0 (exact command as requested, log runs/lbf1_ft.log)
#  2. ftD256LA25_final6: the LB-0.66235 recipe (pretrain D256_s42 epoch 7, hard fine-tune lr 1e-4, 6-epoch schedule) on ALL
#     1,873 valid sequences; package epoch 3 (as on the LB) or the epoch 2-6 soup (equal on H for the R version)
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/overnight.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
run1() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/on_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
step() { local name=$1; shift; run1 "$name" "$@" && return 0; say "RETRY $name in 60s"; sleep 60; run1 "$name" "$@"; }
say "overnight v8: ftW256LA50_final dropped (LA50 wide ft H 0.6784 < 0.6798); next: b1 LBF job -> ftD256LA25_final6"

say "START LBF1_ft_T0 (session b1 job)"
"$PY" -B train_lbf.py --name LBF1_ft_T0 --split H --init-head runs/LBF1_frozen_T0_20261027_051536/checkpoints/epoch001.pt \
    --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 --lambda-ce 0.1 --sigma 0.75 > runs/lbf1_ft.log 2>&1
say "END LBF1_ft_T0 exit=$?"

step ftD256LA25_final6 ft_valid.py --init runs/D256_s42_20261027_032829/checkpoints/epoch007.pt --final --lr 1e-4 --epochs 6 \
    --name ftD256LA25_final6 --no-export
say "OVERNIGHT_DONE"
