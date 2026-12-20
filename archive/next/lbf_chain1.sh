#!/usr/bin/env bash
# LBF test 1 (local RTX 4060, alongside the overnight lanes): T0 train-only base (H 0.6696; its direct-head
# scored-row fine-tune ftT0_H_lr1e4 = H 0.67357 / LB 0.65765) with the lattice hold head instead of the direct head.
#   stage 1: head only on the frozen T0 backbone, R scored-weighted, 3 epochs
#   stage 2: full fine-tune (backbone lr 1e-4 like ftT0_H_lr1e4, head lr 5e-4) from stage 1, 6 epochs
# Writes only runs/LBF*_<ts>/ and runs/lbf_chain1.log. Never exports or submits.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/lbf_chain1.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
T0=runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt
say "START LBF1_frozen"
"$PY" -B train_lbf.py --name LBF1_frozen_T0 --split H --init "$T0" --frozen --mode hold --epochs 3 --head-lr 2e-3 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf1_frozen.log 2>&1
say "END LBF1_frozen exit=$?"
CK=$(ls -d runs/LBF1_frozen_T0_2* | sort | tail -1)/checkpoints/epoch003.pt
[ -f "$CK" ] || { say "no stage-1 checkpoint"; exit 1; }
say "START LBF1_ft (init $CK)"
"$PY" -B train_lbf.py --name LBF1_ft_T0 --split H --init-head "$CK" --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf1_ft.log 2>&1
say "END LBF1_ft exit=$?"
say "CHAIN1_DONE"
