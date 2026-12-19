#!/usr/bin/env bash
# Step 1 coarse specialist (user 2026-11-07: "yes run step 1 ... write something special for the coarse ticks").
# 2x128, coarse (tick 0.657) sequences only; control D1. Arms: 1c D1 pretrain -> coarse-only ft; 1a coarse-only pretrain
# with the joint (t0, t1) tick-pair head + score-optimal readout -> coarse ft; 1b the same with the plain head.
# Log runs/coarse_20261107/chain.log (COARSE_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/coarse_20261107
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
FT=(--fold H --lr 1e-4 --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42
    --base-cache none --no-export --only-class 3)
PRE=(--no-include-valid --batch 32 --seed 42 --epochs 5 --labels-causal labels/trainC_causal_mean.npy
     --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --only-class 3)
run() { local name=$1; shift; say "START $name"; OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "$D/$name.log" 2>&1; say "END $name exit=$?"; }
say "STEP1 start"
run 1c ft_valid.py --init runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt "${FT[@]}" --name ftCO_1c_H
run 1a_pre train_distill.py --name CO_1a_s42 "${PRE[@]}" --coarse-joint
p=$(ls -d runs/CO_1a_s42_2* | sort | tail -1)
run 1a_ft ft_valid.py --init "$p/checkpoints/epoch005.pt" "${FT[@]}" --coarse-joint --name ftCO_1a_H
run 1b_pre train_distill.py --name CO_1b_s42 "${PRE[@]}"
p=$(ls -d runs/CO_1b_s42_2* | sort | tail -1)
run 1b_ft ft_valid.py --init "$p/checkpoints/epoch005.pt" "${FT[@]}" --name ftCO_1b_H
OMP_NUM_THREADS=4 "$PY" -B coarse_report.py > "$D/REPORT.txt" 2>&1
say "report exit=$?"
cat "$D/REPORT.txt" >> "$LOG"
say "COARSE_DONE"
