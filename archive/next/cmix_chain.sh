#!/usr/bin/env bash
# Coarse MIX (user 2026-11-07: "train the model capture coarse tick performance"): ALL-CLASS 2x128 D1 recipe + the coarse
# joint (t0, t1) tick-pair head, output = P(coarse) x joint readout + (1 - P(coarse)) x head_direct, P(coarse) from a
# tick-class head (test-time valid). M1: D1 pretrain -> fine-tune with the heads. M2: pretrain with the heads -> fine-tune.
# Log runs/cmix_20261107/chain.log (CMIX_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/cmix_20261107
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
FT=(--fold H --lr 1e-4 --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42
    --base-cache none --no-export --coarse-mix)
run() { local name=$1; shift; say "START $name"; OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "$D/$name.log" 2>&1; say "END $name exit=$?"; }
run M1_ft ft_valid.py --init runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt "${FT[@]}" --name ftCMIX_ft_H
run M2_pre train_distill.py --name CMIX_s42 --no-include-valid --batch 32 --seed 42 --epochs 5 \
    --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --coarse-mix
p=$(ls -d runs/CMIX_s42_2* | sort | tail -1)
run M2_ft ft_valid.py --init "$p/checkpoints/epoch005.pt" "${FT[@]}" --name ftCMIX_pre_H
OMP_NUM_THREADS=4 "$PY" -B cmix_report.py > "$D/REPORT.txt" 2>&1
say "report exit=$?"
cat "$D/REPORT.txt" >> "$LOG"
say "CMIX_DONE"
