#!/usr/bin/env bash
# Group heads (user 2026-11-07: "try the separate regression output per tick group"): ALL-CLASS 2x128 D1 recipe with
# one regression head per tick class, blended by a tick-class head (test-time valid); heads start as copies of
# head_direct. G1: D1 pretrain -> fine-tune with the heads. G2: pretrain with the heads -> fine-tune. Control D1.
# Log runs/grp_20261107/chain.log (GRP_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/grp_20261107
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
FT=(--fold H --lr 1e-4 --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42
    --base-cache none --no-export --group-heads)
run() { local name=$1; shift; say "START $name"; OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "$D/$name.log" 2>&1; say "END $name exit=$?"; }
run G1_ft ft_valid.py --init runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt "${FT[@]}" --name ftGRP_ft_H
run G2_pre train_distill.py --name GRP_s42 --no-include-valid --batch 32 --seed 42 --epochs 5 \
    --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --group-heads
p=$(ls -d runs/GRP_s42_2* | sort | tail -1)
run G2_ft ft_valid.py --init "$p/checkpoints/epoch005.pt" "${FT[@]}" --name ftGRP_pre_H
OMP_NUM_THREADS=4 "$PY" -B grp_report.py > "$D/REPORT.txt" 2>&1
say "report exit=$?"
cat "$D/REPORT.txt" >> "$LOG"
say "GRP_DONE"
