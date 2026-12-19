#!/usr/bin/env bash
# G3 (user 2026-11-07: "do this"): shared head + small per-tick-class corrections (zero-init, L2 0.2), routed by a
# tick-class head; D1 recipe (2x128, pretrain 5 ep + ft 6 ep, ft seed 42). Seeds 42 and 43 + a matched D1-recipe seed-43
# control trained here (same code / machine). Robust report: adapter_report.py. Log runs/adapter_20261107/chain.log (ADP_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/adapter_20261107
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
run() { local name=$1; shift; say "START $name"; OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "$D/$name.log" 2>&1; say "END $name exit=$?"; }
PRE=(--no-include-valid --batch 32 --epochs 5 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 0.0 --no-export)
FT=(--fold H --lr 1e-4 --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42
    --base-cache none --no-export)
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
run ADP42_pre train_distill.py --name ADP42 --seed 42 "${PRE[@]}" --adapter-heads
run ADP42_ft ft_valid.py --init "$(latest ADP42)/checkpoints/epoch005.pt" "${FT[@]}" --adapter-heads --name ftADP42_H
OMP_NUM_THREADS=4 "$PY" -B adapter_report.py > "$D/REPORT_interim.txt" 2>&1; cat "$D/REPORT_interim.txt" >> "$LOG"
run ADP43_pre train_distill.py --name ADP43 --seed 43 "${PRE[@]}" --adapter-heads
run ADP43_ft ft_valid.py --init "$(latest ADP43)/checkpoints/epoch005.pt" "${FT[@]}" --adapter-heads --name ftADP43_H
run C43_pre train_distill.py --name C43 --seed 43 "${PRE[@]}"
run C43_ft ft_valid.py --init "$(latest C43)/checkpoints/epoch005.pt" "${FT[@]}" --name ftC43_H
OMP_NUM_THREADS=4 "$PY" -B adapter_report.py > "$D/REPORT.txt" 2>&1
say "report exit=$?"
cat "$D/REPORT.txt" >> "$LOG"
say "ADP_DONE"
