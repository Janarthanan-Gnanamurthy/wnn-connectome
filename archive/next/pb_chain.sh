#!/usr/bin/env bash
# Pure batch-Pearson pretrain (user 2026-11-07: "try the pure batch pearson pretrain after the chain!").
# Waits for the G3 chain (ADP_DONE) so only one GPU job runs. D1 recipe (2x128, soft-label pretrain 5 ep, ft 6 ep,
# ft seed 42) with the pretrain's output loss = pooled batch Pearson (bpearson.py: memory ~20 chunks, gradient
# rescaled to chunk scale, scale/offset anchor 0.1) instead of level MSE + per-chunk Pearson. Each pretrain gets the
# standard fine-tune (primary) and a batch-Pearson fine-tune (secondary). Seeds 42 / 43 vs D1 / C43.
# Log runs/pb_20261107/chain.log (end marker PB_DONE). Report pb_report.py.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/pb_20261107
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
say "waiting for the G3 chain (ADP_DONE)"
until grep -q ADP_DONE runs/adapter_20261107/chain.log 2>/dev/null; do sleep 60; done
while nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader 2>/dev/null | grep -qi python; do sleep 30; done
say "G3 chain done, GPU free"
run() { local name=$1; shift; say "START $name"; OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "$D/$name.log" 2>&1; say "END $name exit=$?"; }
PRE=(--no-include-valid --batch 32 --epochs 5 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 0.0 --no-export)
FT=(--fold H --lr 1e-4 --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42
    --base-cache none --no-export)
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
for S in 42 43; do
  run PB${S}_pre bpearson.py --entry pre --name PB$S --seed $S "${PRE[@]}"
  run PB${S}_ft ft_valid.py --init "$(latest PB$S)/checkpoints/epoch005.pt" "${FT[@]}" --name ftPB${S}_H
  run PB${S}_ftp bpearson.py --entry ft --init "$(latest PB$S)/checkpoints/epoch005.pt" "${FT[@]}" --name ftPB${S}p_H
  OMP_NUM_THREADS=4 "$PY" -B pb_report.py > "$D/REPORT_s$S.txt" 2>&1; cat "$D/REPORT_s$S.txt" >> "$LOG"
done
say "PB_DONE"
