#!/usr/bin/env bash
# 2026-11-15 last day, ~15:05 UTC (user: "I want to try this siamese architecture with GRU", arXiv 2505.22678).
# SIAMESE-INSTRUMENT GRU (nextlib.SiameseGRU, train_distill.py --siam-layers N): shared input projection + N weight-tied
# tower blocks (hidden/2 per instrument), then dense fusion blocks. The paper's branches are the bid and ask sides; that
# split is not recoverable from the anonymised columns (mirror check 2026-11-05), the two instruments share one layout.
# Recipe = the LB-best pretrain exactly (soft labels trainBig2 + LAe2e, 7 ep, batch 64, dropout 0.10, wd 0.01) + Siamese:
#   SIA320: 3x320, 1 tower block  (towers 160)  lr 6e-4    control DBT_L3H320 e1-e7 0.67299/0.67547/0.67603/0.67641/
#           0.67640/0.67653/0.67662, ft e2 0.68034 / NF 0.60570; dense-equivalent = LB-best format (42 min)
#   SIB448: 3x448, 2 tower blocks (towers 224)  lr 4.3e-4  ~2.5M params (= dense 3x320); dense cost of a 3x448
# Each lane: pretrain -> siam_to_dense.py (EMA weights, exact dense equivalent, self-checked) -> LB-best ft on the DENSE
# model (stop after 3). Log runs/siam_chain.log (SIAM_DONE).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/siam_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "SIAM_START lanes SIA320 (1 tower block) + SIB448 (2 tower blocks), LB-best soft-label recipe"
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 0.0 --no-export --base-cache none --batch 64)
lane() {   # tag siam_layers hidden lr
  local tag=$1 siam=$2 hidden=$3 lr=$4
  local pre="DSIAM_${tag}_s42"
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" --siam-layers "$siam" --hidden "$hidden" --layers 3 --wd 0.01 \
       --lr "$lr" --epochs 7 --dropout 0.10 > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    if python3 siam_to_dense.py "$d/checkpoints/epoch007.pt" "$d/checkpoints/epoch007_dense.pt" > runs/laba_conv_${tag}_try1.log 2>&1; then
      say "CONV_${tag}_OK $(head -1 runs/laba_conv_${tag}_try1.log | sed -E 's/.*(max .diff. [0-9.e+-]+).*/\1/')"
      python3 -u ft_valid.py --init "$d/checkpoints/epoch007_dense.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
        --name "ftDSIAM_${tag}_H" --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 \
        && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
    else
      say "CONV_${tag}_FAILED (runs/laba_conv_${tag}_try1.log)"
    fi
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane SIA320 1 320 6e-4 &
p1=$!; sleep 45
lane SIB448 2 448 4.3e-4 &
p2=$!
wait $p1 $p2
say "SIAM_DONE"
