#!/usr/bin/env bash
# 2026-11-15 last day, ~16:15 UTC (user: "test the siamese model on soft labels with low/no regularization to see how
# it's any better ... using the same loss and objective will not lead to anything different").
# SIAMESE-INSTRUMENT GRU, 3x320, 1 weight-tied tower block (towers 160), on the LB-best SOFT labels (trainBig2 + LAe2e),
# the LB-best light regularisation (dropout 0.10, wd 0.01, NO AWD), 7 epochs, lr 6e-4, batch 64:
#   SIA320: the LB-best loss unchanged                       -> differs from the LB-best ONLY by the Siamese structure
#   SIC320: the same + a CORRELATION-FIRST objective (--lambda-corr 1.0 instead of 0.15: the |y|-weighted Pearson term,
#           i.e. the competition metric itself, carries about as much of the loss as the squared error) -> same head, so
#           it ships with the existing engine. Only 0 and 0.15 were ever tested for this weight (0.15 won).
# Control (dense 3x320, same recipe): pretrain H e1-e7 0.67299/0.67547/0.67603/0.67641/0.67640/0.67653/0.67662,
# ft e2 0.68034 / non-fine 0.60570.
# Each lane: pretrain -> siam_to_dense.py (exact dense equivalent) -> LB-best ft on the dense model (stop after 3).
# Log runs/siams_chain.log (SIAMS_DONE).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/siams_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "SIAMS_START lanes SIA320 (LB-best loss) + SIC320 (lambda-corr 1.0), soft labels, dropout 0.10, no AWD, 7 epochs"
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 0.0 --no-export --base-cache none --batch 64)
lane() {   # tag -- extra pretrain args...
  local tag=$1; shift
  local pre="DSIAMS_${tag}_s42"
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" --siam-layers 1 --hidden 320 --layers 3 --wd 0.01 --lr 6e-4 \
       --epochs 7 --dropout 0.10 "$@" > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    if python3 siam_to_dense.py "$d/checkpoints/epoch007.pt" "$d/checkpoints/epoch007_dense.pt" > runs/laba_conv_${tag}_try1.log 2>&1; then
      say "CONV_${tag}_OK $(head -1 runs/laba_conv_${tag}_try1.log | sed -E 's/.*(max .diff. [0-9.e+-]+).*/\1/')"
      python3 -u ft_valid.py --init "$d/checkpoints/epoch007_dense.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
        --name "ftDSIAMS_${tag}_H" --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 \
        && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
    else
      say "CONV_${tag}_FAILED (runs/laba_conv_${tag}_try1.log)"
    fi
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane SIA320 &
p1=$!; sleep 45
lane SIC320 --lambda-corr 1.0 &
p2=$!
wait $p1 $p2
say "SIAMS_DONE"
