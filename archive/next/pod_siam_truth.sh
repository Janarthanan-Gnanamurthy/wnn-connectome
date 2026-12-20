#!/usr/bin/env bash
# 2026-11-15 last day, ~15:12 UTC (user: "write a script to properly train those models on True labels ... I want to see
# if at least those SIA models are able to capture the target distributions").
# SIAMESE-INSTRUMENT GRU (nextlib.SiameseGRU) trained on the TRUE targets only (--alpha 1.0, no teacher labels):
#   SIT320: 3x320, 1 weight-tied tower block  (towers 160), lr 6e-4
#   SIT448: 3x448, 2 weight-tied tower blocks (towers 224), lr 4.3e-4
# Truth-only needs recurrent regularisation (without it the 3x416 peaked at epoch 5 and fell), so both lanes use the
# medium AWD setting of T416 / L416m: dropout 0.25, wd 0.05, weight-drop 0.3, locked output dropout, input dropout 0.1.
# EPOCHS epochs (default 12), cosine, batch 64. Every epoch saves checkpoints/epochNNN.pt and the held-out predictions
# oof/ema_epochNN_pred.npy (256 H sequences x 20,000 rows) -> the target-distribution check (dist_check.py) can run on
# any epoch while training continues.
# After the last epoch: siam_to_dense.py (exact dense equivalent, self-checked) -> LB-best fine-tune on the dense model
# (stop after 3). Log runs/siamt_chain.log (SIAMT_DONE).
# Dense truth-only references on H: TR416 (no AWD) e1-e7 0.6621/0.6674/0.6712/0.6733/0.6742/0.6733/0.6694;
# T416 (AWD medium, 10 ep) e1-e5 0.6585/0.6655/0.6684/0.6703/0.6712; L416m (AWD medium, 28 ep) e1-e3 0.6550/0.6628/0.6666.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/siamt_chain.log
EPOCHS=${EPOCHS:-12}
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "SIAMT_START lanes SIT320 (1 tower block) + SIT448 (2 tower blocks), TRUE targets only, AWD medium, $EPOCHS epochs"
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 1.0 --no-export --base-cache none --batch 64)
AWD=(--wdrop 0.3 --locked-drop --in-drop 0.1 --dropout 0.25 --wd 0.05)
lane() {   # tag siam_layers hidden lr
  local tag=$1 siam=$2 hidden=$3 lr=$4
  local pre="DSIAMT_${tag}_s42"
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" "${AWD[@]}" --siam-layers "$siam" --hidden "$hidden" --layers 3 \
       --lr "$lr" --epochs "$EPOCHS" > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    local ck; ck=$(printf "%s/checkpoints/epoch%03d" "$d" "$EPOCHS")
    if python3 siam_to_dense.py "$ck.pt" "${ck}_dense.pt" > runs/laba_conv_${tag}_try1.log 2>&1; then
      say "CONV_${tag}_OK $(head -1 runs/laba_conv_${tag}_try1.log | sed -E 's/.*(max .diff. [0-9.e+-]+).*/\1/')"
      python3 -u ft_valid.py --init "${ck}_dense.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
        --name "ftDSIAMT_${tag}_H" --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 \
        && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
    else
      say "CONV_${tag}_FAILED (runs/laba_conv_${tag}_try1.log)"
    fi
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane SIT320 1 320 6e-4 &
p1=$!; sleep 45
lane SIT448 2 448 4.3e-4 &
p2=$!
wait $p1 $p2
say "SIAMT_DONE"
