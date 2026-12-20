#!/usr/bin/env bash
# Checkpoint 3 of the instrument-swap recipe (research/clean_v2_20261111/DESIGN.md) on the user's RTX 5090 pod
# gentle-raven-a4 (user 2026-11-11: "I have created a 5090 pod. so make the most use of it!").
# Same hardware + batch 64 + lr 6e-4 as the LB-best pretrain (DBT_L3H320, 5090) -> the LB-best pretrain is the control.
#   1. dataset (dl.sh, DL_DONE)
#   2. a6 rebuild of i1 (CPU, iswap_build_a6.py) || real labels trainBig2 + trainLA_LAe2e regenerated on the GPU
#   3. swapped labels trainSWAP (GPU, write_labels_swap.py)
#   4. four lanes side by side (4-way GPU share): S320 / S320F / S416 / S416F, each 7-ep pretrain then ft on R (e1-3)
#   5. eval_all_valid.py on the four pretrains + the LB-best pretrain in one pass (non-fine all-valid = the gate)
# Log: runs/iswap_chain.log (LANE_<tag>_DONE per lane, ISWAP_DONE at the end).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/iswap_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
fail() { say "FAILED: $*"; say "ISWAP_DONE"; exit 1; }
say "START"

until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || fail "dataset download"
say "dataset ok"

T3=runs/D256L3_s42_20261027_200905/checkpoints/epoch007.pt
T4=runs/D256L4_s42_20261107_212944/checkpoints/epoch007.pt
LA=runs/LAe2e_s44_20261027_000640/checkpoints/epoch005.pt
python -u iswap_build_a6.py 8 > runs/build_a6.log 2>&1 &
pA=$!
( python -u write_labels.py --kind train --groups all --out-dir labels --tag trainBig2 --batch 32 --causal $T3 $T4 \
    > runs/lab_big2.log 2>&1 \
  && python -u write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LAe2e --batch 32 --la $LA \
    > runs/lab_la.log 2>&1 ) &
pB=$!
wait $pA; grep -q "^DONE" runs/build_a6.log || fail "a6 rebuild (runs/build_a6.log)"
say "a6 ok: $(grep '^DONE' runs/build_a6.log)"
python -u write_labels_swap.py --groups all > runs/lab_swap.log 2>&1 || fail "swap labels (runs/lab_swap.log)"
say "swap labels ok"
wait $pB || fail "real labels (runs/lab_big2.log / lab_la.log)"
say "real labels ok: $(md5sum labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy | awk '{print $1}' | tr '\n' ' ')"

COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --labels-causal-swap labels/trainSWAP_causal_mean.npy
        --labels-la-swap labels/trainSWAP_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none --batch 64 --epochs 7)
lane() {
  local tag=$1; shift
  local pre=ISW_${tag}_s42
  say "PRE_${tag}_START $*"
  python -u train_distill.py --name "$pre" "${COMMON[@]}" "$@" > runs/pre_$tag.log 2>&1 || { say "PRE_${tag}_FAILED"; return 1; }
  local d; d=$(latest "$pre")
  say "PRE_${tag}_DONE $(grep -E 'epoch 7 eval' "$d/log.txt" | sed -E 's/.*WP ([0-9.]+).*/H \1/')"
  python -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
    --name "ftISW_${tag}_H" --no-export --base-cache none > runs/ft_$tag.log 2>&1 || { say "FT_${tag}_FAILED"; return 1; }
  local f; f=$(latest "ftISW_${tag}_H")
  say "LANE_${tag}_DONE ft H: $(grep -E 'epoch [0-9]+ eval' "$f/log.txt" | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
}
lane S320  --hidden 320 --layers 3 --swap-frac 0.5 &
sleep 30
lane S320F --hidden 320 --layers 3 --swap-frac 1.0 &
sleep 30
lane S416  --hidden 416 --layers 3 --swap-frac 0.5 --dropout 0.2 &
sleep 30
lane S416F --hidden 416 --layers 3 --swap-frac 1.0 --dropout 0.2 &
wait
say "LANES_DONE"

CK=()
for t in S320 S320F S416 S416F; do
  d=$(latest "ISW_${t}_s42")
  [ -f "$d/checkpoints/epoch007.pt" ] && CK+=(--ckpt "$t=$d/checkpoints/epoch007.pt=iswap $t")
done
python -u eval_all_valid.py --out runs/allvalid_iswap --models L3H320_big2 "${CK[@]}" > runs/allvalid_iswap.out 2>&1 \
  && say "ALLVALID_DONE" || say "ALLVALID_FAILED (runs/allvalid_iswap.out)"
say "ISWAP_DONE"
