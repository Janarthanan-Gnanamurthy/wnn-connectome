#!/usr/bin/env bash
# Block round 2 (user-approved 2026-11-08), from the gap analysis (analyze_gap.py): the LB has risen when TRAIN FIT improved
# with H holding; 3x384 lrgate fit train best but OVERFIT (H dropped), 3x384 resscale UNDERFIT (scale init 0.1).
#   LGD2: 3x384 lrgate, pretrain dropout 0.2 (was 0.1)        -> keep the fit, stop the overfitting
#   RSI1: 3x384 resscale, residual scale init 1.0 (was 0.1)   -> let the layers contribute from the start
# Everything else = the LB-0.66505 recipe (trainBig2 causal + LAe2e look-ahead, w_la 0.5, 7-epoch pretrain, batch 64,
# lr 6e-4; R fine-tune lr 1e-4 (default dropout), epoch 2 packaged as int8). Lanes in parallel on GPU 0.
# usage (pod, from next/):  nohup setsid bash pod_blk2.sh < /dev/null > runs/blk.out 2>&1 &
# log runs/blk_chain.log: LANE_<tag>_DONE per lane, BLK_DONE at the end. Run names DBLK_<tag>_s42 / ftDBLK_<tag>_H.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/blk_chain.log
LANES=${LANES:-"LGD2:lrgate:0.2:0.1 RSI1:resscale:0.1:1.0"}      # tag:block:pretrain dropout:resscale init
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/blk_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --hidden 384 --layers 3 --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none)

say "blk2 chain start (lanes: $LANES): python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED"; say "BLK_DONE (failed)"; exit 1; }
for f in labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "BLK_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"

for spec in $LANES; do
  IFS=: read -r tag blk dp rsi <<< "$spec"
  if RESSCALE_INIT=$rsi step "smoke_pre_$tag" train_distill.py --name "smoke_DBLK_$tag" "${COMMON[@]}" --block "$blk" --dropout "$dp" \
       --max-train-seqs 2 --epochs 1 --batch 2 \
     && step "smoke_ft_$tag" ft_valid.py --init "$(latest "smoke_DBLK_$tag")/checkpoints/epoch001.pt" --fold H --lr 1e-4 --epochs 1 \
          --max-batches 2 --name "smoke_ftDBLK_${tag}_H" --no-export --base-cache none; then
    say "SMOKE_OK_$tag"
  else
    say "SMOKE FAILED ($tag)"; say "BLK_DONE (failed)"; exit 1
  fi
done

lane() {
  local tag=$1 blk=$2 dp=$3 rsi=$4
  local pre="DBLK_${tag}_s42" ft="ftDBLK_${tag}_H"
  if RESSCALE_INIT=$rsi step "pre_$tag" train_distill.py --name "$pre" "${COMMON[@]}" --block "$blk" --dropout "$dp" --batch 64 --epochs 7; then
    step "ft_$tag" ft_valid.py --init "$(latest "$pre")/checkpoints/epoch007.pt" --fold H --lr 1e-4 --name "$ft" \
      --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
for spec in $LANES; do
  IFS=: read -r tag blk dp rsi <<< "$spec"
  lane "$tag" "$blk" "$dp" "$rsi" &
  sleep 60
done
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "BLK_DONE"
