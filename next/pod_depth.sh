#!/usr/bin/env bash
# Depth / length round (user-approved 2026-11-07, after the 3x256 scored LB 0.66366, new best).
# Both lanes = the LB recipe (train only, batch 64, lr 6e-4, 0.5 causal + 0.5 LA25 soft labels), then the
# LB-proven R fine-tune (H fold, lr 1e-4, default 6-epoch schedule; only epochs 2-3 get packaged).
#   lane L3e12: 3x256, 12-epoch pretrain instead of 7 (3x256 pretrain H still rising at e7)
#   lane L4   : 4x256, 7-epoch pretrain (platform time ~50 min projected: 3x256 38m47s x 1.29 local ratio)
# One RTX 5090: both lanes in parallel on GPU 0. A smoke run of the 4-layer pretrain + fine-tune goes first.
# usage (pod, from next/): nohup setsid bash pod_depth.sh < /dev/null > runs/depth.out 2>&1 &
# log runs/depth_chain.log: LANE_<tag>_DONE per lane, DEPTH_DONE at the end.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/depth_chain.log
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/depth_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --hidden 256 --lr 6e-4 --seed 42 --labels-causal labels/trainC_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none)

say "depth chain start: python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED (see /root/dl.log)"; say "DEPTH_DONE (failed)"; exit 1; }
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "DEPTH_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"

# smoke: 4-layer pretrain on 2 sequences + 2 fine-tune batches (the 3-layer path is already proven)
if step smoke_pre_L4 train_distill.py --name smoke_D256L4 "${COMMON[@]}" --layers 4 --max-train-seqs 2 --epochs 1 --batch 2 \
   && step smoke_ft_L4 ft_valid.py --init "$(latest smoke_D256L4)/checkpoints/epoch001.pt" --fold H --lr 1e-4 --epochs 1 \
        --max-batches 2 --name smoke_ftD256L4_H --no-export --base-cache none; then
  say "SMOKE_OK"
else
  say "SMOKE FAILED"; say "DEPTH_DONE (failed)"; exit 1
fi

lane() {
  local tag=$1 layers=$2 ep=$3
  local pre="D256${tag}_s42" ft="ftD256${tag}_H"
  if step "pre_$tag" train_distill.py --name "$pre" "${COMMON[@]}" --layers "$layers" --batch 64 --epochs "$ep"; then
    local ck
    ck="$(latest "$pre")/checkpoints/epoch$(printf %03d "$ep").pt"
    step "ft_$tag" ft_valid.py --init "$ck" --fold H --lr 1e-4 --name "$ft" --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
lane L3e12 3 12 &
sleep 90
lane L4 4 7 &
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "DEPTH_DONE"
