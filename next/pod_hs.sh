#!/usr/bin/env bash
# 'Hold & Strike' round (event-driven two-speed GRU, nextlib.TwoSpeedGRU; user-approved build 2026-11-08, run when the
# user says so). Recipe = the LB-0.66505 3x320 recipe (trainBig2 causal + LAe2e look-ahead labels, w_la 0.5, 7-epoch
# pretrain, batch 64, lr 6e-4, dropout 0.1; R fine-tune lr 1e-4, epoch 2 judged), only the architecture changes:
#   HS1: fast 2x256 highway every row + slow 3x512 highway on marker rows  (~0.89x the 3x320's MACs/row, ~3x params)
#   HS2: fast 3x256 highway every row + slow 3x384 highway on marker rows  (~0.91x; stronger fast lane)
# Judged like the gap analysis: train fit (training loss vs TRUE targets) better than the 3x320's 0.5038 with H holding.
# usage (pod, from next/):  nohup setsid bash pod_hs.sh < /dev/null > runs/hs.out 2>&1 &
# log runs/hs_chain.log: LANE_<tag>_DONE per lane, HS_DONE at the end. Run names DHS_<tag>_s42 / ftDHS_<tag>_H.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/hs_chain.log
LANES=${LANES:-"HS1:2:256:3:512 HS2:3:256:3:384"}      # tag:fast layers:fast width:slow layers:slow width
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/hs_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none)

say "hs chain start (lanes: $LANES): python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED"; say "HS_DONE (failed)"; exit 1; }
for f in labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "HS_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"
if step unit_tests test_twospeed.py; then say "UNIT_TESTS_OK"; else say "UNIT TESTS FAILED"; say "HS_DONE (failed)"; exit 1; fi

for spec in $LANES; do
  IFS=: read -r tag fl fh sl sh <<< "$spec"
  if step "smoke_pre_$tag" train_distill.py --name "smoke_DHS_$tag" "${COMMON[@]}" --layers "$fl" --hidden "$fh" \
       --slow-layers "$sl" --slow-hidden "$sh" --max-train-seqs 2 --epochs 1 --batch 2 \
     && step "smoke_ft_$tag" ft_valid.py --init "$(latest "smoke_DHS_$tag")/checkpoints/epoch001.pt" --fold H --lr 1e-4 \
          --epochs 1 --max-batches 2 --name "smoke_ftDHS_${tag}_H" --no-export --base-cache none; then
    say "SMOKE_OK_$tag"
  else
    say "SMOKE FAILED ($tag)"; say "HS_DONE (failed)"; exit 1
  fi
done

lane() {
  local tag=$1 fl=$2 fh=$3 sl=$4 sh=$5
  local pre="DHS_${tag}_s42" ft="ftDHS_${tag}_H"
  if step "pre_$tag" train_distill.py --name "$pre" "${COMMON[@]}" --layers "$fl" --hidden "$fh" --slow-layers "$sl" \
       --slow-hidden "$sh" --batch 64 --epochs 7; then
    step "ft_$tag" ft_valid.py --init "$(latest "$pre")/checkpoints/epoch007.pt" --fold H --lr 1e-4 --name "$ft" \
      --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
for spec in $LANES; do
  IFS=: read -r tag fl fh sl sh <<< "$spec"
  lane "$tag" "$fl" "$fh" "$sl" "$sh" &
  sleep 60
done
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "HS_DONE"
