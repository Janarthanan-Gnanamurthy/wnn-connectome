#!/usr/bin/env bash
# Regularisation round A (prepared 2026-11-10, needs the user's go + a pod): the LB-best 3x320 recipe (pod_bigt.sh) with
# the two untested regularisers against sequence memorisation, judged on ALL-VALID non-fine WP of the pretrain
# (eval_all_valid.py, locally after the pull) and on the standard ft e2 (non-fine H).
#   A1_crop     : 7 epochs + random crop starts U{0..8000} per batch (train_distill --crop-max 8000)
#   A2_do25e10  : 10 epochs, dropout 0.25 (the 12-epoch 3x256 overfit without extra regularisation: LB -0.0017)
#   A3_cropdo10 : both
# Reference: DBT_L3H320_s42 e7 (train fit 0.5038, all-valid non-fine in runs/allvalid_20261110/REPORT.md).
# Each lane: pretrain -> ft_valid on R (lr 1e-4, 6-epoch schedule, stop after 3; e2 is the LB-proven pick).
# usage (pod, from next/, after `mkdir -p runs`):  nohup setsid bash pod_regA.sh < /dev/null > runs/regA.out 2>&1 &
# log runs/regA_chain.log: LANE_<tag>_DONE per lane, REGA_DONE at the end. LANES env overrides the lane list
# ("tag:epochs:dropout:cropmax ...").
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/regA_chain.log
# lane spec tag:epochs:dropout:cropmax[:hidden]  (hidden default 320). 2026-11-10 03:00: width lanes added because the
# int4 engine path (GRU Wx/Rh at int4, -0.00025 WP on H, ~1.35x faster) makes 3x384 / 3x416 fit the 60-min budget.
# 03:40: the highway gate can go int4 at no extra cost (full-H -0.00025 either way) -> 3x448 / 4x384 (~2.5 MB) fit too.
LANES=${LANES:-"W384:7:0.10:0:384 W352:7:0.10:0:352"}   # 2026-11-10 08:50: calibration LB 0.66499 in 34m47s -> 416/448/crop dropped
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/regA_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none --layers 3)

say "regA chain start (lanes: $LANES): python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED (see /root/dl.log)"; say "REGA_DONE (failed)"; exit 1; }
for f in labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "REGA_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"

# smoke: the crop path and the dropout flag, 2 train seqs + 2 fine-tune batches
if step "smoke_pre" train_distill.py --name "smoke_DRA" "${COMMON[@]}" --hidden 416 --dropout 0.25 --crop-max 8000 \
     --max-train-seqs 2 --epochs 1 --batch 2 \
   && step "smoke_ft" ft_valid.py --init "$(latest "smoke_DRA")/checkpoints/epoch001.pt" --fold H --lr 1e-4 \
     --epochs 1 --max-batches 2 --name "smoke_ftDRA_H" --no-export --base-cache none; then
  say "SMOKE_OK"
else
  say "SMOKE FAILED"; say "REGA_DONE (failed)"; exit 1
fi

lane() {
  local tag=$1 epochs=$2 dropout=$3 crop=$4 hidden=${5:-320}
  local pre="DRA_${tag}_s42" ft="ftDRA_${tag}_H"
  local extra=(--hidden "$hidden" --dropout "$dropout")
  [ "$crop" != 0 ] && extra+=(--crop-max "$crop")
  if step "pre_$tag" train_distill.py --name "$pre" "${COMMON[@]}" "${extra[@]}" --batch 64 --epochs "$epochs"; then
    local last; last=$(ls "$(latest "$pre")"/checkpoints/epoch0*.pt | sort | tail -1)
    step "ft_$tag" ft_valid.py --init "$last" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "$ft" \
      --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
for spec in $LANES; do
  IFS=: read -r tag epochs dropout crop hidden <<< "$spec"
  lane "$tag" "$epochs" "$dropout" "$crop" "${hidden:-320}" &
  sleep 60
done
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "REGA_DONE"
