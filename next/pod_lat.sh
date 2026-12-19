#!/usr/bin/env bash
# Round 3 "bigger look-ahead teacher" (user-approved 2026-11-08).
#  1. CoLA look-ahead teacher at 3x256: the LAe2e recipe (train only, batch 32, 5 epochs, seed 44, gamma 1, alpha-final 1,
#     teacher lr 1e-3, K 25) with --hidden 256 --layers 3 (LAe2e itself is 2x128, teacher H 0.758).
#  2. GATE: its epoch-5 teacher H must beat 0.760, else stop (LAT_DONE (gate failed)) -> the finisher removes the pod.
#  3. New look-ahead labels for all train seqs (write_labels --la) -> labels/trainLA_LAT3_la.npy.
#  4. Students in parallel (3x320, 7-epoch LB recipe, w_la 0.5, then the R fine-tune; epoch 2 packaged):
#       A = new look-ahead + gen-2 causal (labels/trainBig3: mean of the DBT_L3H320 + DBT_L4H256 pretrains)
#       B = new look-ahead + gen-1 causal (labels/trainBig2, as in the LB-0.66505 model) -> isolates the look-ahead change
# usage (pod, from next/):  nohup setsid bash pod_lat.sh < /dev/null > runs/lat.out 2>&1 &
# log runs/lat_chain.log: TEACHER_DONE, GATE_OK|GATE_FAILED, LABELS_DONE, LANE_<tag>_DONE, LAT_DONE.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/lat_chain.log
GATE=${GATE:-0.760}
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/lat_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
say "lat chain start: python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED"; say "LAT_DONE (failed)"; exit 1; }
for f in labels/trainBig2_causal_mean.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "LAT_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"

# 1. look-ahead teacher (a forward-only dry run first)
if step smoke_teacher train_cola.py --name smoke_LAT3 --no-include-valid --max-train-seqs 2 --batch 2 --epochs 1 --seed 44 \
     --gamma 1.0 --alpha-final 1.0 --teacher-lr 1e-3 --K 25 --hidden 256 --layers 3 --no-export --base-cache none \
   && step smoke_labels write_labels.py --kind train --groups first:2 --out-dir runs/smoke_labels --tag smokeLA --batch 2 \
     --la "$(latest smoke_LAT3)/checkpoints/epoch001.pt"; then
  say "SMOKE_OK (3x256 look-ahead teacher: train + label write)"
else
  say "SMOKE FAILED (teacher)"; say "LAT_DONE (failed)"; exit 1
fi
if ! step teacher train_cola.py --name LAT3_s44 --no-include-valid --batch 32 --epochs 5 --seed 44 --gamma 1.0 --alpha-final 1.0 \
     --teacher-lr 1e-3 --K 25 --hidden 256 --layers 3 --no-export --base-cache none; then
  say "teacher FAILED"; say "LAT_DONE (failed)"; exit 1
fi
T=$(latest LAT3_s44)
TW=$(grep -h "epoch 5 teacher eval" runs/lat_teacher_try*.log | tail -1 | grep -o "teacher WP [0-9.]*" | awk '{print $3}')
say "TEACHER_DONE $T teacher H WP ${TW:-?} (LAe2e 2x128: 0.757982; gate > $GATE)"
if [ -z "$TW" ] || ! awk -v t="$TW" -v g="$GATE" 'BEGIN { exit !(t > g) }'; then
  say "GATE_FAILED: bigger look-ahead teacher not better -> no labels, no students"; say "LAT_DONE (gate failed)"; exit 0
fi
say "GATE_OK"

# 3. new look-ahead labels (the student checkpoint's raw weights + teacher_epoch005.pt next to it, as for LAe2e)
if ! step labels write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LAT3 --batch 32 --la "$T/checkpoints/epoch005.pt"; then
  say "labels FAILED"; say "LAT_DONE (failed)"; exit 1
fi
say "LABELS_DONE"

# 4. students
CAUSAL_A=labels/trainBig3_causal_mean.npy
for i in $(seq 1 80); do [ -f labels/trainBig3.READY ] && break; sleep 30; done   # uploaded + md5-checked from the laptop
[ -f labels/trainBig3.READY ] || { say "trainBig3 not ready after 40 min -> lane A uses trainBig2"; CAUSAL_A=labels/trainBig2_causal_mean.npy; }
lane() {
  local tag=$1 causal=$2
  local pre="DLAT_${tag}_s42" ft="ftDLAT_${tag}_H"
  if step "pre_$tag" train_distill.py --name "$pre" --no-include-valid --hidden 320 --layers 3 --batch 64 --epochs 7 --lr 6e-4 \
       --seed 42 --labels-causal "$causal" --labels-la labels/trainLA_LAT3_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none; then
    step "ft_$tag" ft_valid.py --init "$(latest "$pre")/checkpoints/epoch007.pt" --fold H --lr 1e-4 --name "$ft" \
      --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
lane A "$CAUSAL_A" &
sleep 60
lane B labels/trainBig2_causal_mean.npy &
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "LAT_DONE"
