#!/usr/bin/env bash
# Overnight v3 (05:35, after the two-lane attempt pushed the 16 GB laptop into paging and a CUDA fault):
# strictly ONE GPU job at a time; each step retried once after a failure (transient CUDA errors). Never submits.
#  1. W256LA50 : wide 2x256 (batch 64, lr 6e-4, 7 ep) on 0.5 causal + 0.5 LA50 labels
#                -> 3-epoch hard fine-tune on R (scored on H)  -> 3-epoch fine-tune on ALL valid (final candidate)
#  2. LA100 teacher (K=100) -> its train labels -> D5 (narrow H128 s42, 0.5 causal + 0.5 LA100) -> 6-epoch fine-tune on R
#  3. if D5's fine-tuned H beats D3 (LA50, 0.677356) by >= 0.0005: W256LA100 (same as 1 with LA100 labels) + both fine-tunes
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/overnight.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
run1() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/on_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
step() { local name=$1; shift; run1 "$name" "$@" && return 0; say "RETRY $name in 60s"; sleep 60; run1 "$name" "$@"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
finalwp() { grep -o "eval (256 seqs, EMA): WP [0-9.]*" "runs/on_$1.log" 2>/dev/null | tail -1 | awk '{print $NF}'; }
LC=labels/trainC_causal_mean.npy
wide() {   # wide <tag> <la labels>
  local tag=$1 lab=$2
  if step "W256$tag" train_distill.py --name "W256${tag}_s42" --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 \
       --seed 42 --no-export --labels-causal "$LC" --labels-la "$lab" --w-la 0.5 --alpha 0.0; then
    local ck; ck=$(lastck "W256${tag}_s42")
    step "ftW256${tag}_H" ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 3 --name "ftW256${tag}_H" --no-export
    step "ftW256${tag}_final" ft_valid.py --init "$ck" --final --lr 1e-4 --epochs 3 --name "ftW256${tag}_final" --no-export
  fi
}
say "overnight v3: sequential, one GPU job at a time"

# 1
wide LA50 labels/trainLA_LA50_la.npy

# 2
if step LA100 train_cola.py --name LA100e2e_s46 --no-include-valid --batch 32 --epochs 5 --seed 46 --gamma 1.0 \
     --alpha-final 1.0 --teacher-lr 1e-3 --K 100 --no-export; then
  step labels_trainLA100 write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA100 --batch 32 \
       --la "$(latest LA100e2e_s46)/checkpoints/epoch005.pt"
fi
if [ -f labels/trainLA_LA100_la.npy ]; then
  if step D5 train_distill.py --name D5_LA100w50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --no-export \
       --labels-causal "$LC" --labels-la labels/trainLA_LA100_la.npy --w-la 0.5 --alpha 0.0; then
    step ftD5 ft_valid.py --init "$(lastck D5_LA100w50_s42)" --fold H --lr 1e-4 --name ftD5_H --no-export
  fi
fi

# 3
wp5=$(finalwp ftD5)
say "decision: D5 (LA100) fine-tuned H ${wp5:-n/a} vs D3 (LA50) 0.677356"
if [ -n "$wp5" ] && awk -v a="$wp5" 'BEGIN{exit !(a>=0.677856)}'; then
  say "DECISION: LA100 labels win -> wide LA100 run"
  wide LA100 labels/trainLA_LA100_la.npy
else
  say "DECISION: no wide LA100 run (LA100 did not beat LA50 by >= 0.0005)"
fi
say "OVERNIGHT_DONE"
