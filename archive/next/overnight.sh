#!/usr/bin/env bash
# Overnight (2026-10-27, user asleep, laptop RTX 4060 only, one GPU job at a time, detached). Never submits anything.
#  S0  LA50 train labels (the pod's copy was lost when the pod stopped)
#  S1  D4  = narrow H128 seed 42, labels 0.25 causal + 0.75 LA50  + 6-epoch hard fine-tune on R (vs D3: w_la 0.5 -> H 0.677356)
#  S2  LA100 teacher (K=100, end-to-end) + its train labels
#  S3  D5  = narrow H128 seed 42, labels 0.5 causal + 0.5 LA100   + 6-epoch hard fine-tune on R
#  M   wide 2x256 (batch 64, lr 6e-4, 7 epochs) with the best (labels, w_la) of D3/D4/D5 by fine-tuned H WP,
#      + 3-epoch hard fine-tune on R (scored on H)
#  F   the same wide pretrain, 3-epoch fine-tune on ALL 1,873 valid sequences (final candidate; H is in-sample there)
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/overnight.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/on_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
finalwp() { grep -o "eval (256 seqs, EMA): WP [0-9.]*" "runs/on_$1.log" 2>/dev/null | tail -1 | awk '{print $NF}'; }
LC=labels/trainC_causal_mean.npy
LA50CK=runs/LA50e2e_s45_20261027_023725/checkpoints/epoch005.pt
say "OVERNIGHT_START"

# S0
[ -f labels/trainLA_LA50_la.npy ] || step labels_trainLA50 write_labels.py --kind train --groups all --out-dir labels \
    --tag trainLA_LA50 --batch 32 --la "$LA50CK"

# S1
if step D4 train_distill.py --name D4_LA50w75_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --no-export \
     --labels-causal "$LC" --labels-la labels/trainLA_LA50_la.npy --w-la 0.75 --alpha 0.0; then
  step ftD4 ft_valid.py --init "$(lastck D4_LA50w75_s42)" --fold H --lr 1e-4 --name ftD4_H --no-export
fi

# S2
if step LA100 train_cola.py --name LA100e2e_s46 --no-include-valid --batch 32 --epochs 5 --seed 46 --gamma 1.0 \
     --alpha-final 1.0 --teacher-lr 1e-3 --K 100 --no-export; then
  step labels_trainLA100 write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA100 --batch 32 \
       --la "$(latest LA100e2e_s46)/checkpoints/epoch005.pt"
fi

# S3
if [ -f labels/trainLA_LA100_la.npy ]; then
  if step D5 train_distill.py --name D5_LA100w50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --no-export \
       --labels-causal "$LC" --labels-la labels/trainLA_LA100_la.npy --w-la 0.5 --alpha 0.0; then
    step ftD5 ft_valid.py --init "$(lastck D5_LA100w50_s42)" --fold H --lr 1e-4 --name ftD5_H --no-export
  fi
fi

# decide labels for the wide model (D3 = LA50, w 0.5, fine-tuned H 0.677356, measured on the pod)
best_lab=labels/trainLA_LA50_la.npy; best_w=0.5; best_wp=0.677356; best_name=D3
wp4=$(finalwp ftD4); wp5=$(finalwp ftD5)
say "decision inputs: D3 0.677356 | D4 ${wp4:-n/a} | D5 ${wp5:-n/a}"
if [ -n "$wp4" ] && awk -v a="$wp4" -v b="$best_wp" 'BEGIN{exit !(a>b)}'; then best_lab=labels/trainLA_LA50_la.npy; best_w=0.75; best_wp=$wp4; best_name=D4; fi
if [ -n "$wp5" ] && awk -v a="$wp5" -v b="$best_wp" 'BEGIN{exit !(a>b)}'; then best_lab=labels/trainLA_LA100_la.npy; best_w=0.5; best_wp=$wp5; best_name=D5; fi
say "DECISION: wide model uses $best_name labels ($best_lab, w_la $best_w; fine-tuned narrow H $best_wp)"

# M
if step W256best train_distill.py --name W256best_s42 --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 \
     --seed 42 --no-export --labels-causal "$LC" --labels-la "$best_lab" --w-la "$best_w" --alpha 0.0; then
  CK=$(lastck W256best_s42)
  step ftW256best_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --epochs 3 --name ftW256best_H --no-export
  # F
  step ftW256best_final ft_valid.py --init "$CK" --final --lr 1e-4 --epochs 3 --name ftW256best_final --no-export
fi
say "OVERNIGHT_DONE"
