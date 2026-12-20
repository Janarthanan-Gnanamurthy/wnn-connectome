#!/usr/bin/env bash
# Overnight v2: same steps as overnight.sh, but the screening runs go in two parallel lanes on the RTX 4060 (GPU memory
# and utilisation allow two jobs; RAM is the limit, so at most two at once):
#   lane A: D4 (already running, started by overnight.sh) -> ftD4
#   lane B: LA100 teacher -> LA100 train labels -> D5 -> ftD5
# then: pick the best labels for the wide model (D3 / D4 / D5 by fine-tuned H WP) -> W256best (+3-epoch fine-tune on R)
# -> 3-epoch fine-tune on ALL valid. Never submits anything.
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
say "overnight v2: controller replaced; lanes A (D4 running -> ftD4) and B (LA100 -> labels -> D5 -> ftD5) in parallel"

( # lane A: wait for the running D4 (detected by its summary.json, written at the end of training) then fine-tune it
  until [ -n "$(latest D4_LA50w75_s42)" ] && [ -f "$(latest D4_LA50w75_s42)/summary.json" ]; do
    grep -q Traceback runs/on_D4.log 2>/dev/null && { say "D4 FAILED (Traceback)"; exit 1; }
    sleep 20
  done
  say "END D4 (summary.json present)"
  step ftD4 ft_valid.py --init "$(lastck D4_LA50w75_s42)" --fold H --lr 1e-4 --name ftD4_H --no-export
) &

( # lane B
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
) &
wait

best_lab=labels/trainLA_LA50_la.npy; best_w=0.5; best_wp=0.677356; best_name=D3
wp4=$(finalwp ftD4); wp5=$(finalwp ftD5)
say "decision inputs: D3 0.677356 | D4 ${wp4:-n/a} | D5 ${wp5:-n/a}"
if [ -n "$wp4" ] && awk -v a="$wp4" -v b="$best_wp" 'BEGIN{exit !(a>b)}'; then best_lab=labels/trainLA_LA50_la.npy; best_w=0.75; best_wp=$wp4; best_name=D4; fi
if [ -n "$wp5" ] && awk -v a="$wp5" -v b="$best_wp" 'BEGIN{exit !(a>b)}'; then best_lab=labels/trainLA_LA100_la.npy; best_w=0.5; best_wp=$wp5; best_name=D5; fi
say "DECISION: wide model uses $best_name labels ($best_lab, w_la $best_w; fine-tuned narrow H $best_wp)"

if step W256best train_distill.py --name W256best_s42 --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 \
     --seed 42 --no-export --labels-causal "$LC" --labels-la "$best_lab" --w-la "$best_w" --alpha 0.0; then
  CK=$(lastck W256best_s42)
  step ftW256best_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --epochs 3 --name ftW256best_H --no-export
  step ftW256best_final ft_valid.py --init "$CK" --final --lr 1e-4 --epochs 3 --name ftW256best_final --no-export
fi
say "OVERNIGHT_DONE"
