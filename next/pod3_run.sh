#!/usr/bin/env bash
# Lium pod 2 (RTX 5090, 30 GB RAM), round 3: all students use the LA50 look-ahead teacher (user's choice).
# Three parallel lanes (at most 3 processes; RAM ~5-6 GB each):
#  L1 capacity  : W320LA50 = 2x320 highway (legacy engine supports 2 layers, H % 64 == 0), b64 lr 6e-4 7 ep,
#                 labels 0.5 causal4 + 0.5 LA50 -> 6-epoch hard fine-tune on R (compare at ft epoch 3 / soups with the
#                 LB-0.66235 model: H 0.67979)
#  L2 label mix : narrow H128 s42 screens, causal4 + LA50 at w_la 0.25 and 0.75 (reference D3 = w 0.5: ft H 0.677356)
#  L3 causal8   : 4 more train-only causal teachers (T0 s44/s45, multiscale s13, raw/plain s14) -> causal mean of 8
#                 -> narrow screen causal8 + LA50 w 0.5
# Training only (--no-export); packaging happens locally. Writes runs/, labels/trainC8_*, runs/pod3_*.log.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
LOG=runs/pod3_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
run1() { local name=$1; shift; say "START $name"; $PY -B "$@" > "runs/pod3_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
step() { local name=$1; shift; run1 "$name" "$@" && return 0; say "RETRY $name in 60s"; sleep 60; run1 "$name" "$@"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
LC4=labels/trainC_causal_mean.npy
LA=labels/trainLA_LA50_la.npy
NOEXP="--no-export --base-cache none"
narrow() {   # narrow <name> <causal labels> <w_la>
  if step "$1" train_distill.py --name "$1_s42" --no-include-valid --batch 32 --epochs 5 --seed 42 \
       --labels-causal "$2" --labels-la "$LA" --w-la "$3" --alpha 0.0 $NOEXP; then
    step "ft$1_H" ft_valid.py --init "$(lastck "$1_s42")" --fold H --lr 1e-4 --name "ft$1_H" $NOEXP
  fi
}
say "POD3_START"

( # L1
  if step W320LA50 train_distill.py --name W320LA50_s42 --no-include-valid --hidden 320 --batch 64 --lr 6e-4 --epochs 7 \
       --seed 42 --labels-causal "$LC4" --labels-la "$LA" --w-la 0.5 --alpha 0.0 $NOEXP; then
    step ftW320LA50_H ft_valid.py --init "$(lastck W320LA50_s42)" --fold H --lr 1e-4 --epochs 6 --name ftW320LA50_H $NOEXP
  fi ) &

( # L2
  narrow Sw25 "$LC4" 0.25
  narrow Sw75 "$LC4" 0.75 ) &

( # L3
  step T0_s44 train_member.py --name T0_trainonly_s44 --no-include-valid --batch 32 --seed 44 $NOEXP
  step T0_s45 train_member.py --name T0_trainonly_s45 --no-include-valid --batch 32 --seed 45 $NOEXP
  step Tms_s13 train_member.py --name Tms_trainonly_s13 --no-include-valid --batch 32 --seed 13 --input multiscale \
       --ema-alphas 0.1,0.01,0.002 $NOEXP
  step Traw_s14 train_member.py --name Traw_trainonly_s14 --no-include-valid --batch 32 --seed 14 --input raw_std \
       --block plain --no-in-norm --no-out-norm --loss wmse_pearson $NOEXP
  C8=""
  for p in T0_trainonly_s42 T0_trainonly_s43 Tms_trainonly_s11 Traw_trainonly_s12 T0_trainonly_s44 T0_trainonly_s45 \
           Tms_trainonly_s13 Traw_trainonly_s14; do
    ck="$(latest $p)/checkpoints/epoch005.pt"; [ -f "$ck" ] && C8="$C8 $ck"
  done
  say "causal teachers for C8: $(echo $C8 | wc -w)"
  if step labels_trainC8 write_labels.py --kind train --groups all --out-dir labels --tag trainC8 --batch 32 --causal $C8; then
    narrow Sc8 labels/trainC8_causal_mean.npy 0.5
  fi ) &
wait
say "POD3_DONE"
