#!/usr/bin/env bash
# Lium pod 2 (brave-raven-3b, 1x RTX 5090, 30 GB RAM): the LA100 track that did not fit the laptop night.
#  1. dry-run gate  2. LA100 teacher (K=100, end-to-end, 5 ep) -> its train labels
#  3. two parallel lanes (RAM allows two):
#     A: D5  = narrow H128 s42, labels 0.5 causal + 0.5 LA100 -> 6-epoch hard fine-tune on R (vs D3 = LA50: H 0.677356)
#     B: W256LA100 = 2x256 b64 lr 6e-4 7 ep, same labels -> 6-epoch hard fine-tune on R (vs LB-0.66235 recipe: epoch 3 H 0.67979)
# Training only (--no-export); packaging happens locally. Writes runs/ and runs/pod2_*.log.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/pod2_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
run1() { local name=$1; shift; say "START $name"; $PY -B "$@" > "runs/pod2_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
step() { local name=$1; shift; run1 "$name" "$@" && return 0; say "RETRY $name in 60s"; sleep 60; run1 "$name" "$@"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
LC=labels/trainC_causal_mean.npy
LA=labels/trainLA_LA100_la.npy
NOEXP="--no-export --base-cache none"

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 15; done
say "dataset ready; dry-run gate"
$PY -B train_distill.py --name POD2_DRY --runs-root /root/dryruns --no-include-valid --hidden 256 --batch 64 --seed 42 \
    --labels-causal "$LC" --w-la 0.0 --alpha 0.0 --dry-run $NOEXP > runs/pod2_dryrun.log 2>&1
rc=$?; say "dry-run exit=$rc"
if [ $rc -ne 0 ] || ! grep -q "eval (" runs/pod2_dryrun.log; then say "POD2_DRY_FAILED"; exit 1; fi

if step LA100 train_cola.py --name LA100e2e_s46 --no-include-valid --batch 32 --epochs 5 --seed 46 --gamma 1.0 \
     --alpha-final 1.0 --teacher-lr 1e-3 --K 100 $NOEXP; then
  step labels_trainLA100 write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA100 --batch 32 \
       --la "$(latest LA100e2e_s46)/checkpoints/epoch005.pt"
fi
[ -f "$LA" ] || { say "POD2_FAILED (no LA100 labels)"; exit 1; }

( if step D5 train_distill.py --name D5_LA100w50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 \
       --labels-causal "$LC" --labels-la "$LA" --w-la 0.5 --alpha 0.0 $NOEXP; then
    step ftD5_H ft_valid.py --init "$(lastck D5_LA100w50_s42)" --fold H --lr 1e-4 --name ftD5_H $NOEXP
  fi ) &
( if step W256LA100 train_distill.py --name W256LA100_s42 --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 \
       --seed 42 --labels-causal "$LC" --labels-la "$LA" --w-la 0.5 --alpha 0.0 $NOEXP; then
    step ftW256LA100_H ft_valid.py --init "$(lastck W256LA100_s42)" --fold H --lr 1e-4 --epochs 6 --name ftW256LA100_H $NOEXP
  fi ) &
wait
say "POD2_DONE"
