#!/usr/bin/env bash
# Overnight v4 = v3 plus a GPU slot for the other session's (b1) lattice-head fine-tune, requested for the user.
# Strictly one GPU job at a time; each step retried once. Never submits.
#  1. W256LA50 (already running, started by v3) -> ftW256LA50_H (3 ep, on R, H-scored) -> ftW256LA50_final (3 ep, all valid)
#  2. LBF1_ft_T0 (session b1's job, ~60-70 min; command exactly as requested, log runs/lbf1_ft.log)
#  3. LA100 teacher -> LA100 train labels -> D5 (narrow, LA100 w 0.5) -> ftD5 (6 ep)
#  4. if D5 fine-tuned H >= D3 (0.677356) + 0.0005: W256LA100 + both fine-tunes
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
W256ARGS="--no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 --seed 42 --no-export --labels-causal $LC --w-la 0.5 --alpha 0.0"
fts() {   # fts <tag>: both 3-epoch fine-tunes of W256<tag>
  local ck; ck=$(lastck "W256${1}_s42")
  step "ftW256${1}_H" ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 3 --name "ftW256${1}_H" --no-export
  step "ftW256${1}_final" ft_valid.py --init "$ck" --final --lr 1e-4 --epochs 3 --name "ftW256${1}_final" --no-export
}
say "overnight v4: controller replaced (adds session b1's LBF fine-tune after the W256LA50 fine-tunes)"

# 1. wait for the running W256LA50 pretrain (summary.json is written at the end of training)
ok=0
until [ -n "$(latest W256LA50_s42)" ] && [ -f "$(latest W256LA50_s42)/summary.json" ]; do
  if grep -q Traceback runs/on_W256LA50.log 2>/dev/null; then say "W256LA50 failed (Traceback)"; break; fi
  sleep 30
done
if [ -n "$(latest W256LA50_s42)" ] && [ -f "$(latest W256LA50_s42)/summary.json" ]; then
  say "END W256LA50 (summary.json present)"; sleep 30; ok=1
else
  say "RETRY W256LA50"; run1 W256LA50 train_distill.py --name W256LA50_s42 $W256ARGS --labels-la labels/trainLA_LA50_la.npy && ok=1
fi
[ $ok -eq 1 ] && fts LA50

# 2. session b1's lattice-head fine-tune (exact command as requested)
say "START LBF1_ft_T0 (session b1 job)"
"$PY" -B train_lbf.py --name LBF1_ft_T0 --split H --init-head runs/LBF1_frozen_T0_20261027_051536/checkpoints/epoch001.pt \
    --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 --lambda-ce 0.1 --sigma 0.75 > runs/lbf1_ft.log 2>&1
say "END LBF1_ft_T0 exit=$?"

# 3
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

# 4
wp5=$(finalwp ftD5)
say "decision: D5 (LA100) fine-tuned H ${wp5:-n/a} vs D3 (LA50) 0.677356"
if [ -n "$wp5" ] && awk -v a="$wp5" 'BEGIN{exit !(a>=0.677856)}'; then
  say "DECISION: LA100 labels win -> wide LA100 run"
  step W256LA100 train_distill.py --name W256LA100_s42 $W256ARGS --labels-la labels/trainLA_LA100_la.npy && fts LA100
else
  say "DECISION: no wide LA100 run (LA100 did not beat LA50 by >= 0.0005)"
fi
say "OVERNIGHT_DONE"
