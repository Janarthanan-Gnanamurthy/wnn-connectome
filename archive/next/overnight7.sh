#!/usr/bin/env bash
# Overnight v7 (v6 with a fixed final-fine-tune line) = v5 plus a final (all-valid, 3-epoch) fine-tune of the LB-0.66235 wide pretrain D256_s42 after b1's job; v5 = v4 without the LA100 track (does not fit before noon on the 4060: wide training is CPU-launch-bound), i.e. v3 plus a GPU slot for the other session's (b1) lattice-head fine-tune, requested for the user.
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
say "overnight v7: controller replaced (W256LA50 fine-tunes -> session b1 LBF job -> ftD256LA25_final -> done)"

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

# 3. final fine-tune (all 1,873 valid, 3 epochs) of the pretrain behind LB 0.66235 (D256_s42, LA25 labels)
step ftD256LA25_final ft_valid.py --init runs/D256_s42_20261027_032829/checkpoints/epoch007.pt --final --lr 1e-4 --epochs 3 --name ftD256LA25_final --no-export
say "OVERNIGHT_DONE"
