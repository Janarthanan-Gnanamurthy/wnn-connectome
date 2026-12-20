#!/usr/bin/env bash
# Flat-holds round (plan next/research/flat_holds/plan.md): two narrow students on hold-restricted TD(lambda) labels,
# D1 recipe (2x128, seed 42, 0.5 causal + 0.5 <LA channel>, alpha 0, 5 ep, train only), then the scored-row fine-tune on
# R evaluated on H (lr 1e-4, 6 ep). Control = D1 (runs/D1_s42_LAe2e_20261027_011125 -> ftD1_H_hard, H 0.6767).
# Local RTX 4060, one GPU job at a time. Chain log runs/td_20261104/chain.log (TD_DONE at the end).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/td_20261104/chain.log
mkdir -p runs/td_20261104
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {   # step <name> <python args...>
  local name=$1; shift
  say "START $name"
  "$PY" -B "$@" > "runs/td_20261104/$name.log" 2>&1
  local rc=$?
  say "END $name exit=$rc"
  return $rc
}
say "TD chain start ($(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader))"
for arm in 99 97; do
  lab=labels/trainTD_l${arm}_la.npy
  [ -f "$lab" ] || { say "ARM TD$arm: $lab missing, skipped"; continue; }
  if step "D_TD${arm}_s42" train_distill.py --name "D_TD${arm}_s42" --no-include-valid --seed 42 --epochs 5 --batch 32 \
        --labels-causal labels/trainC_causal_mean.npy --labels-la "$lab" --w-la 0.5 --alpha 0.0 \
        --no-export --base-cache none; then
    ck="$(latest "D_TD${arm}_s42")/checkpoints/epoch005.pt"
    step "ftD_TD${arm}_H" ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --name "ftD_TD${arm}_H" \
         --no-export --base-cache none || say "ARM TD$arm: fine-tune FAILED"
  else
    say "ARM TD$arm: student FAILED"
  fi
done
say "TD_DONE"
