#!/usr/bin/env bash
# LBF experiments, one process at a time next to the overnight lanes (the 8 GB RTX 4060 is the limit: running a
# third process at 05:15 stalled LA100/D4 through GPU-memory oversubscription, so this waits for lane A to finish;
# train_lbf.py also yields before every batch while the global free GPU memory is < 1200 MB).
#   1. LBF1_ft  : full scored-row fine-tune on R from the stage-1 lattice head (frozen-T0 probe, epoch 1, H 0.66930)
#                 control: ftT0_H_lr1e4 (same base, direct head) H 0.67357 / LB 0.65765
#   2. LBF3_base: train-only base from scratch with the lattice head (T0 recipe), then LBF3_ft on R
#                 control: T0 (H 0.6696) -> ftT0_H_lr1e4 (H 0.67357)
# Writes only runs/LBF*_<ts>/ and runs/lbf_master.log. Never exports or submits.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/lbf_master.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
say "waiting for END ftD4 / D4 FAILED in overnight.log"
until grep -qE "END ftD4|D4 FAILED" runs/overnight.log 2>/dev/null; do sleep 30; done
S1=runs/LBF1_frozen_T0_20261027_051536/checkpoints/epoch001.pt
say "START LBF1_ft (init $S1)"
"$PY" -B train_lbf.py --name LBF1_ft_T0 --split H --init-head "$S1" --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf1_ft.log 2>&1
say "END LBF1_ft exit=$?"
say "START LBF3_base"
"$PY" -B train_lbf.py --name LBF3_base_s42 --split train --mode hold --epochs 5 --lr 4e-4 --head-lr 1e-3 --wd 1e-2 \
    --w-floor 0.10 --lambda-corr 0.15 --norm chunk --lambda-ce 0.1 --sigma 0.75 --log-every 20 > runs/lbf3_base.log 2>&1
say "END LBF3_base exit=$?"
CK=$(ls -d runs/LBF3_base_s42_2* 2>/dev/null | sort | tail -1)/checkpoints/epoch005.pt
if [ -f "$CK" ]; then
  say "START LBF3_ft (init $CK)"
  "$PY" -B train_lbf.py --name LBF3_ft --split H --init-head "$CK" --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 \
      --lambda-ce 0.1 --sigma 0.75 > runs/lbf3_ft.log 2>&1
  say "END LBF3_ft exit=$?"
fi
say "MASTER_DONE"
