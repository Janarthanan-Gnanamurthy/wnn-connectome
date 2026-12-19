#!/usr/bin/env bash
# LBF test 3: the full architecture trained end to end: train-only base from scratch with the lattice hold head
# (5 epochs, recipe of T0_trainonly_s42 = train_member defaults: lr 4e-4, wd 1e-2, floor 0.10, corr 0.15, chunk norm),
# then the scored-row fine-tune on R (lr 1e-4, 6 epochs). Control: T0 (H 0.6696) -> ftT0_H_lr1e4 (H 0.67357).
# Starts once the overnight lane A is done (END ftD4) so that at most three training processes share the 4060.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/lbf_chain3.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
say "waiting for END ftD4 in overnight.log"
until grep -qE "END ftD4|D4 FAILED" runs/overnight.log 2>/dev/null; do sleep 30; done
say "START LBF3_base"
"$PY" -B train_lbf.py --name LBF3_base_s42 --split train --mode hold --epochs 5 --lr 4e-4 --head-lr 1e-3 --wd 1e-2 \
    --w-floor 0.10 --lambda-corr 0.15 --norm chunk --lambda-ce 0.1 --sigma 0.75 --log-every 20 > runs/lbf3_base.log 2>&1
say "END LBF3_base exit=$?"
CK=$(ls -d runs/LBF3_base_s42_2* | sort | tail -1)/checkpoints/epoch005.pt
[ -f "$CK" ] || { say "no base checkpoint"; exit 1; }
say "START LBF3_ft (init $CK)"
"$PY" -B train_lbf.py --name LBF3_ft --split H --init-head "$CK" --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf3_ft.log 2>&1
say "END LBF3_ft exit=$?"
say "CHAIN3_DONE"
