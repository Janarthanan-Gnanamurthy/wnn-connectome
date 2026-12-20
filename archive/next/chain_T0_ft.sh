#!/usr/bin/env bash
# Train-only base (H128, seed 42, 5 epochs, batch 32), then jy447-style scored-row fine-tunes on R (valid minus H),
# scored on H: lr 2e-4 (pilot recipe) and lr 1e-4 (jy447's newer rate). Writes only to new runs/ dirs.
set -euo pipefail
cd "$(dirname "$0")"
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY -B train_member.py --name T0_trainonly_s42 --no-include-valid --batch 32 --seed 42 --fp16-pkg
BASE=$(ls -d runs/T0_trainonly_s42_* | sort | tail -1)
CK="$BASE/checkpoints/epoch005.pt"
test -f "$CK"
echo "BASE CHECKPOINT $CK"
$PY -B ft_valid.py --init "$CK" --fold H --name ftT0_H_lr2e4 --fp16-pkg
$PY -B ft_valid.py --init "$CK" --fold H --name ftT0_H_lr1e4 --lr 1e-4 --fp16-pkg
echo "CHAIN DONE"
