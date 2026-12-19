#!/usr/bin/env bash
# Level sequence model, attempt 2: transitions with 30x effective lr, learnable per-class evidence strength.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain4.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
CK="$(ls -d runs/D_LVpre_s42_2* | sort | tail -1)/checkpoints/epoch005.pt"
step ftLVseq2_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --epochs 6 --lambda-seq 1.0 --name ftLVseq2_H --no-export --base-cache none
step eval_LVseq2 level_eval.py --run ftLVseq2_H --epoch 6 --tag LVseq2
say "LV4_DONE"
