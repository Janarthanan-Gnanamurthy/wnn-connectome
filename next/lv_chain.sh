#!/usr/bin/env bash
# Level head trained into the model (level.py): fine-tunes from the D1 student (2x128, pretrained with teacher labels)
# on R, evaluated on H, then level_eval.py decodes the level posteriors. Local RTX 4060, one job at a time.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
INIT=runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt
say "LV chain start"
step ftLVc_H  ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 6 --optimizer-state fresh --name ftLVc_H --no-export --base-cache none
step ftLV03_H ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 6 --lambda-level 0.3 --name ftLV03_H --no-export --base-cache none
step ftLV1_H  ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --name ftLV1_H --no-export --base-cache none
step eval_LV03 level_eval.py --run ftLV03_H --epoch 6 --tag LV03
step eval_LV1  level_eval.py --run ftLV1_H --epoch 6 --tag LV1
say "LV_DONE"
