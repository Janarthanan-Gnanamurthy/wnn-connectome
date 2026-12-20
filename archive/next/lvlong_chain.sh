#!/usr/bin/env bash
# 10-epoch check of the hypersphere head (user-approved): hypersphere vs control, both 10 epochs, NEW seed 43 (doubles as the
# second-seed check), otherwise the exact 6-epoch commands. Then the bake-off's leftover decodes for A (hlgauss) and B (coral).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain_long.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
INIT=runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt
say "LONG chain start"
step ftLVproto10_H ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 10 --seed 43 --lambda-level 1.0 --level-proto 16 \
     --name ftLVproto10_H --no-export --base-cache none
step ftLVc10_H ft_valid.py --init $INIT --fold H --lr 1e-4 --epochs 10 --seed 43 --optimizer-state fresh \
     --name ftLVc10_H --no-export --base-cache none
for k in hlgauss coral; do step post_AUX_$k look_lab.py posteriors --run ftAUX_${k}_H --epoch 6 --tag AUX_$k; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for k in hlgauss coral; do step decode_AUX_$k look_lab.py decode --tag AUX_$k --ref LV1; done
say "LONG_DONE"
