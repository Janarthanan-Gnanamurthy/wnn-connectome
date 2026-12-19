#!/usr/bin/env bash
# Projection bake-off (user-approved A, B, C): auxiliary heads beside the regression output, same recipe as the hypersphere
# test and its control (init D1 epoch 5, R fine-tune 6 ep, lr 1e-4, seed 42, fresh optimizer, lambda 1.0), one at a time.
#   A hlgauss (Gaussian-smoothed histogram), B coral (ordinal thresholds), C tea (target-trajectory autoencoder)
# then: level posteriors + settling-window decode for A and B, paired bootstrap vs the control (ftLVc_H).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain_aux.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
say "AUX chain start"
for k in hlgauss coral tea; do
  step ftAUX_${k}_H ft_valid.py --init runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt --fold H --lr 1e-4 --epochs 6 \
       --lambda-level 1.0 --proj $k --name ftAUX_${k}_H --no-export --base-cache none
done
for k in hlgauss coral; do step post_AUX_$k look_lab.py posteriors --run ftAUX_${k}_H --epoch 6 --tag AUX_$k; done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for k in hlgauss coral; do step decode_AUX_$k look_lab.py decode --tag AUX_$k --ref LV1; done
say "AUX_DONE"
