#!/usr/bin/env bash
# Hyperspherical-prototype level head (level.ProtoGRU, d 16) vs the softmax level head LV1: same init (D1 epoch 5),
# same R fine-tune (6 ep, lr 1e-4, level loss 1.0); level posteriors on H for both; decode with the settling window.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain_proto.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
say "PROTO chain start"
step ftLVproto_H ft_valid.py --init runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt --fold H --lr 1e-4 --epochs 6 \
     --lambda-level 1.0 --level-proto 16 --name ftLVproto_H --no-export --base-cache none
step post_LVproto look_lab.py posteriors --run ftLVproto_H --epoch 6 --tag LVproto
step post_LV1 look_lab.py posteriors --run ftLV1_H --epoch 6 --tag LV1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
step decode_LV1 look_lab.py decode --tag LV1
step decode_LVproto look_lab.py decode --tag LVproto --ref LV1
say "PROTO_DONE"
