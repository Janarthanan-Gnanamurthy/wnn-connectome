#!/usr/bin/env bash
# Lium pod: batch-size test for wide students. D256b128 = D256's recipe (2x256 highway, 7 epochs, same labels, seed 42)
# at batch 128 with lr scaled by sqrt(2) (6e-4 -> 8.5e-4); starts on GPU 1 when the D256jy lane (incl. its fine-tune) ends.
# Compared on H with D256 (batch 64) to decide whether future wide runs can use batch 128 (~2x faster per row).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
LOG=runs/pod_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
until grep -qE "END ftD256jy_H|END D256jy_s42 exit=[1-9]" "$LOG" 2>/dev/null; do sleep 15; done
say "START D256b128_s42 gpu1"
CUDA_VISIBLE_DEVICES=1 $PY -B train_distill.py --name D256b128_s42 --no-include-valid --hidden 256 --batch 128 --lr 8.5e-4 \
    --epochs 7 --seed 42 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 \
    --alpha 0.0 --no-export --base-cache none > runs/pod_D256b128_s42.log 2>&1
rc=$?; say "END D256b128_s42 exit=$rc"; [ $rc -eq 0 ] || exit $rc
CK=$(ls -d runs/D256b128_s42_2* | sort | tail -1)/checkpoints/epoch007.pt
say "START ftD256b128_H gpu1"
CUDA_VISIBLE_DEVICES=1 $PY -B ft_valid.py --init "$CK" --fold H --lr 1e-4 --name ftD256b128_H --no-export --base-cache none \
    > runs/pod_ftD256b128_H.log 2>&1
say "END ftD256b128_H exit=$?"
