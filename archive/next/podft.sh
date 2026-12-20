#!/usr/bin/env bash
# Lium pod 2: lower fine-tune lr for wide models (lr 5e-5 instead of 1e-4), 6-epoch schedule, scored on H per epoch.
#  ftD256LA25_lr5e5_H : the LB-0.66235 pretrain (D256_s42 epoch 7)  -> compare with lr 1e-4: e1..e6 0.6768/0.6792/0.6798/0.6792/0.6791/0.6778
#  ftW320LA50_lr5e5_H : the 2x320 pretrain (W320LA50_s42 epoch 7)   -> compare with lr 1e-4: peak 0.6784 at e2
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
export PYTHONIOENCODING=utf-8
LOG=runs/pod3_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
W320=$(ls -d runs/W320LA50_s42_2* | sort | tail -1)/checkpoints/epoch007.pt
( say "START ftD256LA25_lr5e5_H"; python3 -B ft_valid.py --init runs/D256_s42_20261027_032829/checkpoints/epoch007.pt --fold H --lr 5e-5 \
    --epochs 6 --name ftD256LA25_lr5e5_H --no-export --base-cache none > runs/pod3_ftD256LA25_lr5e5_H.log 2>&1; say "END ftD256LA25_lr5e5_H exit=$?" ) &
( say "START ftW320LA50_lr5e5_H"; python3 -B ft_valid.py --init "$W320" --fold H --lr 5e-5 --epochs 6 --name ftW320LA50_lr5e5_H \
    --no-export --base-cache none > runs/pod3_ftW320LA50_lr5e5_H.log 2>&1; say "END ftW320LA50_lr5e5_H exit=$?" ) &
wait
say "PODFT_DONE"
