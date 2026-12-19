#!/usr/bin/env bash
# Lium pod: D3_LA50 = D1's recipe (H128, seed 42, 5 epochs, batch 32) pretrained on labels 0.5 causal mean + 0.5 LA50
# (the 50-row look-ahead teacher trained locally, uploaded as runs/LA50e2e_s45_*), then the scored-row hard-label
# fine-tune on R, evaluated on H. Waits for the dataset, the dry-run gate of pod_run.sh, and LA50_READY. GPU 1.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
LOG=runs/pod_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
until grep -q "starting lanes" "$LOG" 2>/dev/null && [ -f LA50_READY ]; do
  grep -q POD_DRY_FAILED "$LOG" 2>/dev/null && { say "D3 lane: dry-run gate failed, not starting"; exit 1; }
  sleep 15
done
LA50=$(ls -d runs/LA50e2e_s45_2* | sort | tail -1)/checkpoints/epoch005.pt
say "START labels_trainLA50 gpu1 ($LA50)"
CUDA_VISIBLE_DEVICES=1 $PY -B write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA50 --batch 32 \
    --la "$LA50" > runs/pod_labels_trainLA50.log 2>&1
rc=$?; say "END labels_trainLA50 exit=$rc"; [ $rc -eq 0 ] || exit $rc
say "START D3_LA50_s42 gpu1"
CUDA_VISIBLE_DEVICES=1 $PY -B train_distill.py --name D3_LA50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 \
    --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LA50_la.npy --w-la 0.5 --alpha 0.0 \
    --no-export --base-cache none > runs/pod_D3_LA50_s42.log 2>&1
rc=$?; say "END D3_LA50_s42 exit=$rc"; [ $rc -eq 0 ] || exit $rc
CK=$(ls -d runs/D3_LA50_s42_2* | sort | tail -1)/checkpoints/epoch005.pt
say "START ftD3_LA50_H gpu1"
CUDA_VISIBLE_DEVICES=1 $PY -B ft_valid.py --init "$CK" --fold H --lr 1e-4 --name ftD3_LA50_H --no-export --base-cache none \
    > runs/pod_ftD3_LA50_H.log 2>&1
say "END ftD3_LA50_H exit=$?"
say "D3_LANE_DONE"
