#!/usr/bin/env bash
# 2026-11-15 last day, ~16:36 UTC. Completes the 2x2 {standard, Siamese} x {Pearson weight 0.15, 1.0} on soft labels:
#   DC320: the LB-best recipe exactly (dense 3x320, soft labels trainBig2 + LAe2e, dropout 0.10, wd 0.01, lr 6e-4, 7 ep)
#          + the correlation-first objective --lambda-corr 1.0   (dense x 0.15 = the LB-best itself; Siamese x 0.15 =
#          SIA320; Siamese x 1.0 = SIC320 of pod_siam_soft.sh)
# Then the LB-best ft (stop after 3). Log runs/dc_chain.log (DC_DONE).
# Control: pretrain H e1-e7 0.67299/0.67547/0.67603/0.67641/0.67640/0.67653/0.67662, ft e2 0.68034 / non-fine 0.60570.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/dc_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "DC_START lane DC320 (dense 3x320, soft labels, lambda-corr 1.0, 7 epochs)"
if python3 -u train_distill.py --name DCORR_DC320_s42 --no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy \
     --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none --batch 64 \
     --hidden 320 --layers 3 --wd 0.01 --lr 6e-4 --epochs 7 --dropout 0.10 --lambda-corr 1.0 > runs/laba_pre_DC320_try1.log 2>&1; then
  d=$(latest DCORR_DC320_s42)
  say "PRE_DC320_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
  python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
    --name ftDCORR_DC320_H --no-export --base-cache none > runs/laba_ft_DC320_try1.log 2>&1 \
    && say "FT_DC320_DONE" || say "FT_DC320_FAILED"
else
  say "PRE_DC320_FAILED (runs/laba_pre_DC320_try1.log)"
fi
say "DC_DONE"
