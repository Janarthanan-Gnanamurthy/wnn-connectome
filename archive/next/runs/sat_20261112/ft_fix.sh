#!/usr/bin/env bash
# 04:50 fix: ftDPA_H failed twice on loading the pretrain's 2-group optimizer state (prev-aux head group); trainloop.
# build_optimizer now keeps only the model's group. Runs the fine-tune; on a NEW failure retries once.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
P=$(ls -d runs/DPA_L3H320_s42_2* | grep -v _r_ | tail -1)
for try in 1 2; do
  say "START ftDPA_H (fixed optimizer load, try $try)"
  ../venv/Scripts/python.exe -u ft_valid.py --init $P/checkpoints/epoch007.pt --fold H --lr 1e-4 --epochs 6 --name ftDPA_H \
    --no-export --base-cache none --prev-aux 0.3 > runs/sat_20261112/ftDPA_H.out 2>&1 \
    && { say "DONE ftDPA_H $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftDPA_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"; break; } \
    || say "FAILED ftDPA_H try $try"
done
say "FTFIX_DONE"
