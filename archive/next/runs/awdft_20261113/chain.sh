#!/usr/bin/env bash
# 2026-11-13 user: "bigger models clearly overfit! do something about it!" -> AWD RNN regularisation in the FINE-TUNE only:
# LB-best pretrain epoch007 + the LB-best ft recipe (--fold H --lr 1e-4 --epochs 6) + --wdrop 0.3 --locked-drop --in-drop 0.1,
# all 6 epochs (does it remove the post-e2 collapse / raise the peak?). Reference (5090) ft e1-e6
# 0.67735/0.68034/0.67969/0.67460/0.66796/0.66021; laptop control e1 0.677303 e2 0.680108.
cd /d/wnn_connectome_starterpack/next || exit 1
D=runs/awdft_20261113; L=$D/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
PY=../venv/Scripts/python.exe
say "START ftAWD_LB_H (LB-best epoch007 + AWD ft, 6 ep)"
$PY -u ft_valid.py --init runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt --fold H --lr 1e-4 --epochs 6 \
  --name ftAWD_LB_H --wdrop 0.3 --locked-drop --in-drop 0.1 --no-export --base-cache none > $D/ft.log 2>&1 \
  && say "DONE $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftAWD_LB_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  || say "FAILED ($D/ft.log)"
say "AWDFT_DONE"
