#!/usr/bin/env bash
# 2026-11-13 step 2: the BIGGER model with the AWD fine-tune. SR416 pretrain epoch010 (H 0.67737, better than LB-best
# pretrain 0.67662) whose standard ft collapsed (e1-e3 0.67659/0.67876/0.67479; ft e2 NF 0.60412 < LB-best 0.60570).
# Same LB-best ft recipe + AWD (--wdrop 0.3 --locked-drop --in-drop 0.1), dropout 0.25 (= its pretrain), stop after 4.
cd /d/wnn_connectome_starterpack/next || exit 1
D=runs/awdft_20261113; L=$D/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
PY=../venv/Scripts/python.exe
sleep 5
for t in 1 2; do
  say "START ftAWD_SR416_H (SR416 epoch010 + AWD ft, dropout 0.25, stop after 4)"
  $PY -u ft_valid.py --init $(ls -d runs/DBR_SR416_s42_2* | tail -1)/checkpoints/epoch010.pt --fold H --lr 1e-4 --epochs 6 \
  --stop-after 4 --dropout 0.25 --name ftAWD_SR416_H --wdrop 0.3 --locked-drop --in-drop 0.1 --no-export --base-cache none \
  > $D/ft_sr416_try$t.log 2>&1 \
  && { say "DONE SR416 $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftAWD_SR416_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  ; break; } || { say "FAILED SR416 try $t"; rm -rf runs/ftAWD_SR416_H_2*; sleep 30; }
done
say "AWDFT3_DONE"
