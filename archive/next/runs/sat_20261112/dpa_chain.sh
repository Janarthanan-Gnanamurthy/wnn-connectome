#!/usr/bin/env bash
# user 2026-11-12: "yes go with the plan, run it on the laptop" -- pretrain WITH the previous-level aux head, alone on
# the GPU after step 1 (SAT_DONE): the exact LB-best pretrain command (DBT_L3H320_s42) + --prev-aux 0.3; then an
# all-valid eval of the new pretrain vs the LB-best pretrain; then the LB-best fine-tune recipe + --prev-aux 0.3 (6 ep).
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
PY=../venv/Scripts/python.exe
until grep -q SAT_DONE $L 2>/dev/null; do sleep 30; done
say "START DPA_L3H320_s42 pretrain (LB-best recipe + prev-aux 0.3)"
$PY -u train_distill.py --name DPA_L3H320_s42 --no-include-valid --lr 6e-4 --seed 42 \
  --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
  --no-export --base-cache none --hidden 320 --layers 3 --batch 64 --epochs 7 --prev-aux 0.3 \
  > runs/sat_20261112/DPA_pre.out 2>&1 || { say "FAILED DPA_L3H320_s42"; say "DPA_DONE"; exit 1; }
P=$(ls -d runs/DPA_L3H320_s42_2* | tail -1)
say "DONE DPA_L3H320_s42 $(grep -E 'epoch [0-9]+ eval' $P/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
say "START all-valid eval DPA vs LB-best pretrain"
$PY -u eval_all_valid.py --out runs/allvalid_dpa --models L3H320_big2 --ckpt "DPA=$P/checkpoints/epoch007.pt=LB-best recipe + prev-aux 0.3" \
  > runs/sat_20261112/allvalid_dpa.out 2>&1 && say "DONE all-valid: $(grep -E '^\| DPA ' runs/allvalid_dpa/REPORT.md | cut -c1-200)" || say "FAILED all-valid eval"
say "START ftDPA_H (LB-best ft recipe + prev-aux 0.3)"
$PY -u ft_valid.py --init $P/checkpoints/epoch007.pt --fold H --lr 1e-4 --epochs 6 --name ftDPA_H --no-export \
  --base-cache none --prev-aux 0.3 > runs/sat_20261112/ftDPA_H.out 2>&1 \
  && say "DONE ftDPA_H $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftDPA_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  || say "FAILED ftDPA_H"
say "DPA_DONE"
