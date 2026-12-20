#!/usr/bin/env bash
# 2026-11-13 user: "audit the basics, let's go for the long shot". AUDIT FINDING: the training loop runs all 20 chunks of
# one batch back to back = 20 consecutive optimizer steps on the same 64 sequences. Test = INTERLEAVED TBPTT: the exact
# LB-best pretrain command (runs/DBT_L3H320_s42_20261108_004503) + --interleave 6 (same rows/steps/schedule, only the step
# order changes). Reference (5090, H EMA) e1-e7 0.67299/0.67547/0.67603/0.67641/0.67640/0.67653/0.67662; laptop drift ~0.0003.
# Then the LB-best fine-tune (ft_valid --fold H --lr 1e-4 --epochs 6 --stop-after 3); reference ft e1-e3
# 0.67735/0.68034/0.67969 (non-fine e2 0.60570). Markers in chain.log; ILV_DONE at the end.
cd /d/wnn_connectome_starterpack/next || exit 1
D=runs/ilv_20261113; L=$D/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
PY=../venv/Scripts/python.exe
pre() {
  $PY -u train_distill.py --name DILV$1_L3H320_s42 --no-include-valid --lr 6e-4 --seed 42 \
    --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
    --no-export --base-cache none --hidden 320 --layers 3 --batch 64 --epochs 7 --interleave $1 > $D/pre_k$1.log 2>&1
}
say "START pretrain DILV6 (LB-best recipe + --interleave 6)"
K=6
if ! pre 6; then
  if grep -q -i "out of memory" $D/pre_k6.log; then
    say "K=6 OOM -> retry with K=4"; rm -rf runs/DILV6_L3H320_s42_2*; K=4
    pre 4 || { say "FAILED pretrain K=4 ($D/pre_k4.log)"; say "ILV_DONE"; exit 1; }
  else
    say "FAILED pretrain K=6 ($D/pre_k6.log)"; say "ILV_DONE"; exit 1
  fi
fi
P=$(ls -d runs/DILV${K}_L3H320_s42_2* | tail -1)
say "DONE pretrain $P $(grep -E 'epoch [0-9]+ eval' $P/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
say "START ftDILV${K}_H (LB-best ft recipe)"
$PY -u ft_valid.py --init $P/checkpoints/epoch007.pt --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name ftDILV${K}_H \
  --no-export --base-cache none > $D/ft.log 2>&1 \
  && say "DONE ft $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftDILV${K}_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
  || say "FAILED ft ($D/ft.log)"
say "ILV_DONE"
