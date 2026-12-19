#!/usr/bin/env bash
# MTP from pretraining, 2x128 (user 2026-11-06: "try this approach with a pretrain of a small model like 2x128").
# = the D1 recipe exactly (train_distill: train.parquet only, batch 32, seed 42, 5 epochs, trainy loss on 0.5 causal +
#   0.5 LA25 labels, alpha 0; then ft_valid on R: lr 1e-4, 6 epochs, u 0.1, floor 0, corr 0.15, batch norm) + MTP heads in
#   BOTH stages (hard targets at +8/+32/+128, lambda 0.2; input changes at +8/+32, lambda 0.05), then the test-time
#   evaluation (forecast skill, temporal ensemble, self-correction) on the fine-tuned epochs 3 and 6.
# Control: D1 (runs/D1_s42_LAe2e_20261027_011125: pretrain H e1-5 0.6684/0.6718/0.6719/0.6724/0.6723;
#   runs/ftD1_H_hard_20261027_015623: ft e1-6 0.6738/0.6753/0.6763/0.6758/0.6763/0.6767).
# Log runs/mtp_pre_20261106/chain.log (MTPPRE_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/mtp_pre_20261106
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
MTP=(--mtp --mtp-offsets 8,32,128 --mtp-weights 0.5,0.3,0.2 --lambda-mtp 0.2 --mtp-x-offsets 8,32 --lambda-mtp-x 0.05)
say "START pretrain D1MTP (control D1: pretrain e5 0.6723, ft e3 0.6763 / e6 0.6767)"
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B train_distill.py --name D1MTP_s42_LAe2e --no-include-valid --batch 32 \
  --seed 42 --epochs 5 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 \
  --alpha 0.0 --no-export "${MTP[@]}" > "$D/pre.log" 2>&1
say "pretrain exit=$?"
grep -h -E "epoch [0-9] eval \(256" "$D/pre.log" | sed "s/^/  [pre] /" >> "$LOG"
pre=$(ls -d runs/D1MTP_s42_LAe2e_2* 2>/dev/null | sort | tail -1)
if [ ! -f "$pre/checkpoints/epoch005.pt" ]; then say "no pretrain epoch 5 checkpoint -> stop"; say "MTPPRE_DONE"; exit 1; fi
OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$pre/checkpoints/epoch005.pt" --fold H --lr 1e-4 \
  --epochs 6 --batch 32 --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42 --base-cache none \
  --no-export "${MTP[@]}" --name ftD1MTP_H > "$D/ft.log" 2>&1
say "fine-tune exit=$?"
grep -h -E "epoch [0-9] eval \(256" "$D/ft.log" | sed "s/^/  [ft] /" >> "$LOG"
ft=$(ls -d runs/ftD1MTP_H_2* 2>/dev/null | sort | tail -1)
for e in 3 6; do
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B mtp_eval.py --ckpt "$ft/checkpoints/epoch00$e.pt" --tag "e$e" \
    > "$D/eval_e$e.log" 2>&1
  say "eval e$e exit=$?"
  sed -n '/^model output/,/^\[.*done/p' "$D/eval_e$e.log" | sed "s/^/  [eval e$e] /" >> "$LOG"
done
say "MTPPRE_DONE"
