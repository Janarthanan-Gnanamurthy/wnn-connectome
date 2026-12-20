#!/usr/bin/env bash
# After mtp_chain.sh (MTP_DONE): test-time use of the MTP heads on H for arms A and B, epoch 3 (mtp_eval.py).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/mtp_20261106
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
until grep -q MTP_DONE "$LOG" 2>/dev/null; do sleep 20; done
for arm in A B; do
  run=$(ls -d runs/ftMTP_${arm}_H_2* 2>/dev/null | grep -v ABORTED | sort | tail -1)
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B mtp_eval.py --ckpt "$run/checkpoints/epoch003.pt" --tag "$arm" \
    > "$D/eval_$arm.log" 2>&1
  say "eval $arm exit=$?"
  sed -n '/^model output/,/^\[.*done/p' "$D/eval_$arm.log" | sed "s/^/  [eval $arm] /" >> "$LOG"
done
say "EVAL_DONE"
