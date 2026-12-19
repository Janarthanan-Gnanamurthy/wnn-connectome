#!/usr/bin/env bash
# MTP test (user 2026-11-06: "build it and run A and B"). The LB-best fine-tune recipe exactly (pretrain D256_s42 epoch 7,
# fold H, lr 1e-4, 6 epochs, batch 32, chunk 1000, u 0.1, floor 0, corr 0.15, batch norm, seed 42, AdamW moments
# loaded) + MTP heads: targets at +8/+32/+128 rows (lambda 0.2, weights .5/.3/.2), input changes at +8/+32 (lambda 0.05).
#   A: heads only shape training (dropped at export: same submission size and speed as LB-best)
#   B: + compare head: the output also sees the detached forecasts
# Control: LB-best's own fine-tune (ftD256_H, H 0.6798 at epoch 3; laptop-reproduced 0.67979). One GPU job at a time.
# Launch: Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/mtp_chain.sh"'
# Log runs/mtp_20261106/chain.log (MTP_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/mtp_20261106
mkdir -p "$D"
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
COMMON=(--init runs/D256_s42_20261027_032829/checkpoints/epoch007.pt --fold H --lr 1e-4 --epochs 6 --batch 32
        --chunk-len 1000 --u 0.1 --w-floor 0 --lambda-corr 0.15 --norm batch --seed 42 --base-cache none --no-export
        --mtp --mtp-offsets 8,32,128 --mtp-weights 0.5,0.3,0.2 --lambda-mtp 0.2 --mtp-x-offsets 8,32 --lambda-mtp-x 0.05)
say "START (control: LB-best fine-tune, H 0.6798 at epoch 3)"
for arm in A B; do
  extra=()
  [ "$arm" = B ] && extra=(--mtp-compare)
  say "arm $arm start"
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py "${COMMON[@]}" "${extra[@]}" --name "ftMTP_${arm}_H" \
    > "$D/$arm.log" 2>&1
  rc=$?
  say "arm $arm exit=$rc"
  grep -h -E "epoch [0-9] eval \(256" "$D/$arm.log" | sed "s/^/  [$arm] /" >> "$LOG"
done
say "MTP_DONE"
