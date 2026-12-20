#!/usr/bin/env bash
# Confidence gate IN the training loop (user OK 2026-11-06, option 3): the detached latch fine-tune (same pretrain,
# same recipe as ftLATCHdet_H) with gamma 2 and the gate tau 0.2 / keep 0.1 active in training (soft gate in the
# staircase loss) and at evaluation; then the gamma-2 gate grid on fine-tune epochs 3 and 6 (latch_conf.py), to compare
# with the same grid on ftLATCHdet_H (trained without the gate). Laptop, one GPU job. Log runs/latch_local_chain4.log.
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/latch_gate_chain.sh"'
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain4.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
pre=$(latest D_LATCHdet_s42)/checkpoints/epoch007.pt
[ -f "$pre" ] || { say "MISSING $pre"; say "GATE_DONE (failed)"; exit 1; }
say "START ft_LATCHgate (init $pre)"
CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$pre" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch --latch-detach \
  --latch-gamma 2 --latch-conf-tau 0.2 --latch-conf-keep 0.1 --latch-conf-train --name ftLATCHgate_H --no-export \
  --base-cache none > runs/lvy_ft_LATCHgate_try1.log 2>&1
rc=$?
say "END ft_LATCHgate exit=$rc"
ft=$(latest ftLATCHgate_H)
[ -n "$ft" ] && grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$ft/log.txt" | cut -c1-230 | sed 's/^/  [ft] /' >> "$LOG"
for e in 3 6; do
  c="$ft/checkpoints/epoch00$e.pt"
  [ -f "$c" ] || continue
  say "START gate grid e$e"
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B latch_conf.py --ckpt "$c" --gammas 2 --taus 0.2 0.25 0.3 0.35 0.4 \
    --drops 0.1 --rhos -1 --tag gatetrain_e$e > "runs/latch_local_20261106/conf_gatetrain_e$e.log" 2>&1
  say "END gate grid e$e exit=$?"
  grep -h "^|" "runs/latch_local_20261106/conf_gatetrain_e$e.log" | sed "s/^/  [e$e] /" >> "$LOG"
done
say "GATE_DONE"
