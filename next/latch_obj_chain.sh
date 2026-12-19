#!/usr/bin/env bash
# Corrected gate training (2026-11-06): two fine-tunes of the detached latch pretrain with the fixed objective
#   - learned per-class gate thresholds (init 0.2, keep = tau / 2), fitted on R in training (no selection on H)
#   - the gate's gradient stops at the level head's probabilities (head stays cross-entropy calibrated)
#   - gated commits exempt from the 2% revision budget
#   - + beta * exact-level miss share on big target rows (|y| >= 1), beta 0.25 and 1.0
# Same recipe otherwise (gamma 2, lr 1e-4, 6 epochs, level CE 1.0, detached). Then the gate grid with the learned
# thresholds on fine-tune epoch 3 of each. Laptop, one GPU job at a time. Log runs/latch_local_chain5.log (OBJ_DONE).
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/latch_obj_chain.sh"'
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain5.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
pre=$(latest D_LATCHdet_s42)/checkpoints/epoch007.pt
[ -f "$pre" ] || { say "MISSING $pre"; say "OBJ_DONE (failed)"; exit 1; }
for beta in 0.25 1.0; do
  tag=$(echo "$beta" | tr -d '.')
  name=ftLATCHobj_b${tag}_H
  say "START $name (beta $beta)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$pre" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch \
    --latch-detach --latch-gamma 2 --latch-conf-learn --latch-conf-keep-frac 0.5 --latch-hit "$beta" \
    --name "$name" --no-export --base-cache none > "runs/lvy_ft_LATCHobj_b${tag}_try1.log" 2>&1
  say "END $name exit=$?"
  ft=$(latest "$name")
  [ -n "$ft" ] && grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$ft/log.txt" | cut -c1-230 | sed "s/^/  [b$tag] /" >> "$LOG"
  c="$ft/checkpoints/epoch003.pt"
  if [ -f "$c" ]; then
    OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B latch_conf.py --ckpt "$c" --gammas 2 --taus 0.2 0.3 --keep-frac 0.5 \
      --rhos -1 --learned --tag obj_b${tag}_e3 > "runs/latch_local_20261106/conf_obj_b${tag}_e3.log" 2>&1
    say "gate grid b$tag e3 exit=$?"
    grep -h "^|" "runs/latch_local_20261106/conf_obj_b${tag}_e3.log" | sed "s/^/  [b$tag e3] /" >> "$LOG"
  fi
done
say "OBJ_DONE"
