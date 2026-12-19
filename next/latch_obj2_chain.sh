#!/usr/bin/env bash
# Corrected gate training, v2 (2026-11-06). v1 (latch_obj_chain.sh) was stopped after epoch 1 because
#   (a) the learned thresholds could not move at lr 1e-4 (0.199-0.209 after an epoch) -> now TAU_GAIN 30 in latch.py
#   (b) the 2% revision budget is tighter than gamma 2's natural rate (~2.4%), which suppressed revisions (price 2.8,
#       12 off-marker jumps / 1000 rows vs 20 for the old model at gamma 2) -> now --latch-rate 0.024
# Objective: learned per-class gate thresholds (init 0.2, keep = tau / 2) fitted on R; gate gradient stops at the level
# head's probabilities; gated commits exempt from the revision budget; + beta * exact-level miss share on big target rows.
# Detached latch pretrain e7 -> fine-tune gamma 2, lr 1e-4, 6 epochs, level CE 1.0; beta 0.25 and 1.0; then the gate
# grid with the learned thresholds on fine-tune epoch 3. Log runs/latch_local_chain6.log (OBJ2_DONE).
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/latch_obj2_chain.sh"'
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain6.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
pre=$(latest D_LATCHdet_s42)/checkpoints/epoch007.pt
[ -f "$pre" ] || { say "MISSING $pre"; say "OBJ2_DONE (failed)"; exit 1; }
for beta in 0.25 1.0; do
  tag=$(echo "$beta" | tr -d '.')
  name=ftLATCHobj2_b${tag}_H
  say "START $name (beta $beta)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$pre" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch \
    --latch-detach --latch-gamma 2 --latch-rate 0.024 --latch-conf-learn --latch-conf-keep-frac 0.5 --latch-hit "$beta" \
    --name "$name" --no-export --base-cache none > "runs/lvy_ft_LATCHobj2_b${tag}_try1.log" 2>&1
  say "END $name exit=$?"
  ft=$(latest "$name")
  [ -n "$ft" ] && grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$ft/log.txt" | cut -c1-230 | sed "s/^/  [b$tag] /" >> "$LOG"
  c="$ft/checkpoints/epoch003.pt"
  if [ -f "$c" ]; then
    OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B latch_conf.py --ckpt "$c" --gammas 2 --taus 0.2 0.3 --keep-frac 0.5 \
      --rhos -1 --learned --tag obj2_b${tag}_e3 > "runs/latch_local_20261106/conf_obj2_b${tag}_e3.log" 2>&1
    say "gate grid b$tag e3 exit=$?"
    grep -h "^|" "runs/latch_local_20261106/conf_obj2_b${tag}_e3.log" | sed "s/^/  [b$tag e3] /" >> "$LOG"
  fi
done
say "OBJ2_DONE"
