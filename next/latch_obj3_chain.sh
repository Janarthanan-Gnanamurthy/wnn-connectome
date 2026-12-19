#!/usr/bin/env bash
# Corrected gate training, v3 (user 2026-11-06: "for the next beta=1 run can we do gamma = 1"). Replaces the second
# half of latch_obj2_chain.sh (whose bash was stopped; its beta 0.25 / gamma 2 training process kept running):
#   1 wait for ftLATCHobj2_b025_H to finish, then its gate grid on epoch 3 (as v2 would have run it)
#   2 beta 1.0 trained at gamma 1 (the decision rule consistent with the staircase loss; the old model ftLATCHdet_H was
#     trained the same way) with the 2% revision budget (gamma 1's natural rate, as the old model), learned per-class
#     thresholds, detached head, gated commits exempt, + 1.0 * exact-level miss share on big rows
#   3 gate grid on its epoch 3 decoded at gamma 1 AND gamma 2 (learned thresholds + fixed tau 0.2 / 0.3)
# Log runs/latch_local_chain7.log (OBJ3_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain7.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
pre=$(latest D_LATCHdet_s42)/checkpoints/epoch007.pt
b025=$(latest ftLATCHobj2_b025_H)
say "waiting for $b025 to finish"
until grep -q "\] done" "$b025/log.txt" 2>/dev/null; do
  sleep 30
  if [ $(( $(date +%s) - $(stat -c %Y "$b025/log.txt") )) -gt 900 ]; then say "beta 0.25 log silent for 15 min -> going on"; break; fi
done
say "END ftLATCHobj2_b025_H"
grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$b025/log.txt" | cut -c1-230 | sed "s/^/  [b025] /" >> "$LOG"
c="$b025/checkpoints/epoch003.pt"
if [ -f "$c" ]; then
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B latch_conf.py --ckpt "$c" --gammas 2 --taus 0.2 0.3 --keep-frac 0.5 \
    --rhos -1 --learned --tag obj2_b025_e3 > runs/latch_local_20261106/conf_obj2_b025_e3.log 2>&1
  say "gate grid b025 e3 exit=$?"
  grep -h "^|" runs/latch_local_20261106/conf_obj2_b025_e3.log | sed "s/^/  [b025 e3] /" >> "$LOG"
fi
name=ftLATCHobj3_b10_g1_H
say "START $name (beta 1.0, gamma 1, revision budget 0.02)"
CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$pre" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch \
  --latch-detach --latch-gamma 1 --latch-rate 0.02 --latch-conf-learn --latch-conf-keep-frac 0.5 --latch-hit 1.0 \
  --name "$name" --no-export --base-cache none > runs/lvy_ft_LATCHobj3_b10_g1_try1.log 2>&1
say "END $name exit=$?"
ft=$(latest "$name")
[ -n "$ft" ] && grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$ft/log.txt" | cut -c1-230 | sed "s/^/  [b10 g1] /" >> "$LOG"
c="$ft/checkpoints/epoch003.pt"
if [ -f "$c" ]; then
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 "$PY" -B latch_conf.py --ckpt "$c" --gammas 1 2 --taus 0.2 0.3 --keep-frac 0.5 \
    --rhos -1 --learned --tag obj3_b10_g1_e3 > runs/latch_local_20261106/conf_obj3_b10_g1_e3.log 2>&1
  say "gate grid b10 g1 e3 exit=$?"
  grep -h "^|" runs/latch_local_20261106/conf_obj3_b10_g1_e3.log | sed "s/^/  [b10 g1 e3] /" >> "$LOG"
fi
say "OBJ3_DONE"
