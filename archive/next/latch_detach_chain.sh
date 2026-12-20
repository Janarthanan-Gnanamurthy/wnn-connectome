#!/usr/bin/env bash
# Second laptop run (user choice 2026-11-06): once the end-to-end latch pretrain (pod_latch.sh with LOCAL=1, log
# runs/latch_local_chain.log) has written LVY_DONE, run the SAME pretrain with --latch-detach (staircase gradients
# stop at the GRU; the backbone trains as in LV256), one retry on failure. Log runs/latch_local_chain2.log (DET_DONE).
# Detached from PowerShell:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/latch_detach_chain.sh"'
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain2.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
say "waiting for the end-to-end run (LVY_DONE in runs/latch_local_chain.log)"
until grep -q LVY_DONE runs/latch_local_chain.log 2>/dev/null; do sleep 60; done
sleep 30                                                    # let the first process release the GPU
rc=1
for try in 1 2; do
  say "START pre_LATCHdet (try $try)"
  CUDA_VISIBLE_DEVICES=0 "$PY" -B train_distill.py --name D_LATCHdet_s42 --no-include-valid --seed 42 --hidden 256 \
    --epochs 7 --batch 64 --lr 6e-4 --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy \
    --w-la 0.5 --alpha 0.0 --lambda-level 0.1 --latch --latch-detach --no-export --base-cache none \
    > "runs/lvy_pre_LATCHdet_try${try}.log" 2>&1
  rc=$?
  say "END pre_LATCHdet exit=$rc"
  [ $rc -eq 0 ] && break
  sleep 60
done
d=$(ls -d runs/D_LATCHdet_s42_2* 2>/dev/null | sort | tail -1)
[ -n "$d" ] && grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$d/log.txt" | sed 's/^/  /' >> "$LOG"
say "DET_DONE"
