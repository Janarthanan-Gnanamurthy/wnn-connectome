#!/usr/bin/env bash
# Level head, stage 2: PRETRAIN with the level loss on the 10,607 train sequences (D1 recipe: 2x128, seed 42,
# 0.5 causal + 0.5 LA25 soft labels, 5 ep, train only) + lambda_level 0.1, then the R fine-tune with lambda_level 1.0,
# then level_eval.py. Local RTX 4060, one job at a time. Log runs/lv_20261104/chain2.log (LV2_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain2.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
say "LV2 chain start (free RAM $(powershell -NoProfile -Command '[math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB,1)') GB)"
step D_LVpre_s42 train_distill.py --name D_LVpre_s42 --no-include-valid --seed 42 --epochs 5 --batch 32 \
     --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
     --lambda-level 0.1 --no-export --base-cache none || { say "pretrain FAILED"; say "LV2_DONE"; exit 1; }
CK="$(ls -d runs/D_LVpre_s42_2* | sort | tail -1)/checkpoints/epoch005.pt"
step ftLVpre_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --name ftLVpre_H --no-export --base-cache none
step eval_LVpre level_eval.py --run ftLVpre_H --epoch 6 --tag LVpre
say "LV2_DONE"
