#!/usr/bin/env bash
# Level head, stage 3: SEQUENCE model. From the level-pretrained student (D_LVpre e5), R fine-tune with the causal
# filter NLL (learned per-class transitions, lambda_seq 1.0, no per-row CE), 6 ep; then level_eval.py (own filter).
# Waits for LV2_DONE (one GPU job at a time). Log runs/lv_20261104/chain3.log (LV3_DONE).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/lv_20261104/chain3.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/lv_20261104/$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
say "LV3 waiting for LV2_DONE"
until grep -q LV2_DONE runs/lv_20261104/chain2.log 2>/dev/null; do sleep 30; done
CK="$(ls -d runs/D_LVpre_s42_2* | sort | tail -1)/checkpoints/epoch005.pt"
[ -f "$CK" ] || { say "no pretrained level checkpoint, stop"; say "LV3_DONE"; exit 1; }
step ftLVseq_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --epochs 6 --lambda-seq 1.0 --name ftLVseq_H --no-export --base-cache none
step eval_LVseq level_eval.py --run ftLVseq_H --epoch 6 --tag LVseq
say "LV3_DONE"
