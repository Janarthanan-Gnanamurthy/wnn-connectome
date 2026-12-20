#!/usr/bin/env bash
# A4 only (user, 23:13): gentle smoothed truth  yt = 0.15 * Gauss_sigma3(clip y) + 0.85 * teacher  (labels/trainTX_s3a15.npy),
# same 2x128 screen as C0 (batch 32, 3 epochs, seed 42), after tx_chain3.sh (C0) writes TX2_DONE; report; TX3_DONE.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe; L=runs/tx_20261109
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
until grep -q "TX2_DONE" "$L/chain.log" 2>/dev/null; do sleep 20; done
say "START A4"
"$PY" -B train_distill.py --name TX_A4_h128_s42 --no-include-valid --batch 32 --seed 42 --epochs 3 --hidden 128 --layers 2 \
  --no-export --base-cache none --labels-causal labels/trainTX_s3a15.npy --w-la 0.0 --alpha 0.0 > "$L/A4.log" 2>&1
say "END A4 exit=$? $(grep -E 'epoch [0-9] eval' "$L/A4.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_report.py > "$L/REPORT.txt" 2>&1
say "report written"; say TX3_DONE
