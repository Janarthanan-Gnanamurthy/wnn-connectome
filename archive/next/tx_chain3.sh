#!/usr/bin/env bash
# After tx_chain2.sh (A3) writes TX_DONE: restart the control C0 (2x128, batch 32, 3 epochs, seed 42, 0.66505 labels)
# on the same setup (user: "restart C0 after A3"), then rerun tx_report.py; TX2_DONE at the end.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe; L=runs/tx_20261109
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
until grep -q "TX_DONE" "$L/chain.log" 2>/dev/null; do sleep 20; done
say "START C0 (restart)"
"$PY" -B train_distill.py --name TX_C0_h128_s42 --no-include-valid --batch 32 --seed 42 --epochs 3 --hidden 128 --layers 2 \
  --no-export --base-cache none --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy \
  --w-la 0.5 --alpha 0.0 > "$L/C0b.log" 2>&1
say "END C0 exit=$? $(grep -E 'epoch [0-9] eval' "$L/C0b.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_report.py > "$L/REPORT.txt" 2>&1
say "report written"; say TX2_DONE
