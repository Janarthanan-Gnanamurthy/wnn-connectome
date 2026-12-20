#!/usr/bin/env bash
# Continuation of tx_chain.sh (2026-11-09 22:38): the user had already tested A1 (alpha 0.15) and A2 (truth on u.241/u.469),
# both negative, so only A3 (true direction x teacher size) runs after the control C0 (training PID 16408, left running).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe; L=runs/tx_20261109
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
say "chain shell replaced: A1/A2 dropped (already tested by the user, negative); waiting for C0 (PID 16408) to finish"
while "$PY" -c "import psutil,sys; sys.exit(0 if psutil.pid_exists(16408) else 1)"; do sleep 30; done
say "END C0 $(grep -E 'epoch [0-9] eval' "$L/C0.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
BASE=(--no-include-valid --batch 32 --seed 42 --epochs 3 --hidden 128 --layers 2 --no-export --base-cache none)
say "START A3"
"$PY" -B train_distill.py --name TX_A3_h128_s42 "${BASE[@]}" --labels-causal labels/trainTX_sgn.npy --w-la 0.0 --alpha 0.0 > "$L/A3.log" 2>&1
say "END A3 exit=$? $(grep -E 'epoch [0-9] eval' "$L/A3.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_report.py > "$L/REPORT.txt" 2>&1
say "report written"; say TX_DONE
