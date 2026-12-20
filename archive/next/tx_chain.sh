#!/usr/bin/env bash
# Truth-injected label screen (2026-11-09, user-directed): build the label files (CPU), wait for AC power, then four 2x128
# pretrains (batch 32, 3 epochs, seed 42; the i1book-pilot screening recipe) one after the other on the laptop GPU:
#   C0 control (0.66505 label) | A1 --alpha 0.15 | A2 trainTX_cls (truth on u.241/u.469) | A3 trainTX_sgn (true direction x teacher size)
# then tx_report.py -> runs/tx_20261109/REPORT.txt; TX_DONE in runs/tx_20261109/chain.log.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe; L=runs/tx_20261109
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
say "start: building label files"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B build_truth_labels.py --variants cls,sgn >> "$L/build.log" 2>&1 || { say "label build FAILED"; say TX_DONE; exit 1; }
say "labels built: $(ls -la labels/trainTX_cls.npy labels/trainTX_sgn.npy | awk '{print $5, $9}' | tr '\n' ' ')"
until [ "$(powershell -NoProfile -Command '(Get-CimInstance Win32_Battery).BatteryStatus' | tr -d '\r ')" = "2" ]; do
  say "waiting for AC power"; sleep 120
done
say "on AC power, starting the GPU arms"
BASE=(--no-include-valid --batch 32 --seed 42 --epochs 3 --hidden 128 --layers 2 --no-export --base-cache none)
TEACH=(--labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5)
run() { local tag=$1; shift; say "START $tag"; "$PY" -B train_distill.py --name "TX_${tag}_h128_s42" "${BASE[@]}" "$@" > "$L/${tag}.log" 2>&1; say "END $tag exit=$? $(grep -E 'epoch [0-9] eval' "$L/${tag}.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"; }
say "smoke: A3 label file, 2 train seqs"
"$PY" -B train_distill.py --name TX_smoke_h128 --no-include-valid --batch 2 --seed 42 --epochs 1 --max-train-seqs 2 --hidden 128 --layers 2 --no-export --base-cache none --labels-causal labels/trainTX_sgn.npy --w-la 0.0 --alpha 0.0 > "$L/smoke.log" 2>&1 || { say "SMOKE FAILED (see $L/smoke.log)"; say TX_DONE; exit 1; }
say "smoke OK"
run C0 "${TEACH[@]}" --alpha 0.0
run A1 "${TEACH[@]}" --alpha 0.15
run A2 --labels-causal labels/trainTX_cls.npy --w-la 0.0 --alpha 0.0
run A3 --labels-causal labels/trainTX_sgn.npy --w-la 0.0 --alpha 0.0
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_report.py > "$L/REPORT.txt" 2>&1
say "report written"; say TX_DONE
