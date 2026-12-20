#!/usr/bin/env bash
# User 2026-11-10 ("okay, try that!"): direct teacher-ceiling test. C0 recipe (2x128, batch 32, 3 epochs, seed 42,
# train only) with the causal teacher REMOVED from the label: --w-la 1.0 -> L = look-ahead teacher LAe2e only.
# Then the same fine-tune as ftTX_C0_H (R, lr 1e-4, 6-epoch cosine stopped after 3) and paired reports vs C0.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe; L=runs/tx_20261109
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/w1_chain.log"; }
say "START W1 pretrain"
"$PY" -B train_distill.py --name TX_W1_h128_s42 --no-include-valid --batch 32 --seed 42 --epochs 3 --hidden 128 --layers 2 \
  --no-export --base-cache none --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy \
  --w-la 1.0 --alpha 0.0 > "$L/W1.log" 2>&1
rc=$?
say "END W1 pretrain exit=$rc $(grep -E 'epoch [0-9] eval' "$L/W1.log" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
[ $rc -eq 0 ] || { say W1_DONE; exit 1; }
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_pair_report.py TX_C0_h128_s42 TX_W1_h128_s42 "PRETRAIN: look-ahead label only (w_la 1.0)" \
  > "$L/W1_REPORT_pre.txt" 2>&1
say "pretrain report written"
INIT=$(ls -d runs/TX_W1_h128_s42_2* | sort | tail -1)/checkpoints/epoch003.pt
"$PY" -B ft_valid.py --init "$INIT" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name ftTX_W1_H \
  --no-export --base-cache none > "$L/ftW1.log" 2>&1
rc=$?
say "END ftW1 exit=$rc $(grep -oE 'epoch [0-9] eval[^:]*: WP [0-9.]*' "$L/ftW1.log" | sed 's/ eval[^:]*: WP/:/' | tr '\n' ' ')"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B tx_pair_report.py ftTX_C0_H ftTX_W1_H "FINE-TUNED: look-ahead label only (w_la 1.0)" \
  > "$L/W1_REPORT_ft.txt" 2>&1
say "ft report written"; say W1_DONE
