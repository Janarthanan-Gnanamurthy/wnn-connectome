#!/usr/bin/env bash
# Local part of Phase C after moving D256 / D256jy / D2 / hybrid to the Lium pod:
# wait for the running LA50 teacher, write its labels, then D3_LA50 (H128 seed 42, labels 0.5 causal + 0.5 LA50) + fine-tune.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseC_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
step() { local name=$1; shift; say "START $name"; "$PY" -B "$@" > "runs/phaseC_$name.log" 2>&1; local rc=$?; say "END $name exit=$rc"; return $rc; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "local chain: controller replaced (pod takes D256, D256jy, D2, hybrid); waiting for LA50"
until grep -qE "\] done$|Traceback" runs/phaseC_LA50.log 2>/dev/null; do sleep 20; done
if grep -q Traceback runs/phaseC_LA50.log; then say "LA50 FAILED"; exit 1; fi
say "END LA50 (detected done)"
LA50CK=$(latest LA50e2e_s45)/checkpoints/epoch005.pt
step labels_trainLA50 write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA50 --batch 32 --la "$LA50CK"
step labels_validLA50 write_labels.py --kind valid --groups all --out-dir labels --tag validLA_LA50 --batch 32 --la "$LA50CK"
if step D3_LA50 train_distill.py --name D3_LA50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --fp16-pkg \
     --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LA50_la.npy --w-la 0.5 --alpha 0.0; then
  CK=$(latest D3_LA50_s42)/checkpoints/epoch005.pt
  step ftD3_LA50_H ft_valid.py --init "$CK" --fold H --lr 1e-4 --name ftD3_LA50_H --fp16-pkg
fi
say "LOCAL_C_DONE"
