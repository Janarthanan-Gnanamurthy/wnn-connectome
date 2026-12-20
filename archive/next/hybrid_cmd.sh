#!/usr/bin/env bash
# Phase C step 6: hybrid student HYB256_s42 = HybridTCNGRU (causal gated TCN d=1,2,4,8 + 2x256 highway GRU + local
# multi-query attention, window 64; 1,691,174 params), pretrained on train with soft labels (0.5 causal mean + 0.5 LA25,
# alpha 0), then the scored-row hard-label fine-tune of its last checkpoint on R (--fold H --lr 1e-4), evaluated on H
# through NL.predict_groups. Both wrappers force --no-export (no ONNX / C engine for the hybrid).
# Run from next/ (phaseC_overnight.sh and pod_run.sh cd there first). Writes runs/HYB256_s42_*, runs/ftHYB256_H_*,
# runs/phaseC_HYB256.log, runs/phaseC_ftHYB256_H.log.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
PY=../venv/Scripts/python.exe
[ -x "$PY" ] || PY=python3            # Lium pod: no Windows venv
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%T)] $*"; }
LC=labels/trainC_causal_mean.npy
LA=labels/trainLA_LAe2e_la.npy
for f in "$LC" "$LA"; do [ -f "$f" ] || { say "missing label file $f"; exit 1; }; done

say "START HYB256_s42 (PY=$PY)"
"$PY" -B train_distill_hybrid.py --name HYB256_s42 --no-include-valid --batch 64 --lr 6e-4 --epochs 7 --seed 42 \
    --hy-hidden 256 --hy-u-dim 128 --hy-tcn-ch 128 --hy-dilations 1,2,4,8 --hy-attn-heads 4 --hy-attn-head-dim 32 \
    --hy-attn-window 64 --hy-layers 2 \
    --labels-causal "$LC" --labels-la "$LA" --w-la 0.5 --alpha 0.0 > runs/phaseC_HYB256.log 2>&1
rc=$?
say "END HYB256_s42 exit=$rc"
[ $rc -eq 0 ] || exit $rc

RUN=$(ls -d runs/HYB256_s42_2* 2>/dev/null | sort | tail -1)
CK=$(ls "$RUN"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1)
if [ -z "$RUN" ] || [ -z "$CK" ]; then say "SKIP ftHYB256_H (no checkpoint in '${RUN}')"; exit 1; fi
say "START ftHYB256_H (init $CK)"
"$PY" -B ft_valid_hybrid.py --init "$CK" --fold H --lr 1e-4 --name ftHYB256_H > runs/phaseC_ftHYB256_H.log 2>&1
rc=$?
say "END ftHYB256_H exit=$rc"
exit $rc

