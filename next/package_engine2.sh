#!/usr/bin/env bash
# Package a fine-tuned checkpoint exactly like the LB-0.66366 3x256 zip: export_ckpt (engine2, fp16 matrices, EMA weights,
# no calibration, full-sequence parity on 2 H groups) -> ready_zips/<name>.zip -> valzip.py on 16 H seqs (official
# DataPoint contract) -> pinned head-to-head timing vs the 3x256 zip (platform 38m47s).
#   bash package_engine2.sh <fine-tune run dir> <epoch> <zip name without .zip>
set -euo pipefail
cd /d/wnn_connectome_starterpack/next
RUN=$1; EP=$2; NAME=$3
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
OUT=ready_zips/$NAME.zip
test ! -e "$OUT" || { echo "exists: $OUT"; exit 1; }
CK=$RUN/checkpoints/epoch$(printf %03d "$EP").pt
"$PY" -B export_ckpt.py --ckpt "$CK" --weights ema --calib none --engine engine2 --fp16-pkg --name "exp_$NAME" 2>&1 \
  | grep -iE "ckpt|engine2 package|parity|WP on parity|Traceback|Error" | cut -c1-220
E=$(ls -d runs/exp_${NAME}_2* | sort | tail -1)
grep -q "parity pass (<=1e-5): True" "$E/log.txt" || { echo "PARITY FAILED ($E/log.txt)"; exit 1; }
cp "$E/candidate_c2.zip" "$OUT"
md5sum "$OUT"; ls -la "$OUT"
unzip -p "$OUT" BUILD_INFO.txt | head -5
"$PY" -B valzip.py "$OUT" "$RUN" "$EP" --n 16 2>&1 | grep -v "seq .*done"
"$PY" -B time_zips.py ready_zips/solc_W256L3_ft2_fp16.zip 38.78 "$OUT" 2>&1 | tail -3
echo "PACKAGE_DONE $OUT"
