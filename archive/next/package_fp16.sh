#!/usr/bin/env bash
# Package a fine-tuned 2x256 checkpoint exactly like the LB-0.66235 zip: export_ckpt (legacy C engine, EMA weights,
# no calibration, full-sequence parity on 2 H groups), then flip FP16_WEIGHTS=True, zip, and validate the zip with the
# official ScorerStepByStep (scratchpad validate_zip.py) incl. timing. Writes runs/<export>/ and ready_zips/<name>.zip.
#   bash package_fp16.sh <checkpoint.pt> <zip name without .zip> <fine-tune run dir for the torch reference> <epoch>
set -euo pipefail
cd /d/wnn_connectome_starterpack/next
CK=$1; NAME=$2; REFRUN=$3; EP=$4
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
SP="C:/Users/janag/AppData/Local/Temp/claude/D--wnn-connectome-starterpack/abbd8ddf-1f65-4586-8cb7-d3f67a784e02/scratchpad"
OUT="D:/wnn_connectome_starterpack/next/ready_zips/$NAME.zip"
test ! -e "$OUT" || { echo "exists: $OUT"; exit 1; }
"$PY" -B export_ckpt.py --ckpt "$CK" --weights ema --calib none --name "exp_$NAME" --engine legacy 2>&1 \
  | grep -iE "parity|C package|WP on parity|Traceback|Error" | cut -c1-220
E=$(ls -d runs/exp_${NAME}_2* | sort | tail -1)
B="$SP/build_$NAME"; rm -rf "$B"; mkdir -p "$B"
unzip -q "$E/candidate_c.zip" -d "$B"
sed -i 's/^FP16_WEIGHTS = False$/FP16_WEIGHTS = True/' "$B/solution.py"
grep -q "^FP16_WEIGHTS = True$" "$B/solution.py"
diff --strip-trailing-cr <(unzip -p ready_zips/solc_W256distill_ft3_fp16.zip gru_engine.c) "$B/gru_engine.c" >/dev/null && echo "engine identical to the LB-0.66235 zip"
diff --strip-trailing-cr <(unzip -p ready_zips/solc_W256distill_ft3_fp16.zip solution.py) "$B/solution.py" >/dev/null && echo "solution.py identical to the LB-0.66235 zip"
(cd "$B" && "$PY" -c "
import zipfile
with zipfile.ZipFile(r'$OUT','w',zipfile.ZIP_DEFLATED) as z:
    for n in ['solution.py','gru_engine.c','weights.npz','model_packed.onnx']: z.write(n, n)
print('wrote', r'$OUT')")
md5sum "$OUT"
(cd "$SP" && "$PY" -B validate_zip.py "$OUT" "/d/wnn_connectome_starterpack/next/$REFRUN" "$EP" 2>&1 \
  | grep -E "engine attrs|us/row|None rows|max \|zip" | sed 's/official scorer on 2 seqs: {.*weighted_pearson.: \([0-9.]*\).*}  (/2-seq WP \1 (/')
