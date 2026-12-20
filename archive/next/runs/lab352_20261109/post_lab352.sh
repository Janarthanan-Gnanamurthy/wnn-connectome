#!/usr/bin/env bash
# Package the lab 3x352 (batch-128 pretrain) fine-tune epoch 2 exactly like the 0.66505 zip: engine2 fp16 export with
# full-sequence parity -> engine3 int8 zip -> valzip 16 H seqs -> int8 engine on all 256 H -> timing vs the 0.66505 zip.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
L=runs/lab352_20261109; FT=$L/runs/ftDBT_L3H352_H_20261109_130105; NAME=solc_LAB_L3H352b128_ft2
say() { echo "[$(date +%F' '%T)] $*" >> "$L/post.log"; }
say "post start"
if bash package_engine2.sh "$FT" 2 "${NAME}_fp16" >> "$L/post_pkg.log" 2>&1; then say "fp16 packaged"; else say "fp16 package FAILED"; say POST_DONE; exit 1; fi
"$PY" -B engine3/make_e3_zip.py "ready_zips/${NAME}_fp16.zip" "ready_zips/${NAME}_e3i8.zip" >> "$L/post_pkg.log" 2>&1 || { say "e3 FAILED"; say POST_DONE; exit 1; }
mkdir -p ready_zips/fp16_not_for_upload && mv "ready_zips/${NAME}_fp16.zip" ready_zips/fp16_not_for_upload/
say "int8 zip: $(ls -la ready_zips/${NAME}_e3i8.zip | awk '{print $5}') bytes"
echo "== int8 valzip (16 H seqs, DataPoint path)" >> "$L/post_pkg.log"
SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${NAME}_e3i8.zip" "$FT" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$L/post_pkg.log"
d=$(mktemp -d); (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${NAME}_e3i8.zip")
echo "== int8 engine on all 256 H seqs" >> "$L/post_pkg.log"
"$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$FT" 2 2>&1 | grep -E "^i8:|^engine" >> "$L/post_pkg.log"
say "int8 full H: $(grep -E '^i8:' "$L/post_pkg.log" | tail -1 | cut -c1-120)"
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.52 "ready_zips/${NAME}_e3i8.zip" >> "$L/post_timing.log" 2>&1
say "timing: $(grep -E 'us/row' "$L/post_timing.log" | sed 's/ (reps[^)]*)//' | cut -c1-150 | tr '\n' ';')"
md5sum "ready_zips/${NAME}_e3i8.zip" >> "$L/post.log"
say "POST_DONE"
