#!/usr/bin/env bash
# After finish_bigt.sh (FINISH_DONE): package each step-1b lane's fine-tune epoch 2 (pre-registered) as engine2 fp16
# (package_engine2.sh: export + parity + 16-seq valzip) and convert it to engine3 int8 (make_e3_zip.py), validate the int8
# zip (16-seq valzip through the DataPoint path + int8 WP on all 256 H seqs) and time everything against the 4x256 zips.
# log runs/pod_bigt_20261108/post.log (POST_DONE at the end), per-lane post_<tag>.log, post_timing.log.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/pod_bigt_20261108
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
mkdir -p "$L"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/post.log"; }
say "post start; waiting for FINISH_DONE"
until grep -q FINISH_DONE "$L/finish.log" 2>/dev/null; do sleep 60; done
say "finisher done: $(grep -E 'POD_REMOVED|POD_KEPT' "$L/finish.log" | tail -1)"
zips=()
for tag in L4H256 L3H320; do
  ft=$(ls -d runs/ftDBT_${tag}_H_2* 2>/dev/null | sort | tail -1)
  if [ -z "$ft" ] || [ ! -f "$ft/checkpoints/epoch002.pt" ]; then say "no fine-tune epoch 2 for $tag"; continue; fi
  name=solc_BT_${tag}_ft2
  if bash package_engine2.sh "$ft" 2 "${name}_fp16" >> "$L/post_${tag}.log" 2>&1; then say "fp16 packaged $tag"
  else say "fp16 package FAILED $tag (see $L/post_${tag}.log)"; continue; fi
  if ! "$PY" -B engine3/make_e3_zip.py "ready_zips/${name}_fp16.zip" "ready_zips/${name}_e3i8.zip" >> "$L/post_${tag}.log" 2>&1; then
    say "int8 conversion FAILED $tag"; continue
  fi
  echo "== int8 valzip (16 H seqs, DataPoint path)" >> "$L/post_${tag}.log"
  SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${name}_e3i8.zip" "$ft" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$L/post_${tag}.log"
  d=$(mktemp -d)
  (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${name}_e3i8.zip")
  echo "== int8 engine on all 256 H seqs" >> "$L/post_${tag}.log"
  "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" 2 2>&1 | grep -E "^i8:|^engine" >> "$L/post_${tag}.log"
  zips+=("ready_zips/${name}_e3i8.zip")
  say "int8 validated $tag: $(grep -E '^VALZIP' "$L/post_${tag}.log" | tail -1) | $(grep -E '^i8:' "$L/post_${tag}.log" | tail -1 | cut -c1-90)"
done
"$PY" -B time_zips.py ready_zips/solc_W256L4_ft2_fp16.zip 54.18 ready_zips/solc_W256L4_ft2_e3i8.zip "${zips[@]}" >> "$L/post_timing.log" 2>&1
say "timing: $(grep -c 'us/row' "$L/post_timing.log") zips timed (see post_timing.log)"
md5sum "${zips[@]}" >> "$L/post.log" 2>&1
say "POST_DONE"
