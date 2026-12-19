#!/usr/bin/env bash
# After finish_lat.sh (FINISH_DONE): package each TD lane's fine-tune epoch 2 (pre-registered): engine2 fp16 export
# (package_engine2.sh: export + parity) -> engine3 int8 zip (make_e3_zip.py); the fp16 zip goes to
# ready_zips/fp16_not_for_upload/ (3x320 fp16 would take ~65 min). int8 checks: valzip (16 seqs, DataPoint path; its
# WP tolerance is fp16-tuned) + engine_eval on all 256 H seqs (authoritative), then timing vs the LB-best 3x320 int8 zip.
# log runs/pod_td_20261108/post.log (POST_DONE at the end), post_<tag>.log, post_timing.log.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/pod_td_20261108
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
mkdir -p "$L" ready_zips/fp16_not_for_upload
say() { echo "[$(date +%F' '%T)] $*" >> "$L/post.log"; }
say "post start; waiting for FINISH_DONE"
until grep -q FINISH_DONE "$L/finish.log" 2>/dev/null; do sleep 60; done
say "finisher done: $(grep -E 'POD_REMOVED|POD_KEPT|GATE_FAILED' "$L/finish.log" | tail -2 | tr '\n' ' ')"
if grep -q GATE_FAILED "$L/finish.log"; then say "gate failed: nothing to package"; say "POST_DONE"; exit 0; fi
zips=()
for tag in TD97 TDMIX W384T; do
  ft=$(ls -d runs/ftDTD_${tag}_H_2* 2>/dev/null | sort | tail -1)
  if [ -z "$ft" ] || [ ! -f "$ft/checkpoints/epoch002.pt" ]; then say "no fine-tune epoch 2 for $tag"; continue; fi
  name=solc_TD_${tag}_L3H320_ft2
  if bash package_engine2.sh "$ft" 2 "${name}_fp16" >> "$L/post_${tag}.log" 2>&1; then say "fp16 exported $tag"
  else say "fp16 export FAILED $tag (see $L/post_${tag}.log)"; continue; fi
  if ! "$PY" -B engine3/make_e3_zip.py "ready_zips/${name}_fp16.zip" "ready_zips/${name}_e3i8.zip" >> "$L/post_${tag}.log" 2>&1; then
    say "int8 conversion FAILED $tag"; continue
  fi
  mv "ready_zips/${name}_fp16.zip" ready_zips/fp16_not_for_upload/
  echo "== int8 valzip (16 H seqs, DataPoint path)" >> "$L/post_${tag}.log"
  SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${name}_e3i8.zip" "$ft" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$L/post_${tag}.log"
  d=$(mktemp -d)
  (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${name}_e3i8.zip")
  echo "== int8 engine on all 256 H seqs" >> "$L/post_${tag}.log"
  "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" 2 2>&1 | grep -E "^i8:|^engine" >> "$L/post_${tag}.log"
  zips+=("ready_zips/${name}_e3i8.zip")
  say "int8 checked $tag: $(grep -E '^i8:' "$L/post_${tag}.log" | tail -1 | cut -c1-80) | valzip $(grep -E '^VALZIP' "$L/post_${tag}.log" | tail -1)"
done
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.52 "${zips[@]}" >> "$L/post_timing.log" 2>&1
say "timing: $(grep -c 'us/row' "$L/post_timing.log") zips timed (see post_timing.log)"
md5sum "${zips[@]}" >> "$L/post.log" 2>&1
say "POST_DONE"
