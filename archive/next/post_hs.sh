#!/usr/bin/env bash
# After finish_hs.sh (FINISH_DONE): package each Hold & Strike lane's fine-tune epoch 2 (pre-registered, like every round):
# export_twospeed.py (verified extraction, engine2 fp16 parity vs torch on 2 full H seqs, engine3 --q8 zip <= 20 MB)
# -> valzip (16 H seqs, DataPoint path; WP tolerance fp16-tuned) -> engine_eval i8 on all 256 H seqs (authoritative)
# -> timing vs the LB-best 3x320 int8 zip on valid group 209 (16.7% marker rows ~ the 16.8% dataset rate).
# Laptop CPU only, nothing uploaded. log runs/pod_hs_20261109/post.log (POST_DONE at the end), post_<tag>.log, post_timing.log
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/pod_hs_20261109
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
say() { echo "[$(date +%F' '%T)] $*" >> "$L/post.log"; }
say "post start; waiting for FINISH_DONE"
until grep -q FINISH_DONE "$L/finish.log" 2>/dev/null; do sleep 60; done
say "finisher done: $(grep -E 'POD_REMOVED|POD_KEPT|REPORT_' "$L/finish.log" | tail -2 | tr '\n' ' ')"
zips=()
for tag in HS1 HS2; do
  ft=$(ls -d runs/ftDHS_${tag}_H_2* 2>/dev/null | sort | tail -1)
  if [ -z "$ft" ] || [ ! -f "$ft/checkpoints/epoch002.pt" ]; then say "no fine-tune epoch 2 for $tag"; continue; fi
  name=solc_HS_${tag}_ft2_e3q8
  if "$PY" -B export_twospeed.py "$ft" 2 "$name" >> "$L/post_${tag}.log" 2>&1; then
    say "exported $tag: $(grep -E 'parity group|WP on parity|EXPORT_OK' "$L/post_${tag}.log" | tail -1 | cut -c1-150)"
  else
    say "export FAILED $tag (see $L/post_${tag}.log)"; continue
  fi
  echo "== int8 valzip (16 H seqs, DataPoint path)" >> "$L/post_${tag}.log"
  SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${name}.zip" "$ft" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$L/post_${tag}.log"
  d=$(mktemp -d)
  (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${name}.zip")
  echo "== int8 engine on all 256 H seqs" >> "$L/post_${tag}.log"
  "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" 2 2>&1 | grep -E "^i8:|^engine" >> "$L/post_${tag}.log"
  zips+=("ready_zips/${name}.zip")
  say "int8 checked $tag: $(grep -E '^i8:' "$L/post_${tag}.log" | tail -1 | cut -c1-90) | valzip $(grep -E '^VALZIP' "$L/post_${tag}.log" | tail -1)"
done
if [ ${#zips[@]} -gt 0 ]; then
  TIME_GROUP=209 "$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.52 "${zips[@]}" >> "$L/post_timing.log" 2>&1
  say "timing: $(grep -E 'us/row' "$L/post_timing.log" | sed 's/ (reps[^)]*)//' | cut -c1-140 | tr '\n' ';')"
  md5sum "${zips[@]}" >> "$L/post.log" 2>&1
  ls -la "${zips[@]}" >> "$L/post.log" 2>&1
fi
say "POST_DONE"
