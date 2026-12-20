#!/usr/bin/env bash
# After finish_regA.sh (FINISH_DONE): package each lane's fine-tune epoch 2 (pre-registered) as engine2 fp16
# (package_engine2.sh: export + parity + 16-seq valzip), convert to engine3 with the GRU Wx/Rh at int4 (--q4=WX,RH; the
# int4 path costs -0.0004 non-fine H on the 3x320 and runs ~x0.58 of the old int8), and for 320-wide lanes also the
# plain int8 (u8x) zip; validate (16-seq valzip + full-H int8 WP vs torch) and time everything vs the LB-best zip.
# usage: bash post_regA.sh "<tag:hidden ...>"   e.g. "W384:384 W352:352"
# log runs/pod_regA_<date>/post.log (POST_DONE), per-lane post_<tag>.log, post_timing.log.
# Upload pick: e3q4wrg. Platform minutes, 2026-11-10 timing (runs/timing448_20261110): extra compute transfers at
# ~0.8-1.0 of the local cost (3x256 -> 4x256), byte savings at ~0.3 -> 3x384 wrg ~47-50 min, 3x416 / 3x448 do not fit.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
SPECS=${1:-"W384:384 W352:352"}
L=$(ls -d runs/pod_regA_2* 2>/dev/null | sort | tail -1); L=${L:-runs/pod_regA_$(date +%Y%m%d)}
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
mkdir -p "$L"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/post.log"; }
say "post start; waiting for FINISH_DONE in $L/finish.log"
until grep -q FINISH_DONE "$L/finish.log" 2>/dev/null; do sleep 60; done
zips=()
for spec in $SPECS; do
  tag=${spec%%:*}; hidden=${spec#*:}
  ft=$(ls -d runs/ftDRA_${tag}_H_2* 2>/dev/null | sort | tail -1)
  if [ -z "$ft" ] || [ ! -f "$ft/checkpoints/epoch002.pt" ]; then say "no fine-tune epoch 2 for $tag"; continue; fi
  name=solc_RA_${tag}_ft2
  if bash package_engine2.sh "$ft" 2 "${name}_fp16" >> "$L/post_${tag}.log" 2>&1; then say "fp16 packaged $tag"
  else say "fp16 package FAILED $tag (see $L/post_${tag}.log)"; continue; fi
  variants=("e3q4wr:--q4=WX,RH" "e3q4wrg:--q4=WX,RH,GATE")      # gate int4 costs nothing extra (03:40 check)
  [ "$hidden" -le 320 ] && variants+=("e3i8:")
  for v in "${variants[@]}"; do
    suf=${v%%:*}; flag=${v#*:}
    if ! "$PY" -B engine3/make_e3_zip.py "ready_zips/${name}_fp16.zip" "ready_zips/${name}_${suf}.zip" $flag >> "$L/post_${tag}.log" 2>&1; then
      say "conversion FAILED $tag $suf"; continue
    fi
    echo "== $suf valzip (16 H seqs, DataPoint path)" >> "$L/post_${tag}.log"
    SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${name}_${suf}.zip" "$ft" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$L/post_${tag}.log"
    d=$(mktemp -d)
    (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${name}_${suf}.zip")
    echo "== $suf engine on all 256 H seqs" >> "$L/post_${tag}.log"
    "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" 2 2>&1 | grep -E "^i8:|^engine" >> "$L/post_${tag}.log"
    zips+=("ready_zips/${name}_${suf}.zip")
    say "$suf validated $tag: $(grep -E '^i8:' "$L/post_${tag}.log" | tail -1 | cut -c1-100)"
  done
  mv "ready_zips/${name}_fp16.zip" ready_zips/fp16_not_for_upload/ 2>/dev/null
done
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.5 ready_zips/solc_BT_L3H320_ft2_e3q4wr.zip "${zips[@]}" >> "$L/post_timing.log" 2>&1
say "timing: $(grep -c 'us/row' "$L/post_timing.log") zips timed (see post_timing.log)"
md5sum "${zips[@]}" >> "$L/post.log" 2>&1
say "POST_DONE"
