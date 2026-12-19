#!/usr/bin/env bash
# 3x384 highway GRU at the LB-0.66505 recipe ON THE LAPTOP (user go 2026-11-11: "3x384 on laptop").
# Mirrors the W384 lane of pod_regA.sh: 7-epoch distilled pretrain (batch 64) -> ft_valid on R (lr 1e-4, 6-epoch
# schedule, stop after 3; epoch 2 is the pre-registered pick) -> int4 zips exactly like post_regA.sh.
# One GPU job at a time: the chain does not start if the GPU is in use. One automatic --resume if the pretrain dies.
# Log: runs/w384_laptop_20261111/chain.log (GPU_DONE after the fine-tune, CHAIN_DONE at the very end).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/w384_laptop_20261111
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$1"/checkpoints/epoch0*.pt 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none --layers 3
        --hidden 384 --dropout 0.10 --batch 64 --epochs 7)
PRE=DRA_W384_s42; FT=ftDRA_W384_H

say "chain start (pid $$)"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' \r')
if [ "${used:-9999}" -gt 1500 ]; then say "GPU busy (${used} MiB used) - not starting"; say "CHAIN_DONE (failed)"; exit 1; fi

# ---- 1. pretrain (GPU)
say "START pre"
CUDA_VISIBLE_DEVICES=0 "$PY" -B train_distill.py --name "$PRE" "${COMMON[@]}" > "$D/pre_try1.log" 2>&1
rc=$?; say "END pre exit=$rc"
if [ $rc -ne 0 ]; then
  ck=$(lastck "$(latest "$PRE")")
  if [ -n "$ck" ]; then
    sleep 120
    say "START pre resume from $ck"
    CUDA_VISIBLE_DEVICES=0 "$PY" -B train_distill.py --name "$PRE" "${COMMON[@]}" --resume "$ck" > "$D/pre_try2.log" 2>&1
    rc=$?; say "END pre resume exit=$rc"
  fi
fi
[ $rc -ne 0 ] && { say "pretrain FAILED"; say "CHAIN_DONE (failed)"; exit 1; }
last=$(lastck "$(latest "$PRE")")
case "$last" in
  *epoch007.pt) ;;
  *) say "pretrain did not reach epoch 7 (last: $last)"; say "CHAIN_DONE (failed)"; exit 1 ;;
esac
say "pre H: $(grep -h -E 'epoch [0-9]+ eval' "$D"/pre_try*.log | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"

# ---- 2. fine-tune on R (GPU)
say "START ft from $last"
CUDA_VISIBLE_DEVICES=0 "$PY" -B ft_valid.py --init "$last" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "$FT" \
  --no-export --base-cache none > "$D/ft.log" 2>&1
rc=$?; say "END ft exit=$rc"
[ $rc -ne 0 ] && { say "fine-tune FAILED"; say "CHAIN_DONE (failed)"; exit 1; }
say "ft H: $(grep -E 'epoch [0-9]+ eval' "$D/ft.log" | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
say "GPU_DONE"

# ---- 3. package fine-tune epoch 2 (CPU only; same steps as post_regA.sh)
export CUDA_VISIBLE_DEVICES=-1
ft=$(latest "$FT"); name=solc_RA_W384_ft2
if bash package_engine2.sh "$ft" 2 "${name}_fp16" >> "$D/post.log" 2>&1; then say "fp16 packaged"
else say "fp16 package FAILED (see $D/post.log)"; say "CHAIN_DONE (packaging failed)"; exit 1; fi
zips=()
for v in "e3q4wr:--q4=WX,RH" "e3q4wrg:--q4=WX,RH,GATE"; do
  suf=${v%%:*}; flag=${v#*:}
  if ! "$PY" -B engine3/make_e3_zip.py "ready_zips/${name}_fp16.zip" "ready_zips/${name}_${suf}.zip" $flag >> "$D/post.log" 2>&1; then
    say "conversion FAILED $suf"; continue
  fi
  echo "== $suf valzip (16 H seqs, DataPoint path)" >> "$D/post.log"
  SOLUTION_VERBOSE=1 "$PY" -B valzip.py "ready_zips/${name}_${suf}.zip" "$ft" 2 --n 16 2>&1 | grep -v "seq .*done" >> "$D/post.log"
  d=$(mktemp -d)
  (cd "$d" && unzip -q "/d/wnn_connectome_starterpack/next/ready_zips/${name}_${suf}.zip")
  echo "== $suf engine on all 256 H seqs" >> "$D/post.log"
  "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" 2 2>&1 | grep -E "^i8:|^engine" >> "$D/post.log"
  zips+=("ready_zips/${name}_${suf}.zip")
  say "$suf validated: $(grep -E '^i8:' "$D/post.log" | tail -1 | cut -c1-100)"
done
mv "ready_zips/${name}_fp16.zip" ready_zips/fp16_not_for_upload/ 2>/dev/null
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.5 ready_zips/solc_BT_L3H320_ft2_e3q4wr.zip "${zips[@]}" >> "$D/post_timing.log" 2>&1
say "timing: $(grep -c 'us/row' "$D/post_timing.log") zips timed (see post_timing.log)"
md5sum "${zips[@]}" >> "$LOG" 2>&1
say "CHAIN_DONE"
