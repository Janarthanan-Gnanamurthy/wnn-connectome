#!/usr/bin/env bash
# 2026-11-15 last-day AWD round: pull one fine-tune run from pod gentle-hawk-18, score it on H by class, and (with a zip
# name) package ft epoch E as engine3 int4 (WX,RH,GATE) + the vpemu engine (the platform-proven format of S416 / W384).
#   bash post_lane.sh pull  <run prefix, e.g. ftDAWD_A320_H>            -> pulls logs + oof preds + ckpts e1-e3, scores H
#   bash post_lane.sh pack  <run prefix> <epoch> <zip stem>             -> ready_zips/<stem>_e3q4wrg_vpemu.zip + checks
set -uo pipefail
MODE=$1; PREFIX=$2
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_r3_41900
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p 41900 root@cryptodata.go.ro"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
cd "$N" || exit 1
if [ "$MODE" = pull ]; then
  R=$($SSH "cd $P; ls -d runs/${PREFIX}_2* | sort | tail -1") || { echo "PULL_FAILED: ssh"; exit 1; }
  [ -n "$R" ] || { echo "PULL_FAILED: no run $PREFIX on the pod"; exit 1; }
  $SSH "cd $P; tar cf - \$(ls $R/*.json $R/*.jsonl $R/log.txt $R/oof/* $R/checkpoints/epoch00[123].pt 2>/dev/null)" | tar xf - -C "$N" \
    || { echo "PULL_FAILED: tar"; exit 1; }
  for f in "$R"/oof/ema_epoch0?_pred.npy "$R"/checkpoints/epoch00?.pt; do
    lm=$(md5sum "$f" | cut -c1-32); pm=$($SSH "md5sum $P/$f" | cut -c1-32)
    [ "$lm" = "$pm" ] || { echo "PULL_FAILED: md5 $f"; exit 1; }
  done
  echo "PULLED $R ($(du -sh "$R" | cut -f1))"
  grep -E "epoch [0-9]+ eval" "$R/log.txt" | cut -c1-120
  "$PY" -B score_h_classes.py "$R"/oof/ema_epoch0?_pred.npy
  exit 0
fi
EP=$3; NAME=$4
ft=$(ls -d runs/${PREFIX}_2* 2>/dev/null | sort | tail -1)
[ -n "$ft" ] && [ -f "$ft/checkpoints/epoch00$EP.pt" ] || { echo "PACK_FAILED: no local ckpt for $PREFIX e$EP"; exit 1; }
OUT=ready_zips/${NAME}_e3q4wrg_vpemu.zip
bash package_engine2.sh "$ft" "$EP" "${NAME}_fp16" 2>&1 | grep -v "seq .*done" | tail -25
[ -f "ready_zips/${NAME}_fp16.zip" ] || { echo "PACK_FAILED: fp16 export"; exit 1; }
"$PY" -B engine3/make_e3_zip.py "ready_zips/${NAME}_fp16.zip" "ready_zips/${NAME}_e3q4wrg.zip" --q4=WX,RH,GATE 2>&1 | tail -3 || { echo "PACK_FAILED: e3"; exit 1; }
"$PY" -B engine3/swap_engine.py "ready_zips/${NAME}_e3q4wrg.zip" engine3/gru_engine_vpemu.c "$OUT" || { echo "PACK_FAILED: swap"; exit 1; }
rm -f "ready_zips/${NAME}_e3q4wrg.zip"; mv "ready_zips/${NAME}_fp16.zip" ready_zips/fp16_not_for_upload/
echo "== valzip (16 H seqs, DataPoint path)"
SOLUTION_VERBOSE=1 "$PY" -B valzip.py "$OUT" "$ft" "$EP" --n 16 2>&1 | grep -v "seq .*done" | tail -12
d=$(mktemp -d); (cd "$d" && unzip -q "$N/$OUT")
echo "== engine on all 256 H seqs"
"$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$ft" "$EP" 2>&1 | grep -E "^i8:|^engine|WP" | tail -6
echo "== timing vs LB-best int8 (42.5 min) and W384 (34.8 min)"
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.5 ready_zips/solc_RA_W384_ft2_e3q4wrg_vpemu.zip "$OUT" 2>&1 | tail -6
md5sum "$OUT"; ls -la "$OUT"
echo "PACK_DONE $OUT"
