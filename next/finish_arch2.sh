#!/usr/bin/env bash
# ROUND 4 finisher (local, detached): watcher until ARCH2_DONE + complete pull, then remove the pod (user's standing
# instruction: stop the pod once everything is done). Incomplete pull -> pod KEPT, reason logged.
# usage: finish_arch2.sh <port> <host> <known_hosts> <local_dir> <pod name> [LANES]
PORT=$1; HOST=$2; KH=$3; D=$4; POD=$5; LANES=${6:-"tfm tfmev tfmevsp"}
LIUM="/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
mkdir -p "$D"
LOG=$D/finish.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
say "finisher start (pod $POD, port $PORT, lanes $LANES)"
PRES=""; for l in $LANES; do case $l in ctrl) PRES="$PRES CTRL2_D256";; tfm) PRES="$PRES TFM2";; tfmev) PRES="$PRES TFM2EV";; tfmevsp) PRES="$PRES TFM2EVSP";; esac; done
PRES_GLOB=$(for p in $PRES; do printf '%s_2* ' "$p"; done)
PAT="$PRES_GLOB ft*_H_2*" PRES="$PRES_GLOB" DONE=${DONE_MARK:-ARCH2_DONE} CHAIN=arch2_chain.log \
  bash /d/wnn_connectome_starterpack/next/pull_arch.sh "$PORT" "$HOST" "$KH" "$D"
say "pull_arch.sh returned (PULL_DONE in pull.log: $(grep -c PULL_DONE "$D/pull.log" 2>/dev/null))"
cd "$D" || exit 1
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
missing=""
for pre in $PRES; do
  d=$(ls -d ${pre}_2* 2>/dev/null | sort | tail -1)
  n=$([ -n "$d" ] && [ -f "$d/metrics.jsonl" ] && wc -l < "$d/metrics.jsonl" || echo 0)
  [ "$n" -ge 6 ] || missing="$missing $pre(metrics:$n)"      # >= 6: a run resumed from epoch 4 has epochs 5-10
  ls "$d"/checkpoints/epoch0*.pt >/dev/null 2>&1 || missing="$missing $pre(ckpt)"
  for lr in 3e-5 5e-5; do
    ft="ft${pre}_lr${lr}_H"
    fd=$(ls -d ${ft}_2* 2>/dev/null | sort | tail -1)
    n=$([ -n "$fd" ] && [ -f "$fd/metrics.jsonl" ] && wc -l < "$fd/metrics.jsonl" || echo 0)
    [ "$n" -ge 4 ] || missing="$missing $ft(metrics:$n)"
    no=$(ls "$fd"/oof/ema_epoch0*_pred.npy 2>/dev/null | wc -l)
    [ "$no" -ge 4 ] || missing="$missing $ft(oof:$no)"
    ls "$fd"/checkpoints/epoch0*.pt >/dev/null 2>&1 || missing="$missing $ft(ckpt)"
  done
done
$PY - "$D" <<'EOF' >> "$LOG" 2>&1
import json, sys, glob, os
D = sys.argv[1]
for d in sorted(glob.glob(os.path.join(D, "ft*_H_2*"))):
    try:
        m = [json.loads(l) for l in open(os.path.join(d, "metrics.jsonl"))]
        print(f"{os.path.basename(d)}: " + " ".join(f"e{r['epoch']} {r['wp']:.5f}" for r in m) + f"  best {max(r['wp'] for r in m):.5f}")
    except Exception as e:
        print(f"{d}: {e}")
EOF
if [ -z "$missing" ]; then
  say "pull complete -> removing pod $POD"
  out=$("$LIUM" rm "$POD" -y 2>&1 | grep -v -i "api key")
  rc=$?
  say "lium rm exit=$rc: $out"
  [ $rc -eq 0 ] && say "POD_REMOVED" || say "POD_RM_FAILED (remove it by hand: lium rm $POD -y)"
else
  say "POD_KEPT: incomplete pull:$missing"
fi
say "FINISH_DONE"
