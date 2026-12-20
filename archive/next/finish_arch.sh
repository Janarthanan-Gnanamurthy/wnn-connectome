#!/usr/bin/env bash
# ROUND 3 finisher (local, detached): run the watcher pull_arch.sh until the pod chain logs ARCH_DONE and everything is
# pulled, verify the pull is complete, then remove the pod (user's instruction 2026-10-28: "stop the pod once
# everything's done, to save cost"). If anything is missing the pod is KEPT and the reason is logged.
# usage: finish_arch.sh <port> <host> <known_hosts> <local_dir> <pod name>
PORT=$1; HOST=$2; KH=$3; D=$4; POD=$5
LIUM="/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe"
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
mkdir -p "$D"
LOG=$D/finish.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
say "finisher start (pod $POD, port $PORT)"
bash /d/wnn_connectome_starterpack/next/pull_arch.sh "$PORT" "$HOST" "$KH" "$D"
say "pull_arch.sh returned (PULL_DONE in pull.log: $(grep -c PULL_DONE "$D/pull.log" 2>/dev/null))"
cd "$D" || exit 1
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
missing=""
for pre in CTRL_D256 TFM256L4 MGU256L4 HYB256; do
  d=$(ls -d ${pre}_2* 2>/dev/null | sort | tail -1)
  n=$([ -n "$d" ] && [ -f "$d/metrics.jsonl" ] && wc -l < "$d/metrics.jsonl" || echo 0)
  [ "$n" -ge 7 ] || missing="$missing $pre(metrics:$n)"
  ls "$d"/checkpoints/epoch0*.pt >/dev/null 2>&1 || missing="$missing $pre(ckpt)"
done
for ft in ftCTRL_H ftTFM256L4_H ftMGU256L4_H ftHYB256_H; do
  d=$(ls -d ${ft}_2* 2>/dev/null | sort | tail -1)
  n=$([ -n "$d" ] && [ -f "$d/metrics.jsonl" ] && wc -l < "$d/metrics.jsonl" || echo 0)
  [ "$n" -ge 6 ] || missing="$missing $ft(metrics:$n)"
  no=$(ls "$d"/oof/ema_epoch0*_pred.npy 2>/dev/null | wc -l)
  [ "$no" -ge 6 ] || missing="$missing $ft(oof:$no)"
  ls "$d"/checkpoints/epoch0*.pt >/dev/null 2>&1 || missing="$missing $ft(ckpt)"
done
# summary table of the fine-tunes (best H per lane) for the user
$PY - "$D" <<'EOF' >> "$LOG" 2>&1
import json, sys, glob, os
D = sys.argv[1]
for ft in ("ftCTRL_H", "ftTFM256L4_H", "ftMGU256L4_H", "ftHYB256_H"):
    ds = sorted(glob.glob(os.path.join(D, ft + "_2*")))
    if not ds:
        print(f"{ft}: no run dir"); continue
    try:
        m = [json.loads(l) for l in open(os.path.join(ds[-1], "metrics.jsonl"))]
        print(f"{ft}: " + " ".join(f"e{r['epoch']} {r['wp']:.5f}" for r in m) + f"  best e{max(m, key=lambda r: r['wp'])['epoch']} {max(r['wp'] for r in m):.5f}")
    except Exception as e:
        print(f"{ft}: {e}")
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
