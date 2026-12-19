#!/usr/bin/env bash
# After the detached latch pretrain (latch_detach_chain.sh -> DET_DONE in runs/latch_local_chain2.log), on the laptop,
# one GPU job at a time (user OK 2026-11-06 "do all of them"):
#   1 fine-tune on R (ft_valid, LB recipe lr 1e-4, 6 ep; epoch 3 = the LB-proven pick), latch detached, level CE 1.0
#   2 gamma 1/2/3 re-scoring of the staircase (latch_gamma.py): pretrain e7, fine-tune e3 and e6
#   3 report (latch_report.py -> runs/latch_local_20261106/RESULTS.md) and plots (plot_top3 --set latch / latchg)
# Log runs/latch_local_chain3.log (POST_DONE at the end). Detached from PowerShell:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList '-c "bash /d/wnn_connectome_starterpack/next/latch_post.sh"'
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
LOG=runs/latch_local_chain3.log
OUT=runs/latch_local_20261106
export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc=1
  for try in 1 2; do
    say "START $name (try $try)"
    CUDA_VISIBLE_DEVICES=0 "$PY" -B "$@" > "runs/lvy_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 60
  done
  return $rc
}
say "waiting for the detached pretrain (DET_DONE in runs/latch_local_chain2.log)"
until grep -q DET_DONE runs/latch_local_chain2.log 2>/dev/null; do sleep 60; done
sleep 30
pre=$(latest D_LATCHdet_s42)
ck="$pre/checkpoints/epoch007.pt"
[ -f "$ck" ] || { say "MISSING $ck"; say "POST_DONE (failed)"; exit 1; }
if step ft_LATCHdet ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch --latch-detach \
     --name ftLATCHdet_H --no-export --base-cache none; then
  ft=$(latest ftLATCHdet_H)
  grep -h -E "STAIRCASE eval|epoch [0-9] eval \(256" "$ft/log.txt" | cut -c1-230 | sed 's/^/  [ft] /' >> "$LOG"
else
  say "fine-tune FAILED"; ft=""
fi
for c in "$ck" ${ft:+"$ft/checkpoints/epoch003.pt" "$ft/checkpoints/epoch006.pt"}; do
  [ -f "$c" ] || continue
  tag=$(basename "$(dirname "$(dirname "$c")")")_$(basename "$c" .pt)
  if step "gamma_$tag" latch_gamma.py --ckpt "$c" --gammas 1 2 3; then
    grep -h "gamma" "runs/lvy_gamma_${tag}_try1.log" "runs/lvy_gamma_${tag}_try2.log" 2>/dev/null | grep staircase | sed 's/^/  /' >> "$LOG"
  fi
done
OMP_NUM_THREADS=4 "$PY" -B latch_report.py --out "$OUT" > "$OUT/report.log" 2>&1 && say "report: $OUT/RESULTS.md" || say "report FAILED ($OUT/report.log)"
for s in latch latchg; do
  OMP_NUM_THREADS=4 "$PY" -B plot_top3.py --set $s > "$OUT/plot_$s.log" 2>&1 && say "plots: prediction_plots/$s/" || say "plot set $s FAILED ($OUT/plot_$s.log)"
done
say "POST_DONE"
