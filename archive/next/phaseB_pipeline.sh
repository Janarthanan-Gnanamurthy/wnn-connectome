#!/usr/bin/env bash
# Phase B of the label pipeline (detached; one long process). Writes only next/labels/*, new runs/ dirs and runs/phaseB_*.log.
#  B1 (after PHASE_A_DONE, overlaps the LAe2e job): causal-teacher labels for train + valid (T0 s42, T0 s43, Tms, Traw).
#  B2 (after PHASE_A2_DONE + B1): pick the look-ahead teacher with the higher H teacher WP (A1 vs LAe2e), write its labels,
#      cross-fit it on R (5 chain folds, H never trained on), assemble, pretrain the distilled student D1 on train
#      (label = 0.5 causal mean + 0.5 look-ahead, alpha 0), then scored-row fine-tunes on R scored on H:
#      D1 with 0.2*y + 0.8*xfit label, and the attribution run from T0 with the same labels.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseB_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
step() {   # step <name> <python args...>   (stops the pipeline on failure)
  local name=$1; shift
  say "START $name"
  "$PY" -B "$@" > "runs/phaseB_$name.log" 2>&1
  local rc=$?
  say "END $name exit=$rc"
  if [ $rc -ne 0 ]; then say "PHASE_B_FAILED at $name"; exit $rc; fi
}
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
last_teacher_wp() { grep -o "teacher WP [0-9.]*" "$1" 2>/dev/null | tail -1 | awk '{print $3}'; }

until grep -q PHASE_A_DONE runs/phaseA_chain.log 2>/dev/null; do sleep 30; done
T0=runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt
T0B=$(latest T0_trainonly_s43)/checkpoints/epoch005.pt
TMS=$(latest Tms_trainonly_s11)/checkpoints/epoch005.pt
TRAW=$(latest Traw_trainonly_s12)/checkpoints/epoch005.pt
for f in "$T0" "$T0B" "$TMS" "$TRAW"; do test -f "$f" || { say "MISSING $f"; say "PHASE_B_FAILED"; exit 1; }; done
say "causal teachers: $T0 $T0B $TMS $TRAW"

# ---- B1: causal labels
step labels_trainC write_labels.py --kind train --groups all --out-dir labels --tag trainC --batch 32 --causal "$T0" "$T0B" "$TMS" "$TRAW"
step labels_validC write_labels.py --kind valid --groups all --out-dir labels --tag validC --batch 32 --causal "$T0" "$T0B" "$TMS" "$TRAW"
say "PHASE_B1_DONE"

# ---- B2: look-ahead teacher choice
until grep -q PHASE_A2_DONE runs/phaseA_chain.log 2>/dev/null; do sleep 30; done
A1=$(latest A1_s42)/checkpoints/epoch005.pt
LA=$A1; LANAME=A1
WP_A1=$(last_teacher_wp runs/phaseA_A1_s42.log)
WP_E2E=""
if grep -q "END LAe2e_s44 exit=0" runs/phaseA_chain.log; then
  E2E=$(latest LAe2e_s44)/checkpoints/epoch005.pt
  WP_E2E=$(last_teacher_wp runs/phaseA_LAe2e_s44.log)
  if [ -f "$E2E" ] && [ -n "$WP_E2E" ] && awk -v a="$WP_E2E" -v b="$WP_A1" 'BEGIN{exit !(a>b)}'; then LA=$E2E; LANAME=LAe2e; fi
fi
say "look-ahead teacher: $LANAME ($LA) | H teacher WP A1=$WP_A1 LAe2e=${WP_E2E:-n/a}"
test -f "$LA" || { say "MISSING $LA"; say "PHASE_B_FAILED"; exit 1; }

step labels_trainLA write_labels.py --kind train --groups all --out-dir labels --tag trainLA_$LANAME --batch 32 --la "$LA"
step labels_validLA write_labels.py --kind valid --groups all --out-dir labels --tag validLA_$LANAME --batch 32 --la "$LA"

XF=labels/xfit_$LANAME
for i in 0 1 2 3 4; do
  step ftcola_f$i ft_cola.py --init "$LA" --fold $i --fold-file folds/folds_K5_chain2026.json --labels-dir "$XF" \
       --lr 2e-4 --epochs 6 --batch 32 --u 0.1 --name ftcola_${LANAME}_f$i
done
step ftcola_assemble ft_cola.py --assemble --labels-dir "$XF" --fold-file folds/folds_K5_chain2026.json

step D1_s42 train_distill.py --name D1_s42_$LANAME --no-include-valid --batch 32 --seed 42 --epochs 5 --fp16-pkg \
     --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_${LANAME}_la.npy --w-la 0.5 --alpha 0.0
D1=$(latest D1_s42_$LANAME)/checkpoints/epoch005.pt
test -f "$D1" || { say "MISSING $D1"; say "PHASE_B_FAILED"; exit 1; }

step ftD1_H ft_distill.py --init "$D1" --fold H --labels "$XF/valid_la_xfit.npy" --alpha 0.2 --lr 1e-4 \
     --name ftD1_H_xfit_${LANAME} --fp16-pkg
step ftT0_H_xfit ft_distill.py --init "$T0" --fold H --labels "$XF/valid_la_xfit.npy" --alpha 0.2 --lr 1e-4 \
     --name ftT0_H_xfit_${LANAME} --fp16-pkg
say "PHASE_B_DONE"
