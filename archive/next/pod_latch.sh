#!/usr/bin/env bash
# Lattice Latch (latch.py) end to end on one GPU (RTX 5090).
#   0  test_latch.py (unit checks) and a 2-sequence smoke run of both trainers -- the chain stops if either fails
#   A  D_LATCH_s42 -> ftLATCH_H : FROM SCRATCH. D256 recipe (2x256, batch 64, 7 ep, lr 6e-4, 0.5 causal + 0.5 LA25
#      soft labels, train only) + level CE 0.1 + latch losses (staircase 0.5, jump kernel 0.1, revision rate 0.02,
#      ramp over the first ~epoch), then the R fine-tune (lr 1e-4, 6 ep; epoch 3 is the LB-proven pick) with
#      level CE 1.0 + staircase 1.0
#   B  ftLATCHb_H : the same R fine-tune started from the LV256 pretrain (runs/D_LV256_s42_20261104_221148 e7),
#      latch heads fresh -- runs in parallel with A's pretrain (small: ~3 GB, ~1 min/epoch)
# Every epoch logs the mean head's WP AND the staircase's ("STAIRCASE eval": WP, flat, jumps, off-marker jumps,
# exact peaks); OOF staircases land in <run>/oof/stair_epochXX_pred.npy.
# usage on the pod (from next/): GPUS=0 nohup setsid bash pod_latch.sh < /dev/null > runs/pod_lvy.out 2>&1 &
#        SMOKE=1 ... runs only steps 0 (no real training)
# laptop (Git bash; one GPU job at a time -> lane B runs BEFORE lane A, not in parallel; log runs/latch_local_chain.log):
#   LOCAL=1 NEXT_DIR=/d/wnn_connectome_starterpack/next PY=../venv/Scripts/python.exe bash pod_latch.sh
#   detached from PowerShell: Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList
#     "-c","cd /d/wnn_connectome_starterpack/next && LOCAL=1 NEXT_DIR=`$PWD PY=../venv/Scripts/python.exe bash pod_latch.sh > runs/latch_local.out 2>&1"
# chain log runs/lvy_chain.log (LVY_DONE at the end; same conventions as pod_lv256.sh, so pull_lvy.sh collects it)
set -uo pipefail
cd "${NEXT_DIR:-/root/wnn_connectome_starterpack/next}" || exit 1
PY=${PY:-python3}
GPUS=(${GPUS:-0})
LOG=runs/lvy_chain.log
[ -n "${LOCAL:-}" ] && LOG=runs/latch_local_chain.log
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LV256=runs/D_LV256_s42_20261104_221148/checkpoints/epoch007.pt
LABELS=(--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0)
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local gpu=$1 name=$2; shift 2
  local rc
  for try in 1 2; do
    say "START $name (gpu $gpu, try $try)"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -B "$@" > "runs/lvy_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    case "$name" in test*|smoke*) return $rc ;; esac      # deterministic failures: no retry
    sleep 30
  done
  return $rc
}
stair_lines() { grep -h "STAIRCASE eval" "$1"/log.txt 2>/dev/null | sed "s/^/  [$2] /" >> "$LOG"; }
say "LATCH chain start: GPUS=${GPUS[*]} python=$($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__)')"
[ -n "${SMOKE:-}" ] || [ -n "${LOCAL:-}" ] || until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 30; done
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "LVY_DONE (failed)"; exit 1; }
done
say "inputs ready"
g=${GPUS[0]}

# ---- 0: unit checks + smoke runs (2 sequences / 2 batches, real data, real code paths)
if ! step "$g" test_latch test_latch.py; then say "unit checks FAILED -> stop"; say "LVY_DONE (failed)"; exit 1; fi
if ! step "$g" smoke_pre train_distill.py --name smoke_D_LATCH --no-include-valid --seed 42 --hidden 256 \
     --max-train-seqs 2 --epochs 1 --batch 2 "${LABELS[@]}" --lambda-level 0.1 --latch --latch-ramp 5 \
     --no-export --base-cache none; then say "smoke pretrain FAILED -> stop"; say "LVY_DONE (failed)"; exit 1; fi
sck="$(latest smoke_D_LATCH)/checkpoints/epoch001.pt"
if ! step "$g" smoke_ft ft_valid.py --init "$sck" --fold H --lr 1e-4 --epochs 1 --max-batches 2 --lambda-level 1.0 \
     --latch --name smoke_ftLATCH_H --no-export --base-cache none; then say "smoke fine-tune FAILED -> stop"; say "LVY_DONE (failed)"; exit 1; fi
grep -h -E "\[latch\]|STAIRCASE|s/batch" "$(latest smoke_D_LATCH)/log.txt" "$(latest smoke_ftLATCH_H)/log.txt" 2>/dev/null | tail -6 | sed 's/^/  [smoke] /' >> "$LOG"
if [ -n "${SMOKE:-}" ]; then say "SMOKE only: done"; say "LVY_DONE"; exit 0; fi

# ---- B (background): R fine-tune from the LV256 pretrain
laneB() {
  if [ ! -f "$LV256" ]; then say "lane B skipped: $LV256 missing (boot_latch.sh uploads it)"; return 0; fi
  if step "$g" ft_LATCHb ft_valid.py --init "$LV256" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch \
       --name ftLATCHb_H --no-export --base-cache none; then stair_lines "$(latest ftLATCHb_H)" B
  else say "lane B fine-tune FAILED"; fi
}
pidB=""
if [ "${LANE_B:-1}" = "0" ]; then say "lane B skipped (LANE_B=0)"
elif [ -n "${LOCAL:-}" ]; then laneB
else laneB & pidB=$!; fi

# ---- A: from scratch, then the R fine-tune
pre=D_LATCH_s42
if [ "${LANE_A:-1}" = "0" ]; then say "lane A skipped (LANE_A=0)"
elif step "$g" pre_LATCH train_distill.py --name "$pre" --no-include-valid --seed 42 --hidden 256 --epochs 7 --batch 64 \
     --lr 6e-4 "${LABELS[@]}" --lambda-level 0.1 --latch --no-export --base-cache none; then
  stair_lines "$(latest $pre)" A-pre
  ck="$(latest $pre)/checkpoints/epoch007.pt"
  if [ "${A_FT:-1}" = "0" ]; then say "lane A fine-tune skipped (A_FT=0); init for it: $ck"
  elif step "$g" ft_LATCH ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --lambda-level 1.0 --latch \
       --name ftLATCH_H --no-export --base-cache none; then stair_lines "$(latest ftLATCH_H)" A
  else say "lane A fine-tune FAILED"; fi
else say "lane A pretrain FAILED"; fi
[ -n "$pidB" ] && wait $pidB
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "LVY_DONE"
