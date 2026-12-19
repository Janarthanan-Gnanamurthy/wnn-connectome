#!/usr/bin/env bash
# STEP 2 on a Lium pod: level head trained with metric-like row weights (plan in the chat of 2026-11-04).
#   arms (same recipe as LVpre: 2x128, seed 42, pretrain 5 ep on train with 0.5 causal + 0.5 LA25 soft labels and the
#   level loss (0.1), then the R fine-tune (6 ep, level loss 1.0), then level posteriors on H):
#     LVy : level-loss rows weighted |y| + 0.1        LVs : sqrt|y| + 0.1 (milder)
#   arms run in parallel: one per GPU, or both on GPU 0 when the pod has one GPU (narrow models, ~2 GB each)
# usage on the pod (from next/):  GPUS="0 1" nohup setsid bash pod_lvy.sh < /dev/null > runs/pod_lvy.out 2>&1 &
# chain log runs/lvy_chain.log (LVY_DONE at the end); step logs runs/lvy_<step>.log; outputs runs/stair_20261104/logp_<arm>_c*.npy
# local rehearsal: SMOKE=1 GPUS=0 bash pod_lvy.sh  (2 train sequences, 2 fine-tune batches, real posteriors; names smoke_*)
set -uo pipefail
cd "${NEXT_DIR:-/root/wnn_connectome_starterpack/next}" || exit 1
PY=${PY:-python3}
GPUS=(${GPUS:-0})
LOG=runs/lvy_chain.log
mkdir -p runs runs/stair_20261104
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${SMOKE:-}" ]; then
  PRE=(--max-train-seqs 2 --epochs 1 --batch 2); FT=(--epochs 1 --max-batches 2); PFX=smoke_; EP_PRE=1; EP_FT=1
else
  PRE=(--epochs 5 --batch 32); FT=(--epochs 6); PFX=; EP_PRE=5; EP_FT=6
fi
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {   # step <gpu> <name> <python args...> ; one retry
  local gpu=$1 name=$2; shift 2
  local rc
  for try in 1 2; do
    say "START $name (gpu $gpu, try $try)"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -B "$@" > "runs/lvy_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
arm() {   # arm <gpu> <name> <weight mode>
  local gpu=$1 name=$2 mode=$3
  local pre="${PFX}D_${name}_s42" ft="${PFX}ft${name}_H"
  step "$gpu" "pre_$name" train_distill.py --name "$pre" --no-include-valid --seed 42 "${PRE[@]}" \
       --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
       --lambda-level 0.1 --level-weight "$mode" --no-export --base-cache none || { say "ARM $name: pretrain FAILED"; return; }
  local ck; ck="$(latest "$pre")/checkpoints/epoch$(printf %03d $EP_PRE).pt"
  step "$gpu" "ft_$name" ft_valid.py --init "$ck" --fold H --lr 1e-4 "${FT[@]}" --lambda-level 1.0 --level-weight "$mode" \
       --name "$ft" --no-export --base-cache none || { say "ARM $name: fine-tune FAILED"; return; }
  step "$gpu" "post_$name" look_lab.py posteriors --run "$ft" --epoch "$EP_FT" --tag "${PFX}${name}" || say "ARM $name: posteriors FAILED"
  [ -d /mnt/connectome ] && { mkdir -p /mnt/connectome/step2; cp runs/stair_20261104/logp_${PFX}${name}_c*.npy /mnt/connectome/step2/ 2>/dev/null; true; }
  say "ARM $name done"
}
say "LVY chain start: GPUS=${GPUS[*]} python=$($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__)')"
[ -n "${SMOKE:-}" ] || until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 30; done
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "LVY_DONE (failed)"; exit 1; }
done
say "inputs ready"
g0=${GPUS[0]}; g1=${GPUS[1]:-${GPUS[0]}}
arm "$g0" LVy absy & p1=$!
sleep 20
arm "$g1" LVs sqrty & p2=$!
wait $p1 $p2
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "LVY_DONE"
