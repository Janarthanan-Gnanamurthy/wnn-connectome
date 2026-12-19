#!/usr/bin/env bash
# CHECK: can a model that sees the future land the levels the students miss? Look-ahead teachers (round-5 recipe: 2x128
# CoLA, seed 44, 5 ep, gamma 1, alpha_final 1, teacher lr 1e-3, train only) WITH a level head (--teacher-lambda-level 1.0),
# K = 25 and 50 rows ahead, in parallel; then their level posteriors on H (teacher_level_eval.py).
# usage on the pod (from next/): GPUS=0 nohup setsid bash pod_tlevel.sh < /dev/null > runs/pod_lvy.out 2>&1 &
# chain log runs/lvy_chain.log (LVY_DONE at the end; pull_lvy.sh conventions)
set -uo pipefail
cd "${NEXT_DIR:-/root/wnn_connectome_starterpack/next}" || exit 1
PY=${PY:-python3}
GPUS=(${GPUS:-0})
LOG=runs/lvy_chain.log
mkdir -p runs runs/stair_20261104
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${SMOKE:-}" ]; then T_RUN=(--max-train-seqs 2 --epochs 1 --batch 2); PFX=smoke_; EP=1
else T_RUN=(--epochs 5 --batch 32); PFX=; EP=5; fi
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
step() {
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
arm() {   # arm <gpu> <K>
  local gpu=$1 K=$2 name="TL$2"
  step "$gpu" "teacher_$name" train_cola.py --name "${PFX}T_${name}_s44" --no-include-valid "${T_RUN[@]}" --seed 44 \
       --gamma 1.0 --alpha-final 1.0 --teacher-lr 1e-3 --K "$K" --teacher-lambda-level 1.0 --no-export --base-cache none \
       || { say "ARM $name: teacher FAILED"; return; }
  step "$gpu" "post_$name" teacher_level_eval.py --run "${PFX}T_${name}_s44" --epoch "$EP" --tag "${PFX}${name}" \
       || say "ARM $name: posteriors FAILED"
  say "ARM $name done"
}
say "TLEVEL chain start: GPUS=${GPUS[*]} python=$($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__)')"
[ -n "${SMOKE:-}" ] || until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 30; done
for f in ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "LVY_DONE (failed)"; exit 1; }
done
"$PY" -c "import matplotlib" 2>/dev/null || { say "matplotlib missing -> installing"; pip install -q matplotlib > /dev/null 2>&1; }
say "inputs ready"
g0=${GPUS[0]}; g1=${GPUS[1]:-${GPUS[0]}}
arm "$g0" 25 & p1=$!
sleep 20
arm "$g1" 50 & p2=$!
wait $p1 $p2
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "LVY_DONE"
