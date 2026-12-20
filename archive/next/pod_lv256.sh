#!/usr/bin/env bash
# Level head at the LB-best width: D256 recipe (2x256, batch 64, 7 ep, lr 6e-4, 0.5 causal + 0.5 LA25 soft labels, train only)
# + level loss 0.1, then the R fine-tune (6 ep, lr 1e-4, level loss 1.0), then level posteriors on H at fine-tune epochs 3 and 6.
# usage on the pod (from next/): GPUS=0 nohup setsid bash pod_lv256.sh < /dev/null > runs/pod_lvy.out 2>&1 &
# chain log runs/lvy_chain.log (LVY_DONE at the end; same conventions as pod_lvy.sh, so pull_lvy.sh can collect it)
set -uo pipefail
cd "${NEXT_DIR:-/root/wnn_connectome_starterpack/next}" || exit 1
PY=${PY:-python3}
GPUS=(${GPUS:-0})
LOG=runs/lvy_chain.log
mkdir -p runs runs/stair_20261104
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -n "${SMOKE:-}" ]; then
  PRE=(--max-train-seqs 2 --epochs 1 --batch 2); FT=(--epochs 1 --max-batches 2); PFX=smoke_; EP_PRE=1; EPS="1"
else
  PRE=(--epochs 7 --batch 64 --lr 6e-4); FT=(--epochs 6); PFX=; EP_PRE=7; EPS="3 6"
fi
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
    sleep 30
  done
  return $rc
}
say "LV256 chain start: GPUS=${GPUS[*]} python=$($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__)')"
[ -n "${SMOKE:-}" ] || until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 30; done
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "LVY_DONE (failed)"; exit 1; }
done
"$PY" -c "import matplotlib" 2>/dev/null || { say "matplotlib missing -> installing"; pip install -q matplotlib > /dev/null 2>&1; }
say "inputs ready"
g=${GPUS[0]}
pre="${PFX}D_LV256_s42"; ft="${PFX}ftLV256_H"
if step "$g" pre_LV256 train_distill.py --name "$pre" --no-include-valid --seed 42 --hidden 256 "${PRE[@]}" \
     --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
     --lambda-level 0.1 --no-export --base-cache none; then
  ck="$(latest "$pre")/checkpoints/epoch$(printf %03d $EP_PRE).pt"
  if step "$g" ft_LV256 ft_valid.py --init "$ck" --fold H --lr 1e-4 "${FT[@]}" --lambda-level 1.0 --name "$ft" --no-export --base-cache none; then
    for e in $EPS; do
      step "$g" "post_LV256e$e" look_lab.py posteriors --run "$ft" --epoch "$e" --tag "${PFX}LV256e$e" || say "posteriors e$e FAILED"
    done
  else say "fine-tune FAILED"; fi
else say "pretrain FAILED"; fi
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "LVY_DONE"
