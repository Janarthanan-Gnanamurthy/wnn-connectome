#!/usr/bin/env bash
# ROUND 5 on a Lium pod: teachers built for the student (plan: next/research/plan_20261103_distmatch.md).
#   arms (narrow 2x128, all teachers seed 44, students seeds 42 + 43, same recipe as D1):
#     K5, K10, K25   look-ahead teachers reading 5 / 10 / 25 future rows (K25 = the D1 control, re-run on this pod)
#     LB03, LB1      K25 "learnable" teachers: L_T += beta * MSE(teacher, sg(causal student)), beta 0.3 / 1.0
#     CUR            curriculum student: LA labels K5 (epochs 1-2) -> K10 (3) -> K25 (4-5); no teacher of its own
#   per arm: teacher (train_cola) -> train labels (write_labels) -> per seed: student (train_distill, 0.5 causal + 0.5 LA,
#            alpha 0, train only, 5 ep) -> scored-row fine-tune on R evaluated on H (ft_valid, lr 1e-4, 6 ep)
# usage on the pod (from next/):  GPUS="0 1" nohup setsid bash pod_teach.sh < /dev/null > runs/pod_teach.out 2>&1 &
# chain log runs/teach_chain.log (TEACH_DONE at the end); step logs runs/teach_<step>.log; markers in labels/*.READY|FAILED
# local rehearsal: NEXT_DIR=<copy of next/> PY=<python> SMOKE=1 GPUS=0 bash pod_teach.sh   (2-sequence teachers and
# labels, forward-only students and fine-tunes: exercises every lane, marker and file path in minutes)
set -uo pipefail
cd "${NEXT_DIR:-/root/wnn_connectome_starterpack/next}" || exit 1
PY=${PY:-python3}
GPUS=(${GPUS:-0})
SEEDS=${SEEDS:-"42 43"}
ARMS=${ARMS:-"K5 K10 K25 LB03 LB1 CUR"}
LOG=runs/teach_chain.log
if [ -n "${SMOKE:-}" ]; then
  T_RUN=(--max-train-seqs 2 --epochs 1 --batch 2); S_RUN=(--epochs 5 --batch 32 --dry-run); F_RUN=(--dry-run); LGROUPS=first:2
else
  T_RUN=(--epochs 5 --batch 32); S_RUN=(--epochs 5 --batch 32); F_RUN=(); LGROUPS=all
fi
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs labels
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch*.pt 2>/dev/null | sort | tail -1; }   # last epoch, never teacher_*
step() {   # step <gpu> <name> <python args...> ; one retry (OOM / transient CUDA errors); returns the exit code
  local gpu=$1 name=$2; shift 2
  local rc
  for try in 1 2; do
    say "START $name (gpu $gpu, try $try)"
    CUDA_VISIBLE_DEVICES=$gpu "$PY" -B "$@" > "runs/teach_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 60
  done
  return $rc
}
wait_marker() {   # wait_marker <name>... : 0 when every labels/<name>.READY exists, 1 as soon as one .FAILED exists
  while true; do
    local all=1
    for m in "$@"; do
      [ -f "labels/$m.FAILED" ] && return 1
      [ -f "labels/$m.READY" ] || all=0
    done
    [ $all -eq 1 ] && return 0
    sleep 30
  done
}

say "ROUND5 chain start: GPUS=${GPUS[*]} ARMS=$ARMS SEEDS=$SEEDS python=$($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__)')"
[ -n "${SMOKE:-}" ] || until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 30; done
DS=${DATASETS:-../datasets}
test -f "$DS/train.parquet" -a -f "$DS/valid.parquet" || { say "DATASET MISSING"; say "TEACH_DONE (failed)"; exit 1; }
say "dataset ready"

# ---------------------------------------------------------------- causal-teacher labels (same 4 train-only teachers as D1)
causal_lane() {
  local gpu=$1
  if [ -f labels/trainC_causal_mean.npy ] && [ -f labels/TRAINC.READY ]; then say "trainC labels present"; return; fi
  local c1=runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt
  local c2=runs/T0_trainonly_s43_20261026_225336/checkpoints/epoch005.pt
  local c3=runs/Tms_trainonly_s11_20261026_231736/checkpoints/epoch005.pt
  local c4=runs/Traw_trainonly_s12_20261026_234932/checkpoints/epoch005.pt
  if step "$gpu" labels_trainC write_labels.py --kind train --groups "$LGROUPS" --out-dir labels --tag trainC --batch 32 \
        --causal "$c1" "$c2" "$c3" "$c4"; then
    touch labels/TRAINC.READY
  else
    touch labels/TRAINC.FAILED
  fi
}

# ---------------------------------------------------------------- students + fine-tunes for one arm
students() {   # students <gpu> <arm> <train_distill label args...>
  local gpu=$1 arm=$2; shift 2
  for s in $SEEDS; do
    if ! step "$gpu" "D_${arm}_s$s" train_distill.py --name "D_${arm}_s$s" --no-include-valid --seed "$s" "${S_RUN[@]}" \
          --labels-causal labels/trainC_causal_mean.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none "$@"; then
      say "ARM $arm seed $s: student FAILED"; continue
    fi
    local ck; ck=$(lastck "D_${arm}_s$s")
    step "$gpu" "ft_${arm}_s$s" ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --name "ft_${arm}_s$s" \
         --no-export --base-cache none "${F_RUN[@]}" ${FTX[@]+"${FTX[@]}"} || say "ARM $arm seed $s: fine-tune FAILED"
  done
}

# ---------------------------------------------------------------- one teacher arm
teacher_lane() {   # teacher_lane <gpu> <arm> <K> <beta>
  local gpu=$1 arm=$2 K=$3 beta=$4
  local extra=()
  [ "$beta" != "0" ] && extra=(--learn-beta "$beta")
  if ! step "$gpu" "T_$arm" train_cola.py --name "T_${arm}_s44" --no-include-valid "${T_RUN[@]}" --seed 44 \
        --gamma 1.0 --alpha-final 1.0 --teacher-lr 1e-3 --K "$K" "${extra[@]}" --no-export --base-cache none; then
    touch "labels/$arm.FAILED"; say "ARM $arm: teacher FAILED"; return
  fi
  local ck; ck=$(lastck "T_${arm}_s44")
  if ! step "$gpu" "labels_$arm" write_labels.py --kind train --groups "$LGROUPS" --out-dir labels --tag "trainLA_$arm" --batch 32 --la "$ck"; then
    touch "labels/$arm.FAILED"; say "ARM $arm: labels FAILED"; return
  fi
  touch "labels/$arm.READY"
  wait_marker TRAINC || { say "ARM $arm: no causal labels, students skipped"; return; }
  students "$gpu" "$arm" --labels-la "labels/trainLA_${arm}_la.npy"
}

qr_lane() {   # quantile-map students: K25 labels (same as the control) + the pairwise ordering loss in BOTH stages
  local gpu=$1 arm=$2 lam=$3
  local FTX=(--lambda-rank "$lam")             # seen by students() for the fine-tune (bash dynamic scoping)
  wait_marker TRAINC K25 || { say "ARM $arm: K25 labels or causal labels failed, skipped"; return; }
  students "$gpu" "$arm" --labels-la labels/trainLA_K25_la.npy --lambda-rank "$lam"
}

qt_lane() {   # quantile-map TEACHER (K25 + ranking loss on the teacher) -> its labels -> quantile-map student (ranking loss in both stages)
  local gpu=$1 arm=$2 tlam=$3 slam=$4
  local FTX=(--lambda-rank "$slam")
  if ! step "$gpu" "T_$arm" train_cola.py --name "T_${arm}_s44" --no-include-valid "${T_RUN[@]}" --seed 44 \
        --gamma 1.0 --alpha-final 1.0 --teacher-lr 1e-3 --K 25 --teacher-lambda-rank "$tlam" --no-export --base-cache none; then
    touch "labels/$arm.FAILED"; say "ARM $arm: teacher FAILED"; return
  fi
  local ck; ck=$(lastck "T_${arm}_s44")
  if ! step "$gpu" "labels_$arm" write_labels.py --kind train --groups "$LGROUPS" --out-dir labels --tag "trainLA_$arm" --batch 32 --la "$ck"; then
    touch "labels/$arm.FAILED"; say "ARM $arm: labels FAILED"; return
  fi
  touch "labels/$arm.READY"
  wait_marker TRAINC || { say "ARM $arm: no causal labels, students skipped"; return; }
  students "$gpu" "$arm" --labels-la "labels/trainLA_${arm}_la.npy" --lambda-rank "$slam"
}

curriculum_lane() {
  local gpu=$1
  wait_marker TRAINC K5 K10 K25 || { say "ARM CUR: a K5/K10/K25 teacher or the causal labels failed, skipped"; return; }
  students "$gpu" CUR --labels-la labels/trainLA_K25_la.npy \
           --la-schedule "1-2=labels/trainLA_K5_la.npy;3=labels/trainLA_K10_la.npy;4-5=labels/trainLA_K25_la.npy"
}

# ---------------------------------------------------------------- lanes, round-robin over the GPUs
if [ -n "${WAIT_FOR:-}" ]; then          # e.g. WAIT_FOR=/root/.../next/runs/teach_chain.log : start after its TEACH_DONE
  say "waiting for TEACH_DONE in $WAIT_FOR"
  until grep -q TEACH_DONE "$WAIT_FOR" 2>/dev/null; do sleep 60; done
fi
i=0
gpu_next() { local g=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1)); echo "$g"; }
pids=()
g=$(gpu_next); causal_lane "$g" & pids+=($!)
for arm in $ARMS; do
  g=$(gpu_next)
  case $arm in
    K5)   teacher_lane "$g" K5 5 0 & ;;
    K10)  teacher_lane "$g" K10 10 0 & ;;
    K25)  teacher_lane "$g" K25 25 0 & ;;
    LB03) teacher_lane "$g" LB03 25 0.3 & ;;
    LB1)  teacher_lane "$g" LB1 25 1.0 & ;;
    CUR)  curriculum_lane "$g" & ;;
    QR01) qr_lane "$g" QR01 0.1 & ;;
    QR03) qr_lane "$g" QR03 0.3 & ;;
    QT03) qt_lane "$g" QT03 0.3 0.3 & ;;
    *)    say "unknown arm $arm"; continue ;;
  esac
  pids+=($!)
  sleep "${STAGGER:-20}"      # stagger start-up (data loader threads, CUDA context, page cache)
done
for p in "${pids[@]}"; do wait "$p"; done
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "TEACH_DONE"
