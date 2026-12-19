#!/usr/bin/env bash
# Lium pod (2x L40S): Phase C students in 4 parallel lanes (2 per GPU), each followed by the scored-row hard-label
# fine-tune on R (ft_valid --fold H --lr 1e-4), evaluated on H. Training-only on the pod (--no-export); packaging
# and validation happen locally with the verified C engine. Writes only runs/ and runs/pod_*.log.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/pod_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LC=labels/trainC_causal_mean.npy
LA25=labels/trainLA_LAe2e_la.npy
COMMON_LABELS="--labels-causal $LC --labels-la $LA25 --w-la 0.5 --alpha 0.0"

lane() {   # lane <gpu> <run name> <ft name> <script> <args...>
  local gpu=$1 run=$2 ftname=$3; shift 3
  say "START $run gpu$gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B "$@" --name "$run" --no-export --base-cache none > "runs/pod_$run.log" 2>&1
  local rc=$?
  say "END $run exit=$rc"
  [ $rc -eq 0 ] || return $rc
  local ck; ck=$(ls -d runs/${run}_2* | sort | tail -1)/checkpoints
  local last; last=$(ls "$ck"/epoch0*.pt | grep -v teacher | sort | tail -1)
  say "START $ftname gpu$gpu (init $last)"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B ft_valid.py --init "$last" --fold H --lr 1e-4 --name "$ftname" --no-export \
      --base-cache none > "runs/pod_$ftname.log" 2>&1
  say "END $ftname exit=$?"
}

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 15; done
say "dataset ready; dry-run gate"
CUDA_VISIBLE_DEVICES=0 $PY -B train_distill.py --name POD_DRY --runs-root /root/dryruns --no-include-valid --hidden 256 --batch 64 \
    --seed 42 $COMMON_LABELS --dry-run --no-export --base-cache none > runs/pod_dryrun.log 2>&1
rc=$?
say "dry-run exit=$rc"
if [ $rc -ne 0 ] || ! grep -q "eval (" runs/pod_dryrun.log; then say "POD_DRY_FAILED"; exit 1; fi
say "starting lanes"

lane 0 D256_s42 ftD256_H train_distill.py --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 --seed 42 $COMMON_LABELS &
lane 1 D256jy_s42 ftD256jy_H train_distill.py --no-include-valid --input raw_std --block plain --no-in-norm --no-out-norm \
     --hidden 256 --batch 64 --lr 2e-3 --epochs 3 --loss wmse --w-floor 0.2 --seed 42 $COMMON_LABELS &
lane 0 D2_s43 ftD2_H train_distill.py --no-include-valid --batch 32 --epochs 5 --seed 43 $COMMON_LABELS &
( say "hybrid lane waiting for HYBRID_READY"
  until [ -f HYBRID_READY ]; do sleep 30; done
  say "START hybrid_cmd.sh gpu1"
  CUDA_VISIBLE_DEVICES=1 bash hybrid_cmd.sh >> runs/pod_hybrid.log 2>&1
  say "END hybrid_cmd.sh exit=$?" ) &
wait
say "POD_DONE"
