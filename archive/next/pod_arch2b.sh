#!/usr/bin/env bash
# ROUND 4b: relaunch of the two event-memory lanes with the blocked event attention (the first version used 18 GB at
# batch 64 and the third lane OOM'd). Same recipe as pod_arch2.sh; TFM2 (vanilla control) keeps running from the first chain.
# Writes to the same runs/arch2_chain.log; when both lanes AND the first chain's TFM2 fine-tunes are done -> ARCH2_ALL_DONE.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True     # keep reserved ~= allocated: three lanes must share 31 GB
LOG=runs/arch2_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--no-include-valid --batch 64 --lr 3e-4 --warmup-frac 0.10 --wd 0.1 --epochs 10 --seed 42 --no-export --base-cache none"
FT="--fold H --epochs 4 --batch 32 --no-export --base-cache none"
TFM="--ar-dim 256 --ar-layers 4 --ar-heads 4 --ar-head-dim 64 --ar-window 128 --ar-ff 512"
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
tovol() { [ -d /mnt/connectome ] && mkdir -p /mnt/connectome/runs && cp -ru "$(latest "$1")" /mnt/connectome/runs/ 2>/dev/null && say "copied $1 to volume"; }
say "ROUND 4b start (blocked event attention)"
gate() { local tag=$1; shift; "$@" --dry-run --runs-root /root/dryruns > "runs/arch2b_dry_$tag.log" 2>&1; local rc=$?
  if [ $rc -ne 0 ] || ! grep -q "eval (" "runs/arch2b_dry_$tag.log"; then say "ARCH2B_DRY_FAILED $tag (exit $rc)"; return 1; fi; say "dry-run $tag ok"; }
gate tfmev   $PY -B train_distill_arch.py --arch tfm --name DRY_TFMEV $PRE $LAB $TFM --ar-events 32 || exit 1
gate tfmevsp $PY -B train_distill_arch.py --arch tfm --name DRY_TFMEVSP $PRE $LAB $TFM --ar-events 32 --ar-head spread || exit 1
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
lane() {   # lane <pretrain name> <args...> ; an OOM at start waits for GPU memory and retries once
  local run=$1; shift
  say "START $run gpu0"
  CUDA_VISIBLE_DEVICES=0 $PY -B train_distill_arch.py --name "$run" "$@" > "runs/pod_$run.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] && grep -q OutOfMemoryError "runs/pod_$run.log"; then
    say "OOM $run (gpu used $(gpu_used) MiB) -> waiting for memory, then one retry"
    rm -rf "$(latest "$run")"
    mv "runs/pod_$run.log" "runs/pod_${run}_oom.log"
    until [ "$(gpu_used)" -lt 20000 ]; do sleep 60; done
    say "RETRY $run (gpu used $(gpu_used) MiB)"
    CUDA_VISIBLE_DEVICES=0 $PY -B train_distill_arch.py --name "$run" "$@" > "runs/pod_$run.log" 2>&1
    rc=$?
  fi
  say "END $run exit=$rc"
  tovol "$run"
  [ $rc -eq 0 ] || return $rc
  local ck; ck=$(lastck "$run")
  [ -n "$ck" ] || { say "SKIP ft$run (no checkpoint)"; return 1; }
  for lr in 3e-5 5e-5; do
    local ftname="ft${run}_lr${lr}_H"
    say "START $ftname gpu0 (init $ck)"
    CUDA_VISIBLE_DEVICES=0 $PY -B ft_valid_arch.py --init "$ck" --name "$ftname" --lr $lr $FT > "runs/pod_$ftname.log" 2>&1
    say "END $ftname exit=$?"
    tovol "$ftname"
  done
}
lane TFM2EV --arch tfm $PRE $LAB $TFM --ar-events 32 &
sleep 20
lane TFM2EVSP --arch tfm $PRE $LAB $TFM --ar-events 32 --ar-head spread &
wait
until grep -q "END ftTFM2_lr5e-5_H" "$LOG"; do sleep 30; done
say "ARCH2_ALL_DONE"
