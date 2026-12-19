#!/usr/bin/env bash
# ROUND 4 -- target-aware Transformer, trained with a recipe sized for Transformers (not the GRU's):
#   pretrain : train only, batch 64, AdamW lr 3e-4, warmup 10 %, wd 0.1, 10 epochs, soft labels 0.5 causal4-mean + 0.5 LA25
#   fine-tune: ft_valid --fold H, hard labels, scored-row weighting, 4 epochs, at lr 3e-5 AND lr 5e-5 (two runs per pretrain)
# Lanes (LANES env, default the three Transformer variants; add "ctrl" for the GRU reference under the SAME recipe):
#   tfm     : vanilla StreamTransformer 4 x d256, W128                 (the recipe control)
#   tfmev   : + event memory, 32 quote-change slots per layer           (--ar-events 32)
#   tfmevsp : + event memory + structured spread/move head             (--ar-events 32 --ar-head spread)
#   ctrl    : 2x256 highway GRU with this recipe (optional)
# Writes runs/<name>_<ts>/ and runs/arch2_chain.log (ARCH2_DONE at the end); copies finished runs to /mnt/connectome/runs/.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/arch2_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--no-include-valid --batch 64 --lr 3e-4 --warmup-frac 0.10 --wd 0.1 --epochs 10 --seed 42 --no-export --base-cache none"
FT="--fold H --epochs 4 --batch 32 --no-export --base-cache none"
TFM="--ar-dim 256 --ar-layers 4 --ar-heads 4 --ar-head-dim 64 --ar-window 128 --ar-ff 512"
LANES=${LANES:-"tfm tfmev tfmevsp"}
GPUS=${GPUS:-"0"}

latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
tovol() { [ -d /mnt/connectome ] && mkdir -p /mnt/connectome/runs && cp -ru "$(latest "$1")" /mnt/connectome/runs/ 2>/dev/null && say "copied $1 to volume"; }

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 10; done
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy; do [ -f "$f" ] || { say "ARCH2_FAILED missing $f"; exit 1; }; done
say "dataset + labels ready; lanes: $LANES"

gate() {   # gate <tag> <cmd...>
  local tag=$1; shift
  "$@" --dry-run --runs-root /root/dryruns > "runs/arch2_dry_$tag.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q "eval (" "runs/arch2_dry_$tag.log"; then say "ARCH2_DRY_FAILED $tag (exit $rc)"; return 1; fi
  say "dry-run $tag ok"
}
ok=1
for l in $LANES; do
  case $l in
    ctrl)    gate ctrl    $PY -B train_distill.py --name DRY_CTRL --hidden 256 $PRE $LAB || ok=0 ;;
    tfm)     gate tfm     $PY -B train_distill_arch.py --arch tfm --name DRY_TFM $PRE $LAB $TFM || ok=0 ;;
    tfmev)   gate tfmev   $PY -B train_distill_arch.py --arch tfm --name DRY_TFMEV $PRE $LAB $TFM --ar-events 32 || ok=0 ;;
    tfmevsp) gate tfmevsp $PY -B train_distill_arch.py --arch tfm --name DRY_TFMEVSP $PRE $LAB $TFM --ar-events 32 --ar-head spread || ok=0 ;;
  esac
done
[ $ok -eq 1 ] || { say "ARCH2_FAILED (dry-run gate)"; exit 1; }

lane() {   # lane <gpu> <pretrain name> <script> <args...> ; two fine-tunes follow (lr 3e-5, lr 5e-5)
  local gpu=$1 run=$2 script=$3; shift 3
  local ftscript=ft_valid.py
  [ "$script" = train_distill_arch.py ] && ftscript=ft_valid_arch.py
  say "START $run gpu$gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B "$script" --name "$run" "$@" > "runs/pod_$run.log" 2>&1
  local rc=$?
  say "END $run exit=$rc"
  tovol "$run"
  [ $rc -eq 0 ] || return $rc
  local ck; ck=$(lastck "$run")
  [ -n "$ck" ] || { say "SKIP ft$run (no checkpoint)"; return 1; }
  for lr in 3e-5 5e-5; do
    local ftname="ft${run}_lr${lr}_H"
    say "START $ftname gpu$gpu (init $ck)"
    CUDA_VISIBLE_DEVICES=$gpu $PY -B "$ftscript" --init "$ck" --name "$ftname" --lr $lr $FT > "runs/pod_$ftname.log" 2>&1
    say "END $ftname exit=$?"
    tovol "$ftname"
  done
}

gpus=($GPUS); i=0
for l in $LANES; do
  g=${gpus[$((i % ${#gpus[@]}))]}; i=$((i + 1))
  case $l in
    ctrl)    lane $g CTRL2_D256 train_distill.py --hidden 256 $PRE $LAB & ;;
    tfm)     lane $g TFM2 train_distill_arch.py --arch tfm $PRE $LAB $TFM & ;;
    tfmev)   lane $g TFM2EV train_distill_arch.py --arch tfm $PRE $LAB $TFM --ar-events 32 & ;;
    tfmevsp) lane $g TFM2EVSP train_distill_arch.py --arch tfm $PRE $LAB $TFM --ar-events 32 --ar-head spread & ;;
  esac
  sleep 20
done
wait
say "ARCH2_DONE"
