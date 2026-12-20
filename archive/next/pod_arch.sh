#!/usr/bin/env bash
# ROUND 3 -- architecture families trained by us, same recipe for every lane (RTX 5090 pod, one GPU):
#   pretrain : train only, batch 64, lr 6e-4, wd 0.01, 7 epochs, soft labels 0.5 causal4-mean + 0.5 LA25, alpha 0, seed 42
#   fine-tune: ft_valid --fold H --lr 1e-4 --epochs 6 --batch 32 (hard labels, scored-row weighting), evaluated on H
# Lanes (LANES env, default all four, run in parallel on the one GPU):
#   ctrl   : 2x256 highway GRU, the LB-0.66235 recipe (train_distill.py)      -- reference (H 0.68109 at ft e3 on a 5090)
#   tfm    : StreamTransformer d256, 4 layers, 4 heads x 64, window 128, SwiGLU 512 (train_distill_arch.py --arch tfm)
#   mingru : MinGRUStack d256, 4 layers, SwiGLU 512, scan blocks of 16 (train_distill_arch.py --arch mingru)
#   hyb    : HybridTCNGRU: gated causal TCN d=1,2,4,8 + 2x256 highway GRU + local MQA attention W=64 (train_distill_hybrid.py)
# Training only (no export). Writes runs/<name>_<ts>/ (config, metrics.jsonl, oof/*.npy per epoch, checkpoints) and
# runs/arch_chain.log; copies each finished run to /mnt/connectome/runs/ when the volume is mounted.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/arch_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--no-include-valid --batch 64 --lr 6e-4 --epochs 7 --seed 42 --no-export --base-cache none"
FT="--fold H --lr 1e-4 --epochs 6 --batch 32 --no-export --base-cache none"
TFM="--ar-dim 256 --ar-layers 4 --ar-heads 4 --ar-head-dim 64 --ar-window 128 --ar-ff 512"
MGU="--ar-dim 256 --ar-layers 4 --ar-ff 512 --ar-sub 16"
HYB="--hy-hidden 256 --hy-u-dim 128 --hy-tcn-ch 128 --hy-dilations 1,2,4,8 --hy-attn-heads 4 --hy-attn-head-dim 32 --hy-attn-window 64 --hy-layers 2"
LANES=${LANES:-"ctrl tfm mingru hyb"}
GPUS=${GPUS:-"0"}                 # lanes are assigned round-robin over these CUDA device indices

latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
lastck() { ls "$(latest "$1")"/checkpoints/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1; }
tovol() { [ -d /mnt/connectome ] && mkdir -p /mnt/connectome/runs && cp -ru "$(latest "$1")" /mnt/connectome/runs/ 2>/dev/null && say "copied $1 to volume"; }

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 10; done
for f in labels/trainC_causal_mean.npy labels/trainLA_LAe2e_la.npy; do [ -f "$f" ] || { say "ARCH_FAILED missing $f"; exit 1; }; done
say "dataset + labels ready; lanes: $LANES"

# dry-run gates (forward only, 2 sequences each) before anything long starts
gate() {   # gate <tag> <cmd...>
  local tag=$1; shift
  "$@" --dry-run --runs-root /root/dryruns > "runs/arch_dry_$tag.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] || ! grep -q "eval (" "runs/arch_dry_$tag.log"; then say "ARCH_DRY_FAILED $tag (exit $rc)"; return 1; fi
  say "dry-run $tag ok"
}
ok=1
for l in $LANES; do
  case $l in
    ctrl)   gate ctrl   $PY -B train_distill.py --name DRY_CTRL --hidden 256 $PRE $LAB || ok=0 ;;
    tfm)    gate tfm    $PY -B train_distill_arch.py --arch tfm --name DRY_TFM $PRE $LAB $TFM || ok=0 ;;
    mingru) gate mingru $PY -B train_distill_arch.py --arch mingru --name DRY_MGU $PRE $LAB $MGU || ok=0 ;;
    hyb)    gate hyb    $PY -B train_distill_hybrid.py --name DRY_HYB $PRE $LAB $HYB || ok=0 ;;
  esac
done
[ $ok -eq 1 ] || { say "ARCH_FAILED (dry-run gate)"; exit 1; }

lane() {   # lane <gpu> <pretrain name> <ft name> <pretrain script+args...> ; the fine-tune script follows the pretrain script
  local gpu=$1 run=$2 ftname=$3 script=$4; shift 4
  local ftscript=ft_valid.py
  case $script in train_distill_arch.py) ftscript=ft_valid_arch.py ;; train_distill_hybrid.py) ftscript=ft_valid_hybrid.py ;; esac
  say "START $run gpu$gpu"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B "$script" --name "$run" "$@" > "runs/pod_$run.log" 2>&1
  local rc=$?
  say "END $run exit=$rc"
  tovol "$run"
  [ $rc -eq 0 ] || return $rc
  local ck; ck=$(lastck "$run")
  [ -n "$ck" ] || { say "SKIP $ftname (no checkpoint)"; return 1; }
  say "START $ftname gpu$gpu (init $ck)"
  CUDA_VISIBLE_DEVICES=$gpu $PY -B "$ftscript" --init "$ck" --name "$ftname" $FT > "runs/pod_$ftname.log" 2>&1
  say "END $ftname exit=$?"
  tovol "$ftname"
}

gpus=($GPUS); i=0
for l in $LANES; do
  g=${gpus[$((i % ${#gpus[@]}))]}; i=$((i + 1))
  case $l in
    ctrl)   lane $g CTRL_D256 ftCTRL_H train_distill.py --hidden 256 $PRE $LAB & ;;
    tfm)    lane $g TFM256L4 ftTFM256L4_H train_distill_arch.py --arch tfm $PRE $LAB $TFM & ;;
    mingru) lane $g MGU256L4 ftMGU256L4_H train_distill_arch.py --arch mingru $PRE $LAB $MGU & ;;
    hyb)    lane $g HYB256 ftHYB256_H train_distill_hybrid.py $PRE $LAB $HYB & ;;
  esac
  sleep 20
done
wait
say "ARCH_DONE"
