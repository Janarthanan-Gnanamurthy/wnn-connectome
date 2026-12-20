#!/usr/bin/env bash
# RTX 5090 pod, round 2 (user-approved 2026-10-28): the regime model with the tick-distribution head DISTILLED from
# the teacher (--ce-target teacher: Gaussian around the soft label instead of the hard tick), against the stock recipe.
#   RSEM_T6E : 6 regimes, teacher CE, change/hazard/jump heads at 0.02
#   RSEM_T6  : 6 regimes, teacher CE, no change/hazard/jump heads
#   CTRL     : stock train_distill.py D256 recipe (the LB-0.66235 pretrain)
# Pretrain = D256 recipe (train only, batch 64, lr 6e-4, wd 0.01, 7 epochs, 0.5 causal + 0.5 LA25 labels), then the
# scored-row fine-tune on R (lr 1e-4, 6 epochs, batch 32, hard labels). Then a seed-43 fine-tune of each pretrain.
# Training only (no export). Writes runs/ and runs/rsem2_chain.log.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/rsem2_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--split train --hidden 256 --batch 64 --lr 6e-4 --wd 0.01 --w-floor 0.1 --norm chunk --epochs 7 --seed 42 --regimes 6 --ce-target teacher"
EV="--lambda-chg 0.02 --lambda-haz 0.02 --lambda-jmp 0.02"
NOEV="--lambda-chg 0 --lambda-haz 0 --lambda-jmp 0"

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 10; done
until [ -f labels/LABELS_READY ]; do sleep 10; done
say "dataset + labels ready"
$PY -B train_rsem.py --name RSEM2_POD_SMOKE --runs-root /root/dryruns --split train --batch 2 --max-train-seqs 2 \
    --max-batches 1 --epochs 1 --eval-seqs 2 --eval-batch 2 --ce-target teacher $LAB > runs/rsem2_smoke.log 2>&1
rc=$?
say "smoke exit=$rc"
if [ $rc -ne 0 ] || ! grep -q "eval (" runs/rsem2_smoke.log; then say "SMOKE_FAILED"; exit 1; fi

lane_rsem() {   # lane_rsem <name> <head-lambda args>
  local name=$1; shift
  say "START $name"
  $PY -B train_rsem.py --name "$name" $PRE "$@" $LAB > "runs/pod_$name.log" 2>&1
  say "END $name exit=$?"
  local ck; ck=$(ls -d runs/${name}_2* | sort | tail -1)/checkpoints/epoch007.pt
  [ -f "$ck" ] || { say "missing $ck"; return 1; }
  say "START ft$name"
  $PY -B train_rsem.py --name "ft${name}_H" --split H --init "$ck" --lr 1e-4 --epochs 6 --batch 32 "$@" > "runs/pod_ft$name.log" 2>&1
  say "END ft$name exit=$?"
}
lane_ctrl() {
  say "START CTRL"
  $PY -B train_distill.py --name CTRL_D256 --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 --seed 42 $LAB \
      --no-export --base-cache none > runs/pod_CTRL.log 2>&1
  say "END CTRL exit=$?"
  local ck; ck=$(ls -d runs/CTRL_D256_2* | sort | tail -1)/checkpoints
  local last; last=$(ls "$ck"/epoch0*.pt | grep -v teacher | sort | tail -1)
  say "START ftCTRL (init $last)"
  $PY -B ft_valid.py --init "$last" --fold H --lr 1e-4 --name ftCTRL_H --no-export --base-cache none > runs/pod_ftCTRL.log 2>&1
  say "END ftCTRL exit=$?"
}
lane_rsem RSEM_T6E $EV &
lane_rsem RSEM_T6 $NOEV &
lane_ctrl &
wait
say "MAIN_DONE"

# second fine-tune seed of every pretrain (noise estimate), all three at once
CKA=$(ls -d runs/RSEM_T6E_2* | sort | tail -1)/checkpoints/epoch007.pt
CKB=$(ls -d runs/RSEM_T6_2* | sort | tail -1)/checkpoints/epoch007.pt
CKC=$(ls -d runs/CTRL_D256_2* | sort | tail -1)/checkpoints/epoch007.pt
say "START seed43"
$PY -B train_rsem.py --name ftRSEM_T6E_H_s43 --split H --init "$CKA" --lr 1e-4 --epochs 6 --batch 32 --seed 43 $EV > runs/pod_ftRSEM_T6E_s43.log 2>&1 &
$PY -B train_rsem.py --name ftRSEM_T6_H_s43 --split H --init "$CKB" --lr 1e-4 --epochs 6 --batch 32 --seed 43 $NOEV > runs/pod_ftRSEM_T6_s43.log 2>&1 &
$PY -B ft_valid.py --init "$CKC" --fold H --lr 1e-4 --seed 43 --name ftCTRL_H_s43 --no-export --base-cache none > runs/pod_ftCTRL_s43.log 2>&1 &
wait
say "RSEM2_DONE"
