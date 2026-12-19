#!/usr/bin/env bash
# RTX 5090 pod (user-approved 2026-10-27): regime-switching event model vs the LB-0.66235 recipe, three lanes on one GPU.
#   RSEM_R6 : rsem.py, 6-regime filter + event heads   (pretrain = D256 recipe: train only, batch 64, lr 6e-4, wd 0.01,
#   RSEM_R0 : same without the regime filter             7 epochs, 0.5 causal + 0.5 LA25 labels, w_floor 0.1, chunk norm)
#   CTRL    : stock train_distill.py D256 recipe          (the LB-0.66235 pretrain, same machine)
# each followed by the scored-row fine-tune on R (lr 1e-4, 6 epochs, batch 32), evaluated on H every epoch.
# Training only (no export). Writes runs/ and runs/rsem_chain.log.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
mkdir -p runs
LOG=runs/rsem_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--split train --hidden 256 --batch 64 --lr 6e-4 --wd 0.01 --w-floor 0.1 --norm chunk --epochs 7 --seed 42"

until grep -q DL_DONE /root/dl.log 2>/dev/null; do sleep 10; done
say "dataset ready"
$PY -B train_rsem.py --name RSEM_POD_SMOKE --runs-root /root/dryruns --split train --batch 2 --max-train-seqs 2 \
    --max-batches 1 --epochs 1 --eval-seqs 2 --eval-batch 2 $LAB > runs/rsem_smoke.log 2>&1
rc=$?
say "smoke exit=$rc"
if [ $rc -ne 0 ] || ! grep -q "eval (" runs/rsem_smoke.log; then say "SMOKE_FAILED"; exit 1; fi

lane_rsem() {   # lane_rsem <name> <regimes>
  local name=$1 R=$2
  say "START $name"
  $PY -B train_rsem.py --name "$name" $PRE --regimes "$R" $LAB > "runs/pod_$name.log" 2>&1
  say "END $name exit=$?"
  local ck; ck=$(ls -d runs/${name}_2* | sort | tail -1)/checkpoints/epoch007.pt
  [ -f "$ck" ] || { say "missing $ck"; return 1; }
  say "START ft$name"
  $PY -B train_rsem.py --name "ft${name}_H" --split H --init "$ck" --lr 1e-4 --epochs 6 --batch 32 > "runs/pod_ft$name.log" 2>&1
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
lane_rsem RSEM_R6 6 &
lane_rsem RSEM_R0 0 &
lane_ctrl &
wait
say "RSEM_DONE"
