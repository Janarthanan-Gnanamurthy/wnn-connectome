#!/usr/bin/env bash
# Phase C (overnight, detached, one GPU job at a time). Writes only new runs/ dirs, labels/*LA50*, runs/phaseC_*.log.
#  1. LA50: end-to-end look-ahead teacher reading rows t+1..t+50 (train-only) + its train/valid labels
#  2. D256    : distilled 2x256 highway student (our recipe), batch 64, lr 6e-4, 7 epochs, labels 0.5 causal + 0.5 LA25
#  3. D256jy  : jy447's member: raw_std, plain GRU, no norms, 2x256, batch 64, lr 2e-3, 3 epochs, wmse floor 0.2, same labels
#  4. D3_LA50 : D1's recipe (H128, seed 42) with labels 0.5 causal + 0.5 LA50 -> teacher-horizon test, paired with D1
#  5. D2      : D1's recipe at seed 43 (seed noise / averaging partner)
#  6. hybrid  : waits for HYBRID_READY (code built + verified separately), then runs hybrid_cmd.sh
# Every student gets the scored-row hard-label fine-tune on R (ft_valid --fold H --lr 1e-4), evaluated on H.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/phaseC_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
step() {   # step <name> <python args...>; returns the exit code (chain continues)
  local name=$1; shift
  say "START $name"
  "$PY" -B "$@" > "runs/phaseC_$name.log" 2>&1
  local rc=$?
  say "END $name exit=$rc"
  return $rc
}
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
ft() {     # ft <student run prefix> <ft name>
  local ck; ck=$(latest "$1")/checkpoints
  local last; last=$(ls "$ck"/epoch0*.pt 2>/dev/null | grep -v teacher | sort | tail -1)
  if [ -z "$last" ]; then say "SKIP ft $2 (no checkpoint for $1)"; return 1; fi
  step "$2" ft_valid.py --init "$last" --fold H --lr 1e-4 --name "$2" --fp16-pkg
}
LC=labels/trainC_causal_mean.npy
LA25=labels/trainLA_LAe2e_la.npy
say "PHASE_C_START"

# 1. 50-row look-ahead teacher + labels
if step LA50 train_cola.py --name LA50e2e_s45 --no-include-valid --batch 32 --epochs 5 --seed 45 --gamma 1.0 --alpha-final 1.0 \
     --teacher-lr 1e-3 --K 50 --fp16-pkg; then
  LA50CK=$(latest LA50e2e_s45)/checkpoints/epoch005.pt
  step labels_trainLA50 write_labels.py --kind train --groups all --out-dir labels --tag trainLA_LA50 --batch 32 --la "$LA50CK"
  step labels_validLA50 write_labels.py --kind valid --groups all --out-dir labels --tag validLA_LA50 --batch 32 --la "$LA50CK"
fi

# 2. wide distilled student, our recipe
step D256 train_distill.py --name D256_s42 --no-include-valid --hidden 256 --batch 64 --lr 6e-4 --epochs 7 --seed 42 --fp16-pkg \
     --labels-causal "$LC" --labels-la "$LA25" --w-la 0.5 --alpha 0.0 && ft D256_s42 ftD256_H

# 3. jy447's member on our labels
step D256jy train_distill.py --name D256jy_s42 --no-include-valid --input raw_std --block plain --no-in-norm --no-out-norm \
     --hidden 256 --batch 64 --lr 2e-3 --epochs 3 --loss wmse --w-floor 0.2 --seed 42 --fp16-pkg \
     --labels-causal "$LC" --labels-la "$LA25" --w-la 0.5 --alpha 0.0 && ft D256jy_s42 ftD256jy_H

# 4. teacher-horizon test (needs the LA50 labels)
if [ -f labels/trainLA_LA50_la.npy ]; then
  step D3_LA50 train_distill.py --name D3_LA50_s42 --no-include-valid --batch 32 --epochs 5 --seed 42 --fp16-pkg \
       --labels-causal "$LC" --labels-la labels/trainLA_LA50_la.npy --w-la 0.5 --alpha 0.0 && ft D3_LA50_s42 ftD3_LA50_H
else
  say "SKIP D3_LA50 (no LA50 labels)"
fi

# 5. seed replicate of D1
step D2 train_distill.py --name D2_s43 --no-include-valid --batch 32 --epochs 5 --seed 43 --fp16-pkg \
     --labels-causal "$LC" --labels-la "$LA25" --w-la 0.5 --alpha 0.0 && ft D2_s43 ftD2_H

# 6. hybrid (TCN front-end + 2x256 GRU + local attention), once its code is verified
say "waiting for HYBRID_READY"
until [ -f HYBRID_READY ]; do sleep 60; done
say "START hybrid_cmd.sh"
bash hybrid_cmd.sh >> runs/phaseC_hybrid.log 2>&1
say "END hybrid_cmd.sh exit=$?"
say "PHASE_C_DONE"
