#!/usr/bin/env bash
# Width lane added to the TD pod (user-approved 2026-11-08; user then asked for it WITH TD labels): 3x384 with PLAIN GRU blocks (no highway gate, which is
# ~25% of a highway layer's matrices) so the int8 runtime stays ~ the 3x320 highway's (~43 min). Labels = LB-best causal
# half (trainBig2) + TD97 look-ahead half (as lane TD97), w_la 0.5, 7-epoch pretrain, batch 64, lr 6e-4; R fine-tune
# lr 1e-4, epoch 2 packaged. Control = the LB-best 3x320 highway (DBT_L3H320 / ftDBT_L3H320_H).
# Runs beside pod_td.sh on GPU 0; writes its markers into runs/td_chain.log (LANE_W384T_DONE) and logs runs/td_*_W384T_try*.log
# so the TD finisher's pull helper (lane_list.sh DTD_W384T_s42 ftDTD_W384T_H) collects it.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/td_chain.log
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/td_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --hidden 384 --layers 3 --block plain --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainTD_l97_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none)
say "W384T lane start (3x384 plain blocks, TD97 look-ahead labels; user: wider model WITH TD)"
[ -f labels/trainTD_l97_la.npy ] || { say "MISSING TD97 labels (W384T)"; say "LANE_W384T_DONE"; exit 1; }
if step smoke_pre_W384T train_distill.py --name smoke_DW384T "${COMMON[@]}" --max-train-seqs 2 --epochs 1 --batch 2 \
   && step smoke_ft_W384T ft_valid.py --init "$(latest smoke_DW384T)/checkpoints/epoch001.pt" --fold H --lr 1e-4 --epochs 1 \
        --max-batches 2 --name smoke_ftDW384T_H --no-export --base-cache none; then
  say "SMOKE_OK_W384T"
else
  say "SMOKE FAILED (W384T)"; say "LANE_W384T_DONE"; exit 1
fi
if step pre_W384T train_distill.py --name DTD_W384T_s42 "${COMMON[@]}" --batch 64 --epochs 7; then
  step ft_W384T ft_valid.py --init "$(latest DTD_W384T_s42)/checkpoints/epoch007.pt" --fold H --lr 1e-4 --name ftDTD_W384T_H \
    --no-export --base-cache none || say "ft_W384T FAILED"
else
  say "pre_W384T FAILED"
fi
say "LANE_W384T_DONE"
