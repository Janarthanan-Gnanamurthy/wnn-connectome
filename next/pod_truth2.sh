#!/usr/bin/env bash
# 2026-11-15 last day, 14:05 UTC (user: the soft-label AWD lanes are pointless -> stopped). TRUTH-ONLY + AWD variants next
# to the running T416 (3x416, dropout 0.25, wd 0.05, wdrop 0.3, in-drop 0.1) of pod_awd15.sh:
#   T416s: 3x416, STRONGER regularisation (dropout 0.40, wd 0.10, wdrop 0.5, in-drop 0.2), lr 4.6e-4, 10 ep
#   T320s: 3x320 (the LB-best size), the same strong regularisation, lr 6e-4, 10 ep  -> size trend + safe 42-min format
# Controls: TR416 (truth only, no AWD) H e1-e7 0.6621/0.6674/0.6712/0.6733/0.6742/0.6733/0.6694; ft e2 0.67792 / NF 0.60054.
# Each lane: pretrain -> standard LB-best ft (stop after 3) -> AWD ft (stop after 4). Log runs/truth2_chain.log (TRUTH2_DONE).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/truth2_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "TRUTH2_START lanes T416s + T320s (truth only, strong AWD)"
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 1.0 --no-export --base-cache none --batch 64)
lane() {   # tag last_epoch dropout "<awd flags>" -- pretrain args...
  local tag=$1 last=$2 dr=$3 awd=$4; shift 4
  local pre="DAWD_${tag}_s42"
  # shellcheck disable=SC2086
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" $awd --dropout "$dr" "$@" > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    local ck; ck=$(printf "%s/checkpoints/epoch%03d.pt" "$d" "$last")
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "ftDAWD_${tag}_H" \
      --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
    # shellcheck disable=SC2086
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 4 --name "ftDAWD_${tag}_awd_H" \
      --dropout "$dr" $awd --no-export --base-cache none > runs/laba_ftawd_${tag}_try1.log 2>&1 \
      && say "FTAWD_${tag}_DONE" || say "FTAWD_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane T416s 10 0.40 "--wdrop 0.5 --locked-drop --in-drop 0.2" --hidden 416 --layers 3 --wd 0.10 --lr 4.6e-4 --epochs 10 &
p1=$!; sleep 45
lane T320s 10 0.40 "--wdrop 0.5 --locked-drop --in-drop 0.2" --hidden 320 --layers 3 --wd 0.10 --lr 6e-4 --epochs 10 &
p2=$!
wait $p1 $p2
say "TRUTH2_DONE"
