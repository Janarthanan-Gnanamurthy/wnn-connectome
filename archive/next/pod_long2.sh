#!/usr/bin/env bash
# 2026-11-15 last day, ~14:50 UTC (user: "stop T416 and start next runs"). Third LONG truth-only + AWD lane next to
# L416m / L416s of pod_long.sh: the SIZE axis.
#   L448m: 3x448 (largest size that fits the 60-min limit: int4 emu 60.6 us/row = the pair's cost, 42 min typical /
#          55 min on a slow host), medium regularisation (dropout 0.25, wd 0.05, wdrop 0.3, in-drop 0.1),
#          lr 4.3e-4 (6e-4 x 320/448), EPOCHS epochs (default 24), cosine, batch 64.
# Then the standard LB-best ft (stop after 3) and the AWD ft (stop after 4) in parallel from the last epoch.
# Log runs/long2_chain.log (LONG2_DONE).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/long2_chain.log
EPOCHS=${EPOCHS:-24}
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "LONG2_START lane L448m (truth only, AWD, $EPOCHS epochs)"
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 1.0 --no-export --base-cache none --batch 64)
lane() {   # tag dropout "<awd flags>" -- pretrain args...
  local tag=$1 dr=$2 awd=$3; shift 3
  local pre="DAWD_${tag}_s42"
  # shellcheck disable=SC2086
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" $awd --dropout "$dr" --epochs "$EPOCHS" "$@" > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    local ck; ck=$(printf "%s/checkpoints/epoch%03d.pt" "$d" "$EPOCHS")
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "ftDAWD_${tag}_H" \
      --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED" &
    local f1=$!
    # shellcheck disable=SC2086
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 4 --name "ftDAWD_${tag}_awd_H" \
      --dropout "$dr" $awd --no-export --base-cache none > runs/laba_ftawd_${tag}_try1.log 2>&1 \
      && say "FTAWD_${tag}_DONE" || say "FTAWD_${tag}_FAILED" &
    wait $f1 $!
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane L448m 0.25 "--wdrop 0.3 --locked-drop --in-drop 0.1" --hidden 448 --layers 3 --wd 0.05 --lr 4.3e-4
say "LONG2_DONE"
