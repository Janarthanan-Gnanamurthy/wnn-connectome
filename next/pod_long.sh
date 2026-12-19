#!/usr/bin/env bash
# 2026-11-15 last day, 14:35 UTC. LONG truth-only + AWD runs (the #2 player's public hints: ~20 h on one L40S, no
# distillation, "complex model regularized to self-discover features", size = biggest gain). Our truth-only runs were
# <= 10 epochs. Two lanes, 3x416 (largest size with a platform-proven runtime: S416 39m17s), EPOCHS epochs (default 28),
# cosine, lr 4.6e-4, batch 64:
#   L416m: medium regularisation (dropout 0.25, wd 0.05, wdrop 0.3, in-drop 0.1)  = T416 with a long schedule
#   L416s: strong regularisation (dropout 0.40, wd 0.10, wdrop 0.5, in-drop 0.2)
# Then, from the LAST epoch, the standard LB-best ft (stop after 3) and the AWD ft (stop after 4) IN PARALLEL.
# Log runs/long_chain.log (LONG_DONE). References: TR416 (truth, no AWD, 10 ep) 0.6621/0.6674/0.6712/0.6733/0.6742 then
# down; best soft pretrain SR416 e10 0.6774; LB-best ft e2 0.68034 / NF 0.60570.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/long_chain.log
EPOCHS=${EPOCHS:-28}
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "LONG_START lanes L416m + L416s (truth only, AWD, $EPOCHS epochs)"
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
lane L416m 0.25 "--wdrop 0.3 --locked-drop --in-drop 0.1" --hidden 416 --layers 3 --wd 0.05 --lr 4.6e-4 &
p1=$!; sleep 45
lane L416s 0.40 "--wdrop 0.5 --locked-drop --in-drop 0.2" --hidden 416 --layers 3 --wd 0.10 --lr 4.6e-4 &
p2=$!
wait $p1 $p2
say "LONG_DONE"
