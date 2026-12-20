#!/usr/bin/env bash
# Pod side (run from next/): print the files of one depth-round lane worth pulling.
# usage: bash depth_list.sh <tag> <pretrain epochs>   e.g. depth_list.sh L4 7
# pretrain: top-level files + final checkpoint + final-epoch H predictions; fine-tune: top-level files,
# checkpoints of epochs 2-3 (the only ones packaged) and all H predictions; plus the lane's step logs.
tag=$1; ep=$2
E2=$(printf %02d "$ep"); E3=$(printf %03d "$ep")
pre=$(ls -d runs/D256${tag}_s42_2* 2>/dev/null | sort | tail -1)
ft=$(ls -d runs/ftD256${tag}_H_2* 2>/dev/null | sort | tail -1)
if [ -n "$pre" ]; then
  find "$pre" -maxdepth 1 -type f
  ls "$pre/checkpoints/epoch$E3.pt" "$pre/oof/ema_epoch${E2}_pred.npy" "$pre/oof/groups.npy" 2>/dev/null
fi
if [ -n "$ft" ]; then
  find "$ft" -maxdepth 1 -type f
  ls "$ft"/checkpoints/epoch002.pt "$ft"/checkpoints/epoch003.pt "$ft"/oof/*.npy 2>/dev/null
fi
ls runs/depth_*_"${tag}"_try*.log 2>/dev/null
exit 0
