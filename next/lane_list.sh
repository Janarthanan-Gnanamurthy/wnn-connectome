#!/usr/bin/env bash
# Pod side (run from next/): print the files of one chain lane worth pulling (generic form of depth_list.sh).
# usage: bash lane_list.sh <pretrain run name> <fine-tune run name> <pretrain epochs> <step-log glob>
#   e.g. lane_list.sh DBT_L4H256_s42 ftDBT_L4H256_H 7 'bigt_*_L4H256_try*.log'
# pretrain: top-level files + final checkpoint + final-epoch H predictions; fine-tune: top-level files, checkpoints of
# epochs 2-3 (the only ones packaged) and all H predictions; plus the lane's step logs.
pn=$1; fn=$2; ep=$3; lg=$4
E2=$(printf %02d "$ep"); E3=$(printf %03d "$ep")
pre=$(ls -d runs/${pn}_2* 2>/dev/null | sort | tail -1)
ft=$(ls -d runs/${fn}_2* 2>/dev/null | sort | tail -1)
if [ -n "$pre" ]; then
  find "$pre" -maxdepth 1 -type f
  ls "$pre/checkpoints/epoch$E3.pt" "$pre/oof/ema_epoch${E2}_pred.npy" "$pre/oof/groups.npy" 2>/dev/null
fi
if [ -n "$ft" ]; then
  find "$ft" -maxdepth 1 -type f
  ls "$ft"/checkpoints/epoch002.pt "$ft"/checkpoints/epoch003.pt "$ft"/oof/*.npy 2>/dev/null
fi
ls runs/$lg 2>/dev/null
exit 0
