#!/usr/bin/env bash
# ROUND 4c: the vanilla control TFM2 OOM'd at epoch 4 (three lanes on one 31 GB GPU). Wait until both event pretrains
# have ended (their fine-tunes are small), then RESUME TFM2 from its epoch-4 checkpoint (same schedule, epochs 5-10 in a
# new TFM2_<ts> run dir) and run its two fine-tunes. pod_arch2b.sh then writes ARCH2_ALL_DONE.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next
PY=python3
export PYTHONIOENCODING=utf-8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=runs/arch2_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
LAB="--labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0"
PRE="--no-include-valid --batch 64 --lr 3e-4 --warmup-frac 0.10 --wd 0.1 --epochs 10 --seed 42 --no-export --base-cache none"
FT="--fold H --epochs 4 --batch 32 --no-export --base-cache none"
TFM="--ar-dim 256 --ar-layers 4 --ar-heads 4 --ar-head-dim 64 --ar-window 128 --ar-ff 512"
RES=$(ls runs/TFM2_2*/checkpoints/epoch004.pt | sort | tail -1)
[ -f "$RES" ] || { say "ARCH2C_FAILED: no TFM2 epoch004 checkpoint"; exit 1; }
gpu_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
say "ROUND 4c: will resume TFM2 from $RES once GPU memory frees (event pretrains done; now $(gpu_used) MiB used)"
until [ "$(gpu_used)" -lt 20000 ]; do sleep 60; done                       # the event fine-tunes (~4 GB each) leave room
say "GPU used $(gpu_used) MiB -> resuming TFM2"
say "START TFM2 (resume epochs 5-10) gpu0"
CUDA_VISIBLE_DEVICES=0 $PY -B train_distill_arch.py --arch tfm --name TFM2 --resume "$RES" $PRE $LAB $TFM > runs/pod_TFM2_resume.log 2>&1
rc=$?
say "END TFM2 exit=$rc (resumed)"
RUN=$(ls -d runs/TFM2_2* | sort | tail -1)
[ -d /mnt/connectome ] && cp -ru "$RUN" /mnt/connectome/runs/ 2>/dev/null && say "copied TFM2 (resumed) to volume"
[ $rc -eq 0 ] || exit $rc
CK=$(ls "$RUN"/checkpoints/epoch0*.pt | sort | tail -1)
for lr in 3e-5 5e-5; do
  N="ftTFM2_lr${lr}_H"
  say "START $N gpu0 (init $CK)"
  CUDA_VISIBLE_DEVICES=0 $PY -B ft_valid_arch.py --init "$CK" --name "$N" --lr $lr $FT > "runs/pod_$N.log" 2>&1
  say "END $N exit=$?"
  [ -d /mnt/connectome ] && cp -ru "$(ls -d runs/${N}_2* | sort | tail -1)" /mnt/connectome/runs/ 2>/dev/null
done
say "ROUND 4c done"
