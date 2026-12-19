#!/usr/bin/env bash
# Bootstrap a fresh Lium pod (1x RTX 5090) for the Lattice Latch chain (pod_latch.sh). From Git bash on the laptop:
#   bash next/boot_latch.sh <ssh port> <host>
# 1. uploads lane B's init (the LV256 pretrain, epoch 7, ~20 MB) and checks its md5,
# 2. runs boot_lvy.sh with CHAIN=pod_latch.sh: dataset download (detached, ~13 min), pip installs, code upload, the two
#    label files (~1.7 GB, from the /mnt volume when it is attached and identical, else uploaded), launch, and the
#    local watcher script runs/pod_latch_<date>/watch.sh (pull_lvy.sh: pulls the run dirs when LVY_DONE appears).
# Then start the watcher detached from PowerShell (the path is printed at the end), or the auto-removing finisher:
#   bash next/finish_latch.sh <pod name>          (pull -> local report -> lium rm <pod name>)
set -uo pipefail
PORT=${1:?ssh port}; HOST=${2:?host}
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_latch_${PORT}
rm -f "$KH"
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
R=runs/D_LV256_s42_20261104_221148
cd "$N" || exit 1
[ -f "$R/checkpoints/epoch007.pt" ] || { echo "missing $N/$R/checkpoints/epoch007.pt"; exit 1; }
echo "== lane B init upload ($R)"
lm=$(md5sum "$R/checkpoints/epoch007.pt" | awk '{print $1}')
$SSH "mkdir -p $P/$R/checkpoints"
tar cf - "$R/checkpoints/epoch007.pt" "$R/config.json" "$R/split.json" | $SSH "tar xf - --no-same-owner -C $P"
pm=$($SSH "md5sum $P/$R/checkpoints/epoch007.pt" | awk '{print $1}')
[ "$lm" = "$pm" ] && echo "init uploaded, md5 ok" || { echo "INIT UPLOAD MISMATCH ($lm vs $pm)"; exit 1; }
RUN=pod_latch_$(date +%Y%m%d)
CHAIN=pod_latch.sh ARMS="LATCH" TAGS="LATCH" RUN=$RUN \
  DIRPAT="runs/smoke_D_LATCH_2* runs/smoke_ftLATCH_H_2* runs/D_LATCH_s42_2* runs/ftLATCH_H_2* runs/ftLATCHb_H_2*" \
  bash "$N/boot_lvy.sh" "$PORT" "$HOST" "0"
echo "watcher: $N/runs/$RUN/watch.sh   finisher (pull + report + remove pod): bash $N/finish_latch.sh <pod name>"
