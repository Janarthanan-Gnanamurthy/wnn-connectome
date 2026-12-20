#!/usr/bin/env bash
# Target-distribution check of the truth-trained Siamese lanes at one epoch (pulls the held-out predictions from the pod).
#   bash siam_dist.sh <epoch>      -> table on stdout + runs/pod_awd_20261115/dist_siam_e<epoch>.png
# Compares: current best (soft labels, fine-tuned), dense truth-only L416m at the same epoch, SIT320, SIT448.
set -uo pipefail
EP=$(printf %02d "$1")
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_r3_41900
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -p 41900 root@cryptodata.go.ro"
N=/d/wnn_connectome_starterpack/next
P=/root/wnn_connectome_starterpack/next
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
cd "$N" || exit 1
args=("current best (soft, ft)=runs/ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy")
for spec in "dense truth L416m:DAWD_L416m_s42" "Siamese SIT320:DSIAMT_SIT320_s42" "Siamese SIT448:DSIAMT_SIT448_s42"; do
  label=${spec%%:*}; pre=${spec#*:}
  R=$($SSH "cd $P; ls -d runs/${pre}_2* 2>/dev/null | sort | tail -1" 2>/dev/null)
  [ -n "$R" ] || { echo "no run for $pre"; continue; }
  f=$R/oof/ema_epoch${EP}_pred.npy
  if [ ! -s "$f" ]; then
    mkdir -p "$R/oof"
    $SSH "cd $P; [ -f $f ] && tar cf - $f $R/oof/groups.npy" 2>/dev/null | tar xf - 2>/dev/null
  fi
  if [ -s "$f" ]; then
    lm=$(md5sum "$f" | cut -c1-32); pm=$($SSH "md5sum $P/$f" 2>/dev/null | cut -c1-32)
    [ "$lm" = "$pm" ] && args+=("$label e$1=$f") || echo "md5 mismatch $f (skipped)"
  else
    echo "$label: epoch $1 not available yet"
  fi
done
CUDA_VISIBLE_DEVICES=-1 PYTHONIOENCODING=utf-8 "$PY" -W ignore dist_check.py "${args[@]}" --png "runs/pod_awd_20261115/dist_siam_e$1.png"
