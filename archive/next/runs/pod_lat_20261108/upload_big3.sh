#!/usr/bin/env bash
# when the local gen-2 causal labels are written: upload them (+ sidecars), md5-check, then touch labels/trainBig3.READY on the pod.
cd /d/wnn_connectome_starterpack/next || exit 1
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=C:/Users/janag/.ssh/known_hosts_lium_lat_35099 -o ConnectTimeout=30 -p 35099 root@82.67.147.193)
P=/root/wnn_connectome_starterpack/next
LOG=runs/pod_lat_20261108/upload_big3.log
until grep -q "^exit " runs/write_trainBig3.log 2>/dev/null; do sleep 20; done
grep -q "^exit 0" runs/write_trainBig3.log || { echo "[$(date +%T)] label job failed: $(tail -2 runs/write_trainBig3.log)" >> $LOG; exit 1; }
for try in 1 2 3; do
  tar cf - labels/trainBig3_causal_mean.json labels/trainBig3_done.npy labels/trainBig3_manifest.json | "${SSH[@]}" "tar xf - --no-same-owner -C $P"
  "${SSH[@]}" "cat > $P/labels/trainBig3_causal_mean.npy" < labels/trainBig3_causal_mean.npy
  r=$("${SSH[@]}" "md5sum $P/labels/trainBig3_causal_mean.npy" | cut -c1-32); l=$(md5sum labels/trainBig3_causal_mean.npy | cut -c1-32)
  if [ -n "$r" ] && [ "$r" = "$l" ]; then "${SSH[@]}" "touch $P/labels/trainBig3.READY"; echo "[$(date +%T)] uploaded, md5 $l, READY" >> $LOG; exit 0; fi
  echo "[$(date +%T)] try $try md5 mismatch ($r vs $l)" >> $LOG
done
echo "[$(date +%T)] UPLOAD FAILED" >> $LOG
