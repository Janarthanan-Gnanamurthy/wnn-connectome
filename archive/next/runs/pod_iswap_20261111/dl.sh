#!/usr/bin/env bash
# dataset download on the pod (resumable, IPv4, HTTP/1.1; size-checked) -> /root/dl.log DL_DONE / DL_FAILED
cd /root
if [ -f /root/wnn_connectome_starterpack/datasets/valid.parquet ]; then echo "[$(date +%T)] DL_DONE (present)" >> /root/dl.log; exit 0; fi
echo "[$(date +%T)] DL_START" >> /root/dl.log
for try in 1 2 3 4 5 6; do
  curl -4 --http1.1 -sSL --retry 5 -C - -o /root/ds.tar.gz https://files.wundernn.io/wnn_connectome_starterpack.tar.gz >> /root/dl.log 2>&1
  [ "$(stat -c %s /root/ds.tar.gz 2>/dev/null)" = 33737976954 ] && break
  echo "[$(date +%T)] partial $(stat -c %s /root/ds.tar.gz 2>/dev/null) bytes, retry $try" >> /root/dl.log; sleep 10
done
echo "[$(date +%T)] download finished, extracting" >> /root/dl.log
tar -xzf /root/ds.tar.gz --no-same-owner 2>> /root/dl.log
ok=1
for spec in datasets/train.parquet:29240219011 datasets/valid.parquet:5615509128 datasets/valid_mask.parquet:91972846; do
  f=${spec%%:*}; want=${spec##*:}
  [ "$(stat -c %s /root/wnn_connectome_starterpack/$f 2>/dev/null)" = "$want" ] || ok=0
done
if [ $ok -eq 1 ]; then rm -f /root/ds.tar.gz; echo "[$(date +%T)] DL_DONE" >> /root/dl.log; else echo "[$(date +%T)] DL_FAILED (size check)" >> /root/dl.log; fi
