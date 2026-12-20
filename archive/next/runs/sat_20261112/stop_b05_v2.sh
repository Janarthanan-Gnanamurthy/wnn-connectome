#!/usr/bin/env bash
# user 2026-11-12: stop the beta-0.5 run after epoch 5 -- "don't stop it if its score increases!"
# -> after epoch 5's H score: stop only if e5 <= e4; if e5 > e4 keep it running (it ends after epoch 6 by itself).
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
R=$(ls -d runs/ftSAT_b05_H_2* | tail -1)
until grep -q "epoch 5 eval" "$R/log.txt" 2>/dev/null && [ -f "$R/checkpoints/epoch005.pt" ]; do sleep 10; done
s1=0; s2=1; while [ "$s1" != "$s2" ]; do s1=$(stat -c %s "$R/checkpoints/epoch005.pt"); sleep 8; s2=$(stat -c %s "$R/checkpoints/epoch005.pt"); done
e4=$(grep "epoch 4 eval" "$R/log.txt" | sed -E 's/.*WP ([0-9.]+).*/\1/')
e5=$(grep "epoch 5 eval" "$R/log.txt" | sed -E 's/.*WP ([0-9.]+).*/\1/')
if awk -v a="$e5" -v b="$e4" 'BEGIN{exit !(a > b)}'; then
  echo "[$(date +%F' '%T)] KEPT ftSAT_b05_H running: epoch 5 WP $e5 > epoch 4 WP $e4 (user rule); it ends after epoch 6" >> $L
else
  powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'ftSAT_b05_H' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
  echo "[$(date +%F' '%T)] STOPPED ftSAT_b05_H after epoch 5: WP $e5 <= epoch 4 WP $e4 (user rule); the chain continues with beta 0.8" >> $L
fi
