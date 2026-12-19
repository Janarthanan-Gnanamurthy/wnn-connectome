#!/usr/bin/env bash
# user 2026-11-12: "stop beta 0.8 if epoch 4 drops too" -> from epoch 4 on, stop at the first epoch whose H WP is below
# the previous epoch's (after its checkpoint is written); if no epoch drops it ends after epoch 6 by itself.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
until R=$(ls -d runs/ftSAT_b08_H_2* 2>/dev/null | tail -1) && [ -n "$R" ]; do sleep 10; done
wp() { grep "epoch $1 eval" "$R/log.txt" | sed -E 's/.*WP ([0-9.]+).*/\1/'; }
for k in 4 5 6; do
  until grep -q "epoch $k eval" "$R/log.txt" 2>/dev/null && [ -f "$R/checkpoints/epoch00$k.pt" ]; do
    grep -q -E "FAILED ftSAT_b08_H|DONE ftSAT_b08_H|SAT_DONE" $L && exit 0; sleep 10; done
  s1=0; s2=1; while [ "$s1" != "$s2" ]; do s1=$(stat -c %s "$R/checkpoints/epoch00$k.pt"); sleep 8; s2=$(stat -c %s "$R/checkpoints/epoch00$k.pt"); done
  a=$(wp $k); b=$(wp $((k - 1)))
  if awk -v a="$a" -v b="$b" 'BEGIN{exit !(a < b)}'; then
    powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'ftSAT_b08_H' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
    echo "[$(date +%F' '%T)] STOPPED ftSAT_b08_H after epoch $k: WP $a < epoch $((k - 1)) WP $b (user rule)" >> $L
    exit 0
  fi
  echo "[$(date +%F' '%T)] KEPT ftSAT_b08_H: epoch $k WP $a >= epoch $((k - 1)) WP $b" >> $L
done
