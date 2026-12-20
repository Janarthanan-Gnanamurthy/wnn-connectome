#!/usr/bin/env bash
# user 2026-11-12: "after epoch 5 stop the 0.5 run and then run next beta" -- chain.sh then starts beta 0.8 by itself.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
R=$(ls -d runs/ftSAT_b05_H_2* | tail -1)
until grep -q "epoch 5 eval" "$R/log.txt" 2>/dev/null && [ -f "$R/checkpoints/epoch005.pt" ]; do sleep 10; done
s1=0; s2=1; while [ "$s1" != "$s2" ]; do s1=$(stat -c %s "$R/checkpoints/epoch005.pt"); sleep 8; s2=$(stat -c %s "$R/checkpoints/epoch005.pt"); done
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'ftSAT_b05_H' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force }"
echo "[$(date +%F' '%T)] STOPPED ftSAT_b05_H after epoch 5 (user request; epoch005.pt $(stat -c %s "$R/checkpoints/epoch005.pt") bytes); the chain continues with beta 0.8" >> $L
