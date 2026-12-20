#!/usr/bin/env bash
# Live logs of pod gentle-hawk-18 (2026-11-15, truth-only + AWD long truth-only lanes L416m / L416s (28 epochs) and L448m (24 epochs)).
# Run in its own window:  "C:\Program Files\Git\bin\bash.exe" /d/wnn_connectome_starterpack/next/runs/pod_awd_20261115/live_logs.sh
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_r3_41900
echo "== live logs: pod gentle-hawk-18 -- soft labels, 7 epochs: SIA320 (Siamese) / SIC320 (Siamese + correlation-first loss) / DC320 (standard + correlation-first loss). Ctrl+C stops the view only =="
while true; do
  ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=20 -p 41900 root@cryptodata.go.ro 'cd /root/wnn_connectome_starterpack/next/runs && tail -n 3 -F siams_chain.log dc_chain.log laba_pre_SIA320_try1.log laba_pre_SIC320_try1.log laba_pre_DC320_try1.log laba_ft_SIA320_try1.log laba_ft_SIC320_try1.log laba_ft_DC320_try1.log 2>/dev/null'
  echo "== connection lost, reconnecting in 10 s =="; sleep 10
done
