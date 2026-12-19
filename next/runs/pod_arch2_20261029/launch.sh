#!/usr/bin/env bash
# round 4 launcher (args baked in: Start-Process splits quoted argument strings)
D=/d/wnn_connectome_starterpack/next/runs/pod_arch2_20261029
bash /d/wnn_connectome_starterpack/next/boot_arch.sh 40099 172.12.68.81 "tfm tfmev tfmevsp" "0" pod_arch2.sh > "$D/boot.out" 2>&1
bash /d/wnn_connectome_starterpack/next/finish_arch2.sh 40099 172.12.68.81 /c/Users/janag/.ssh/known_hosts_lium_arch_40099 "$D" golden-orbit-c0 "tfm tfmev tfmevsp" > "$D/finish.out" 2>&1
