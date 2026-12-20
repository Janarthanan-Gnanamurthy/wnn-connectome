#!/usr/bin/env bash
D=/d/wnn_connectome_starterpack/next/runs/pod_arch2_20261029
DONE_MARK=ARCH2_ALL_DONE bash /d/wnn_connectome_starterpack/next/finish_arch2.sh 40099 172.12.68.81 /c/Users/janag/.ssh/known_hosts_lium_arch_40099 "$D" golden-orbit-c0 "tfm tfmev tfmevsp" > "$D/finish3.out" 2>&1
