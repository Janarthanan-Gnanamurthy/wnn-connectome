#!/usr/bin/env bash
# local watcher for this pod (written by boot_r3.sh)
WAIT_MARKERS="R4_DONE R5_DONE R6_DONE R7_DONE R7B_DONE R8_DONE R9_DONE" EXTRA_ZIPS="labhl_mse_results.zip labm_results.zip labp_results.zip labg_results.zip" REMOVE_POD="cosmic-wolf-f5" exec bash /d/wnn_connectome_starterpack/next/pull_r3.sh 40500 cryptodata.go.ro /c/Users/janag/.ssh/known_hosts_lium_r3_40500 /d/wnn_connectome_starterpack/next/runs/pod_r3_20261112 >> /d/wnn_connectome_starterpack/next/runs/pod_r3_20261112/watch.out 2>&1
