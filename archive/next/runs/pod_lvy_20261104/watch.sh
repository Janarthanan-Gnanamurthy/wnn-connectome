#!/usr/bin/env bash
# local watcher for this pod (written by boot_lvy.sh); start detached from PowerShell:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList "/d/wnn_connectome_starterpack/next/runs/pod_lvy_20261104/watch.sh"
exec bash /d/wnn_connectome_starterpack/next/pull_lvy.sh 40050 45.13.107.249 /c/Users/janag/.ssh/known_hosts_lium_lvy_40050 /d/wnn_connectome_starterpack/next/runs/pod_lvy_20261104 >> /d/wnn_connectome_starterpack/next/runs/pod_lvy_20261104/watch.out 2>&1
