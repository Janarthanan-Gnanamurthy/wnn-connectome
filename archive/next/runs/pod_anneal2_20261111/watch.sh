#!/usr/bin/env bash
# local watcher for round 2 (A5) on pod zesty-fox-cd; no pod removal (user's call)
TAGS="A5" exec bash /d/wnn_connectome_starterpack/next/pull_anneal2.sh 40050 45.13.107.249 C:/Users/janag/.ssh/known_hosts_lium_anneal_40050 /d/wnn_connectome_starterpack/next/runs/pod_anneal2_20261111 >> /d/wnn_connectome_starterpack/next/runs/pod_anneal2_20261111/watch.out 2>&1
