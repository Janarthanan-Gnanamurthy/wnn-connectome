#!/usr/bin/env bash
# step 1b local side, args baked in (PowerShell Start-Process splits quoted args): finisher, then post-processing.
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_bigt.sh lunar-wolf-04 82.67.147.193 40099 "L4H256 L3H320"
bash post_bigt.sh
