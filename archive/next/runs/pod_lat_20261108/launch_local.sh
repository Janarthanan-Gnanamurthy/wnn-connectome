#!/usr/bin/env bash
# round-3 local side, args baked in: finisher, then post-processing.
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_lat.sh golden-matrix-6f 82.67.147.193 35099
bash post_lat.sh
