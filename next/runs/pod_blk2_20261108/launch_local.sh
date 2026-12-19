#!/usr/bin/env bash
# block round 2 local side (attempt 2, pod golden-comet-b0), args baked in: finisher, then int8 packaging.
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_blk2.sh golden-comet-b0 87.197.143.180 2030 "LGD2 RSI1"
bash post_blk2.sh
