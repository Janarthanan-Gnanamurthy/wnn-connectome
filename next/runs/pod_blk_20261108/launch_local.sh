#!/usr/bin/env bash
# new-block round local side, args baked in: finisher, then int8 packaging.
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_blk.sh brave-comet-9f 79.116.20.134 40043 "RS384 LG384"
bash post_blk.sh
