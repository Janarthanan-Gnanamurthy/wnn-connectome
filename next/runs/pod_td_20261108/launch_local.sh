#!/usr/bin/env bash
# TD round local side, args baked in: finisher, then int8 packaging.
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_td.sh zesty-orbit-db 82.67.147.193 50099 "TD97 TDMIX"
bash post_td.sh
