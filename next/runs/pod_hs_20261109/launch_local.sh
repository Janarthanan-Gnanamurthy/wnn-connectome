#!/usr/bin/env bash
# Hold & Strike local side, args baked in: finisher only (no C-engine packaging for the two-speed model yet).
cd /d/wnn_connectome_starterpack/next || exit 1
bash finish_hs.sh gentle-comet-2e 90.95.14.255 40062 "HS1 HS2"
