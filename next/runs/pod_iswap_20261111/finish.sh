#!/usr/bin/env bash
# Removes pod gentle-raven-a4 once watch.sh has pulled both kept lanes (user 2026-11-11: "yes remove the pod once
# results are pulled"). Keeps the pod if a lane was not pulled. Log: finish.log (POD_REMOVED / POD_KEPT, FINISH_DONE).
cd /d/wnn_connectome_starterpack/next/runs/pod_iswap_20261111 || exit 1
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
say() { echo "[$(date +%F' '%T)] $*" >> finish.log; }
say "FINISH_START (waiting for PULL_DONE)"
until grep -q PULL_DONE pull.log 2>/dev/null; do sleep 60; done
if grep -q -E "PULLED_S320( |$)" pull.log && grep -q -E "PULLED_S416( |$)" pull.log; then
  if PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm gentle-raven-a4 -y >> finish.log 2>&1; then say "POD_REMOVED"
  else say "POD_KEPT (lium rm failed -- remove it by hand)"; fi
else
  say "POD_KEPT: S320 / S416 not both pulled (see pull.log)"
fi
say "FINISH_DONE"
