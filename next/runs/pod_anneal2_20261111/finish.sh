#!/usr/bin/env bash
# Removes pod zesty-fox-cd once round 2 (A5) is pulled (user 2026-11-12: "remove the pod after pulling the results and
# models"). Requires: round-1 PULLED_A1d, round-2 PULLED_A5, A5 pretrain epoch007 + ft run dirs and allvalid_anneal2 on disk.
cd /d/wnn_connectome_starterpack/next/runs/pod_anneal2_20261111 || exit 1
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
R=/d/wnn_connectome_starterpack/next/runs
say() { echo "[$(date +%F' '%T)] $*" >> finish.log; }
say "FINISH_START (waiting for round-2 PULL_DONE)"
until grep -q PULL_DONE pull.log 2>/dev/null; do sleep 60; done
ok=1
grep -q PULLED_A1d $R/pod_anneal_20261111/pull.log || { say "missing: round-1 A1d pull"; ok=0; }
grep -q -E "PULLED_A5( |$)" pull.log || { say "missing: PULLED_A5"; ok=0; }
ls $R/ANN_A5_s42_2*/checkpoints/epoch007.pt > /dev/null 2>&1 || { say "missing: A5 epoch007.pt"; ok=0; }
ls -d $R/ftANN_A5_H_2* > /dev/null 2>&1 || { say "missing: A5 fine-tune run"; ok=0; }
ls podlogs/runs/allvalid_anneal2/results.json > /dev/null 2>&1 || { say "missing: allvalid_anneal2 results"; ok=0; }
if [ $ok -eq 1 ]; then
  if PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm zesty-fox-cd -y >> finish.log 2>&1; then say "POD_REMOVED zesty-fox-cd"
  else say "POD_KEPT (lium rm failed -- remove it by hand)"; fi
else
  say "POD_KEPT: something was not pulled (see above)"
fi
say "FINISH_DONE"
