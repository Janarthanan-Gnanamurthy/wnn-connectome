#!/usr/bin/env bash
# Instrument-swap checkpoint 2 chain (user go 2026-11-11: "resume with 4 workers but detached so it won't stop").
# 1) finish the a6 rebuild (4 CPU workers, resumes)  2) wait for SMOKE_OK (write_labels_swap smoke test passed)
# 3) teacher labels on swapped train (laptop GPU)  4) G1 check.  Log: chain.log (CHAIN_DONE at the end).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
PY=../venv/Scripts/python.exe
D=runs/iswap_g0_20261111
LOG=$D/chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
say "START build_a6 (4 workers)"
$PY -u iswap_build_a6.py 4 >> $D/build_a6.log 2>&1
if ! grep -q "^DONE" $D/build_a6.log; then say "BUILD FAILED (see build_a6.log)"; say "CHAIN_DONE"; exit 1; fi
say "build done: $(grep '^DONE' $D/build_a6.log | tail -1)"
for i in $(seq 1 90); do [ -f $D/SMOKE_OK ] && break; sleep 20; done
if [ ! -f $D/SMOKE_OK ]; then say "no SMOKE_OK after 30 min -> stop before the GPU step"; say "CHAIN_DONE"; exit 1; fi
say "START write_labels_swap --groups all (GPU)"
$PY -u write_labels_swap.py --groups all --resume >> $D/labels_swap.log 2>&1
rc=$?; say "write_labels_swap exit $rc"
if [ $rc -ne 0 ]; then say "CHAIN_DONE"; exit 1; fi
$PY -u iswap_g1_check.py 400 > $D/g1.log 2>&1
say "G1: $(grep -E '^G1 (PASS|FAIL)' $D/g1.log)"
say "CHAIN_DONE"
