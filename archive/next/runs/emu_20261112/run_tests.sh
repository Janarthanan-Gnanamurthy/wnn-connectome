#!/bin/bash
# Engine test suites on the new engine (forced AVX2 emulation, then default VNNI path); always restores engine3/gru_engine.c
cd /d/wnn_connectome_starterpack/next
export PATH=/c/msys64/ucrt64/bin:$PATH PYTHONWARNINGS=ignore
D=runs/emu_20261112
cp engine3/gru_engine.c $D/gru_engine.c.orig_backup
trap 'cp $D/gru_engine.c.orig_backup engine3/gru_engine.c; echo "== restored engine3/gru_engine.c (md5 $(md5sum engine3/gru_engine.c | cut -c1-8))"' EXIT
for mode in FORCEEMU DEFAULT; do
  if [ $mode = FORCEEMU ]; then { echo "#define I8_FORCE_EMU 1"; cat engine3/gru_engine_vpemu.c; } > engine3/gru_engine.c; else cp engine3/gru_engine_vpemu.c engine3/gru_engine.c; fi
  for t in test_blocks test_tile32_engine test_twospeed_engine; do
    echo "== [$(date +%H:%M:%S)] $mode $t"
    ../venv/Scripts/python.exe -u engine3/$t.py > $D/${t}_$mode.out 2>&1; rc=$?
    echo "   exit=$rc | $(grep -E 'ALL PASS|FAIL' $D/${t}_$mode.out | tail -2 | tr '\n' ' ')"
  done
done
echo "== ARCH compile checks (no VNNI targets -> I8_EMU layout 1; compile only)"
for a in haswell broadwell skylake skylake-avx512 znver2 znver3 cascadelake; do
  printf "   %-15s " $a
  gcc -O3 -march=$a -DWI8 -c engine3/gru_engine_vpemu.c -o "$TEMP/arch_$a.o" 2>&1 | head -3 && echo "compile ok"
done
echo "== TESTS_DONE"
