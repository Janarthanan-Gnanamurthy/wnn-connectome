#!/bin/bash
# Engine emulation checks: (1) bit-identity VNNI vs forced AVX2 emulation on 16 H seqs, (2) pinned per-row timing.
cd /d/wnn_connectome_starterpack/next
export PATH=/c/msys64/ucrt64/bin:$PATH SOLUTION_VERBOSE=1 PYTHONWARNINGS=ignore
D=runs/emu_20261112
echo "== [$(date +%H:%M:%S)] CMP start"
../venv/Scripts/python.exe -u research/review_20261110/fast_engine/cmp_engines.py $D/u_solc_ENS2_BT320_HS2_e3q8q4wrg_vp $D/u_pair_vpemu_FORCEEMU 16 2>&1
echo "== [$(date +%H:%M:%S)] TIMING start"
../venv/Scripts/python.exe -u time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.5 ready_zips/solc_ENS2_BT320_HS2_e3q8q4wrg_vp.zip $D/pair_vpemu_FORCEEMU.zip runs/ens2_hs2_20261111/layout0/pair_vp_L0.zip 2>&1
echo "== [$(date +%H:%M:%S)] CHECKS_DONE"
