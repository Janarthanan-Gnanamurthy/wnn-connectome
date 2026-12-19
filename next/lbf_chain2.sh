#!/usr/bin/env bash
# LBF test 2: the lattice hold head on the D1 distilled train-only base (H 0.6723; its hard-label scored-row
# fine-tune ftD1_H_hard = H 0.67671). Same two stages as lbf_chain1.sh. Waits for lbf_chain1 to finish (one LBF
# process at a time next to the overnight lanes: commit charge). Writes only runs/LBF2*_<ts>/ and runs/lbf_chain2.log.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
LOG=runs/lbf_chain2.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
say "waiting for CHAIN1_DONE"
until grep -q CHAIN1_DONE runs/lbf_chain1.log 2>/dev/null; do sleep 30; done
D1=runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt
say "START LBF2_frozen"
"$PY" -B train_lbf.py --name LBF2_frozen_D1 --split H --init "$D1" --frozen --mode hold --epochs 2 --head-lr 2e-3 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf2_frozen.log 2>&1
say "END LBF2_frozen exit=$?"
CK=$(ls -d runs/LBF2_frozen_D1_2* | sort | tail -1)/checkpoints/epoch002.pt
[ -f "$CK" ] || { say "no stage-1 checkpoint"; exit 1; }
say "START LBF2_ft (init $CK)"
"$PY" -B train_lbf.py --name LBF2_ft_D1 --split H --init-head "$CK" --mode hold --epochs 6 --lr 1e-4 --head-lr 5e-4 \
    --lambda-ce 0.1 --sigma 0.75 > runs/lbf2_ft.log 2>&1
say "END LBF2_ft exit=$?"
say "CHAIN2_DONE"
