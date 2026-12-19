#!/usr/bin/env bash
# Class-weighted fine-tune (user approved 2026-11-09: "yes run the class-weighted fine-tune"). Laptop RTX 4060, one job at
# a time. LB-best recipe exactly (3x320 pretrain DBT_L3H320 e7 -> ft_valid --fold H --lr 1e-4, 6-epoch cosine schedule)
# with per-tick-class row-weight multipliers [fine, u.241, u.469, coarse]; stopped after epoch 3 (--stop-after 3).
#   CTRL 1,1,1,1 (laptop control) | CWA 0.5,1,1,1 | CWB 0.5,1,1,2
# Then cw_report.py (non-fine H vs control and vs the LB-best) -> runs/cw_20261109/REPORT.txt. Nothing is uploaded.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/cw_20261109; mkdir -p "$L"
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
INIT=runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt
say "chain start"
for spec in CTRL:1,1,1,1 CWA:0.5,1,1,1 CWB:0.5,1,1,2; do
  tag=${spec%%:*}; w=${spec#*:}
  extra=(); [ "$tag" != CTRL ] && extra=(--class-weights "$w")
  say "start $tag (class weights $w)"
  "$PY" -B ft_valid.py --init "$INIT" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "ftCW_${tag}_H" \
      --no-export --base-cache none "${extra[@]}" > "$L/${tag}.out" 2>&1
  rc=$?
  say "end $tag rc=$rc: $(grep -E 'epoch [0-9] eval' "$L/${tag}.out" | sed 's/.*epoch \([0-9]\) eval[^:]*: WP \([0-9.]*\).*/e\1 \2/' | tr '\n' ' ')"
done
CUDA_VISIBLE_DEVICES=-1 "$PY" -B cw_report.py > "$L/REPORT.txt" 2>&1
say "report rc=$?"
say "CW_DONE"
