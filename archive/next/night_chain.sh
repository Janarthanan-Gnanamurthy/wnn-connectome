#!/usr/bin/env bash
# Overnight chain 2026-11-10 (user: "work on everything you can, the laptop is plugged in"). Laptop RTX 4060, ONE GPU job
# at a time, nothing uploaded, every run in a new runs/ dir.
#   0. wait for the all-valid pretrain evaluation (eval_all_valid.py, detached) to write ALLVALID_DONE
#   1. pinned timing of the u8x int8 engine zip vs the LB-best zip (CPU quiet)             -> runs/night_20261110/timing_u8x.txt
#   2. int4/int5/int6 post-training weight quantisation probe on H (int4_probe.py)          -> runs/int4_probe_20261110.json
#   3. crop-augmentation smoke (2 batches)                                                   -> runs/smoke_crop_*
#   4. ftU1    : LB-best ft recipe with u = 1.0 (uniform valid rows; never run in a full ft) -> runs/ftU1_L3H320_H_*  (e1-3)
#   5. ftCROP8k: LB-best ft recipe + random crop starts U{0..8000}, 6 epochs                 -> runs/ftCROP8k_L3H320_H_*
#   6. ftCTRL6 : LB-best ft recipe, 6 epochs, same hardware (control for 5)                  -> runs/ftCTRL6_L3H320_H_*
#   7. night_report.py (non-fine H vs the pod LB-best ft and vs CTRL6)                      -> runs/night_20261110/REPORT.txt
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/night_20261110; mkdir -p "$L"
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 PATH="/c/msys64/ucrt64/bin:$PATH"
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
evals() { grep -E 'epoch [0-9]+ eval' "$1" | sed -E 's/.*epoch ([0-9]+) eval[^:]*: WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' '; }
INIT=runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt
U8ZIP=ready_zips/solc_BT_L3H320_ft2_e3u8.zip
FT=(ft_valid.py --init "$INIT" --fold H --lr 1e-4 --no-export --base-cache none)
say "night chain start (pid $$)"
until grep -q ALLVALID_DONE runs/allvalid_20261110/log.txt 2>/dev/null; do sleep 30; done
say "all-valid eval done: $(grep -c '^|' runs/allvalid_20261110/REPORT.md 2>/dev/null) table rows"
sleep 20
say "timing start"
"$PY" -B time_zips.py ready_zips/solc_BT_L3H320_ft2_e3i8.zip 42.5 "$U8ZIP" > "$L/timing_u8x.txt" 2>&1
say "timing rc=$? :: $(grep -E 'us/row' "$L/timing_u8x.txt" | tail -2 | tr -s ' ' | tr '\n' ' ')"
say "int4 probe start"
"$PY" -B int4_probe.py --out runs/int4_probe_20261110.json > "$L/int4_probe.out" 2>&1
say "int4 probe rc=$? :: $(grep -E '^(int|fp32)' "$L/int4_probe.out" | awk '{print $1,$2,$4,$6}' | tr '\n' ';')"
say "crop smoke start"
"$PY" -B "${FT[@]}" --epochs 1 --max-batches 2 --crop-max 8000 --name smoke_crop_L3H320 > "$L/smoke_crop.out" 2>&1
rc=$?; say "crop smoke rc=$rc :: $(grep -E 'random-crop|epoch 1 eval' "$L/smoke_crop.out" | tail -2 | tr '\n' ' ')"
CROP_OK=$([ $rc -eq 0 ] && echo 1 || echo 0)
say "U1 start"
"$PY" -B "${FT[@]}" --epochs 6 --stop-after 3 --u 1.0 --name ftU1_L3H320_H > "$L/U1.out" 2>&1
say "U1 rc=$? :: $(evals "$L/U1.out")"
if [ "$CROP_OK" = 1 ]; then
  say "CROP8k start"
  "$PY" -B "${FT[@]}" --epochs 6 --crop-max 8000 --name ftCROP8k_L3H320_H > "$L/CROP8k.out" 2>&1
  say "CROP8k rc=$? :: $(evals "$L/CROP8k.out")"
else
  say "CROP8k skipped (smoke failed)"
fi
say "CTRL6 start"
"$PY" -B "${FT[@]}" --epochs 6 --name ftCTRL6_L3H320_H > "$L/CTRL6.out" 2>&1
say "CTRL6 rc=$? :: $(evals "$L/CTRL6.out")"
CUDA_VISIBLE_DEVICES=-1 "$PY" -B night_report.py > "$L/REPORT.txt" 2>&1
say "report rc=$?"
say "NIGHT_DONE"
