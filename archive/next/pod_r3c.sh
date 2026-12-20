#!/usr/bin/env bash
# ROUND 3c (2026-11-12): HL pretrain + SQUARED-ERROR fine-tune. The HL-CE fine-tune on hard true targets dropped H
# (H90 e7 0.67511 -> ft e1 0.66512; H90a75 0.67623 -> 0.67001) where the LB-best's MSE fine-tune gains at once. So
# fine-tune the HL checkpoints with ft_valid --hl-weight 0 (squared error + Pearson on the HL output mean), otherwise the
# LB-best fine-tune (lr 1e-4, 6-epoch schedule, stop after 3). Both lanes in parallel, beside the other chains.
# Log: runs/r3c_chain.log (R3C_START, FT_<tag>_DONE, results zip md5, R3C_DONE); results runs/labhl_mse_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r3c_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "R3C_START (HL pretrain + squared-error fine-tune)"
pids=()
for tag in H90 H90a75; do
  d=$(latest HL_${tag}_s42)
  ( python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --hl-weight 0 \
      --name ftHLmse_${tag}_H --no-export --base-cache none > runs/labhl_ftmse_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED" ) &
  pids+=($!); sleep 20
done
for p in "${pids[@]}"; do wait "$p"; done
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
zp = Path("runs/labhl_mse_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for pat in ("runs/ftHLmse_H90_H_2*", "runs/ftHLmse_H90a75_H_2*"):
        for r in sorted(glob.glob(pat))[-1:]:
            r = Path(r)
            for p in r.rglob("*"):
                if p.is_file():
                    z.write(p, f"runs/{r.name}/{p.relative_to(r).as_posix()}")
    for p in sorted(glob.glob("runs/labhl_ftmse_*_try*.log")) + ["runs/r3c_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labhl_mse_results.zip ] && say "runs/labhl_mse_results.zip $(md5sum runs/labhl_mse_results.zip | cut -c1-32) $(stat -c %s runs/labhl_mse_results.zip)"
say "R3C_DONE"
