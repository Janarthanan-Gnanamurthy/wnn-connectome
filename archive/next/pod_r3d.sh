#!/usr/bin/env bash
# ROUND 3d (2026-11-12): the 10-epoch lane (pod_r3b.sh) gets the SQUARED-ERROR fine-tune (ft_valid --hl-weight 0) instead
# of the HL-CE one (which dropped H by 0.006-0.010 on the 7-epoch lanes). Waits for r3b's PRE_DONE, runs the LB-best
# fine-tune with --hl-weight 0 from epoch010.pt; a companion killer (/root/kill_ce10.sh) stops r3b's own HL-CE fine-tune.
# Log: runs/r3d_chain.log (R3D_START, FT_DONE, results zip md5, R3D_DONE); results runs/labhl_e10mse_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r3d_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
say "R3D_START (waiting for the 10-epoch pretrain)"
until grep -q -E "PRE_DONE|PRE_FAILED" runs/r3b_chain.log 2>/dev/null; do sleep 20; done
if grep -q PRE_FAILED runs/r3b_chain.log; then say "pretrain failed - nothing to fine-tune"; say "R3D_DONE"; exit 1; fi
d=$(ls -d runs/HL_H90a75e10_s42_2* | sort | tail -1)
python3 -u ft_valid.py --init "$d/checkpoints/epoch010.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --hl-weight 0 \
  --name ftHLmse_H90a75e10_H --no-export --base-cache none > runs/labhl_ftmse_H90a75e10_try1.log 2>&1 && say "FT_DONE" || say "FT_FAILED"
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
zp = Path("runs/labhl_e10mse_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for r in sorted(glob.glob("runs/ftHLmse_H90a75e10_H_2*"))[-1:]:
        r = Path(r)
        for p in r.rglob("*"):
            if p.is_file():
                z.write(p, f"runs/{r.name}/{p.relative_to(r).as_posix()}")
    for p in sorted(glob.glob("runs/labhl_ftmse_H90a75e10_try*.log")) + ["runs/r3d_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labhl_e10mse_results.zip ] && say "runs/labhl_e10mse_results.zip $(md5sum runs/labhl_e10mse_results.zip | cut -c1-32) $(stat -c %s runs/labhl_e10mse_results.zip)"
say "R3D_DONE"
