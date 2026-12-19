#!/usr/bin/env bash
# ROUND 9 (2026-11-12, user: "stop P7525 and run the gentler fine-tunes"): P75 (per-target routed truth, t0 0.75 / t1 soft)
# is the best pretrain (H e7 0.67749 vs LB-best 0.67662) but the LB-best fine-tune (lr 1e-4) erased the lead (ft e2 non-fine
# -0.0025, coarse -0.0046, faster post-peak drop) -> the truth-calibrated head over-fits the R fine-tune. Gentler fine-tunes
# from the same P75 epoch-7 checkpoint: lr 5e-5 and 3e-5, otherwise the LB-best fine-tune (6-epoch schedule), stop after 4.
# Log: runs/r9_chain.log (R9_START, FT_<tag>_DONE, results zip md5, R9_DONE); step logs runs/labg_ft_<tag>_try1.log;
# results runs/labg_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r9_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
D=$(ls -d runs/DPT_P75_s42_2* | sort | tail -1)
say "R9_START gentle fine-tunes of $D/checkpoints/epoch007.pt: lr 5e-5 + 3e-5"
pids=()
for spec in lr5e5:5e-5 lr3e5:3e-5; do
  tag=${spec%%:*}; lr=${spec##*:}
  ( python3 -u ft_valid.py --init "$D/checkpoints/epoch007.pt" --fold H --lr "$lr" --epochs 6 --stop-after 4 \
      --name "ftDPT_P75_${tag}_H" --no-export --base-cache none > runs/labg_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED" ) &
  pids+=($!); sleep 15
done
for p in "${pids[@]}"; do wait "$p"; done
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
zp = Path("runs/labg_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("lr5e5", "lr3e5"):
        for r in sorted(glob.glob(f"runs/ftDPT_P75_{tag}_H_2*"))[-1:]:
            r = Path(r)
            for p in r.rglob("*"):
                if p.is_file():
                    z.write(p, f"runs/{r.name}/{p.relative_to(r).as_posix()}")
    for p in sorted(glob.glob("runs/labg_*.log")) + ["runs/r9_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labg_results.zip ] && say "runs/labg_results.zip $(md5sum runs/labg_results.zip | cut -c1-32) $(stat -c %s runs/labg_results.zip)"
say "R9_DONE"
