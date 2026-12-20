#!/usr/bin/env bash
# ROUND 3b (2026-11-12, user: "launch the 10 epoch lane now"): H90a75e10 = HL-Gauss, target 0.75*true + 0.25*soft, the
# H90a75 recipe with a 10-epoch cosine (instead of 7), then the LB-best fine-tune (stop after 3) + the self-target
# fine-tune (beta 0.8, stop after 4). Runs beside pod_r3.sh on the same GPU.
# Log: runs/r3b_chain.log (R3B_START, PRE_DONE, FT_DONE, FTSAT_DONE, results zip md5, R3B_DONE);
# step logs runs/labhl_{pre,ft,ftsat}_H90a75e10_try1.log (picked up by the live feed); results runs/labhl_e10_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r3b_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --no-export --base-cache none --hidden 320 --layers 3
        --hl-bins 90 --hl-vmin -2.25 --hl-vmax 2.25 --hl-sigma 0.75 --hl-weight 1.0 --alpha 0.75 --batch 64 --epochs 10)
say "R3B_START H90a75e10 (HL, 75% true + 25% soft, 10-epoch cosine)"
if python3 -u train_distill.py --name HL_H90a75e10_s42 "${COMMON[@]}" > runs/labhl_pre_H90a75e10_try1.log 2>&1; then
  d=$(latest HL_H90a75e10_s42)
  say "PRE_DONE $d"
  python3 -u ft_valid.py --init "$d/checkpoints/epoch010.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
    --name ftHL_H90a75e10_H --no-export --base-cache none > runs/labhl_ft_H90a75e10_try1.log 2>&1 && say "FT_DONE" || say "FT_FAILED"
  python3 -u ft_valid.py --init "$d/checkpoints/epoch010.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 4 \
    --name ftHLsat_H90a75e10_H --no-export --base-cache none --self-beta 0.8 --self-warm 1 --self-ramp 1 \
    > runs/labhl_ftsat_H90a75e10_try1.log 2>&1 && say "FTSAT_DONE" || say "FTSAT_FAILED"
else
  say "PRE_FAILED (runs/labhl_pre_H90a75e10_try1.log)"
fi
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep_pre = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labhl_e10_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for pat in ("runs/HL_H90a75e10_s42_2*", "runs/ftHL_H90a75e10_H_2*", "runs/ftHLsat_H90a75e10_H_2*"):
        for r in sorted(glob.glob(pat))[-1:]:
            r = Path(r)
            for p in r.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(r)
                if r.name.startswith("HL_") and not (str(rel) in keep_pre or rel.name in ("epoch010.pt", "ema_epoch10_pred.npy", "groups.npy")):
                    continue
                z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labhl_*H90a75e10_try*.log")) + ["runs/r3b_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labhl_e10_results.zip ] && say "runs/labhl_e10_results.zip $(md5sum runs/labhl_e10_results.zip | cut -c1-32) $(stat -c %s runs/labhl_e10_results.zip)"
say "R3B_DONE"
