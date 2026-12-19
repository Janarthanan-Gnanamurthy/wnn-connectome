#!/usr/bin/env bash
# ROUND 4 (2026-11-12, user: "stop it and launch M1 and M2"): METRIC-EXACT PRETRAIN LOSS on the LB-best recipe.
# The |y|-weighted squared error is the weighted-Pearson-optimal loss (up to an affine map), but the pretrain still had
# trainy's leftovers: weight floor 0.1 (the metric gives y = 0 rows ZERO weight; ~38% of coarse targets are 0), per-chunk
# normalisation (the metric pools globally) and the jump/delta aux heads. The fine-tune already uses the metric-exact loss.
#   M1 "metric":     --w-floor 0 --norm batch --lambda-jump 0 --lambda-delta 0 --lambda-corr 0.15
#   M2 "metric_mse": the same with --lambda-corr 0 (pure metric-optimal weighted MSE)
# Everything else = the LB-best pretrain (3x320, trainBig2 + LAe2e soft labels w_la 0.5, alpha 0, 7 ep, b64, lr 6e-4,
# seed 42) and the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
# Log: runs/r4_chain.log (R4_START, SMOKE_OK, LANE_<tag>_DONE, results zip md5, R4_DONE); step logs runs/labm_*.log;
# results runs/labm_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r4_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none
        --hidden 320 --layers 3 --w-floor 0 --norm batch --lambda-jump 0 --lambda-delta 0)
say "R4_START metric-exact pretrain lanes M1 (corr 0.15) + M2 (corr 0)"
if python3 -u train_distill.py --name smoke_M "${COMMON[@]}" --lambda-corr 0.15 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labm_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_M_2*
else
  say "SMOKE_FAILED (runs/labm_smoke_try1.log)"; say "R4_DONE"; exit 1
fi
lane() {
  local tag=$1 corr=$2 pre="DMET_$1_s42"
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --lambda-corr "$corr" --batch 64 --epochs 7 \
       > runs/labm_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDMET_${tag}_H" --no-export --base-cache none > runs/labm_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labm_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane M1 0.15 &
p1=$!; sleep 60
lane M2 0 &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep_pre = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labm_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("M1", "M2"):
        for pat in (f"runs/DMET_{tag}_s42_2*", f"runs/ftDMET_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r.name.startswith("DMET_") and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labm_*.log")) + ["runs/r4_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labm_results.zip ] && say "runs/labm_results.zip $(md5sum runs/labm_results.zip | cut -c1-32) $(stat -c %s runs/labm_results.zip)"
say "R4_DONE"
