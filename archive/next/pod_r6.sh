#!/usr/bin/env bash
# ROUND 6 (2026-11-12, user: 'work on the next loss based on the t0/t1 finding and fix where it fails'): PER-TARGET routed
# truth -- R0 (truth-calibrated head) gained on t0 (fine t0 +0.014, coarse t0 +0.001) and lost on t1 (non-fine t1 -0.0053),
# so t1 now trains on soft labels only. Base design (round 5):
# GRADIENT-ROUTED MIXED LOSS. loss = 0.25 * soft_loss(full model, LB-best soft labels) + 0.75 * truth_loss(output head on
# the backbone features, TRUE targets); the truth gradient reaches the backbone scaled by gamma. Truth calibrates the
# readout (the fine-tune shows truth is the right target at the output) while the representation learns only what the
# teachers explain (blending truth into the target let the backbone memorise noise: A1d, HL H90a75 NF -0.0041 / coarse -0.0080).
#   P75: --route-truth 0.75,0 --route-gamma 0   (t0 0.25 soft + 0.75 truth on the head, t1 soft only)
#   P50: --route-truth 0.5,0  --route-gamma 0
# Everything else = the LB-best pretrain (3x320, trainBig2 + LAe2e w_la 0.5, alpha 0, 7 ep, b64, lr 6e-4, seed 42, trainy
# loss) and the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
# Log: runs/r6_chain.log (R6_START, SMOKE_OK, LANE_<tag>_DONE, results zip md5, R6_DONE); step logs runs/labp_*.log;
# results runs/labp_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r6_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none
        --hidden 320 --layers 3 --route-gamma 0)
say "R6_START per-target routed truth lanes P75 (t0 0.75 truth) + P50 (t0 0.5 truth), t1 soft only"
if python3 -u train_distill.py --name smoke_P "${COMMON[@]}" --route-truth 0.75,0 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labp_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_P_2*
else
  say "SMOKE_FAILED (runs/labp_smoke_try1.log)"; say "R6_DONE"; exit 1
fi
lane() {
  local tag=$1 rt=$2 pre="DPT_$1_s42"
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --route-truth "$rt" --batch 64 --epochs 7 \
       > runs/labp_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDPT_${tag}_H" --no-export --base-cache none > runs/labp_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labp_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane P75 0.75,0 &
p1=$!; sleep 60
lane P50 0.5,0 &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep_pre = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labp_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("P75", "P50"):
        for pat in (f"runs/DPT_{tag}_s42_2*", f"runs/ftDPT_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r.name.startswith("DPT_") and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labp_*.log")) + ["runs/r6_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labp_results.zip ] && say "runs/labp_results.zip $(md5sum runs/labp_results.zip | cut -c1-32) $(stat -c %s runs/labp_results.zip)"
say "R6_DONE"
