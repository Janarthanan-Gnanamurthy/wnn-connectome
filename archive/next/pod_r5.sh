#!/usr/bin/env bash
# ROUND 5 (2026-11-12, user: "come up with a loss specifically built for mixed ratio labels 0.75 true targets"):
# GRADIENT-ROUTED MIXED LOSS. loss = 0.25 * soft_loss(full model, LB-best soft labels) + 0.75 * truth_loss(output head on
# the backbone features, TRUE targets); the truth gradient reaches the backbone scaled by gamma. Truth calibrates the
# readout (the fine-tune shows truth is the right target at the output) while the representation learns only what the
# teachers explain (blending truth into the target let the backbone memorise noise: A1d, HL H90a75 NF -0.0041 / coarse -0.0080).
#   R0: --route-truth 0.75 --route-gamma 0     (stop-gradient: only the head learns truth)
#   R1: --route-truth 0.75 --route-gamma 0.1
# Everything else = the LB-best pretrain (3x320, trainBig2 + LAe2e w_la 0.5, alpha 0, 7 ep, b64, lr 6e-4, seed 42, trainy
# loss) and the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
# Log: runs/r5_chain.log (R5_START, SMOKE_OK, LANE_<tag>_DONE, results zip md5, R5_DONE); step logs runs/labr_*.log;
# results runs/labr_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r5_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none
        --hidden 320 --layers 3 --route-truth 0.75)
say "R5_START gradient-routed mixed loss lanes R0 (gamma 0) + R1 (gamma 0.1)"
if python3 -u train_distill.py --name smoke_R "${COMMON[@]}" --route-gamma 0 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labr_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_R_2*
else
  say "SMOKE_FAILED (runs/labr_smoke_try1.log)"; say "R5_DONE"; exit 1
fi
lane() {
  local tag=$1 gamma=$2 pre="DRT_$1_s42"
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --route-gamma "$gamma" --batch 64 --epochs 7 \
       > runs/labr_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDRT_${tag}_H" --no-export --base-cache none > runs/labr_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labr_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane R0 0 &
p1=$!; sleep 60
lane R1 0.1 &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep_pre = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labr_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("R0", "R1"):
        for pat in (f"runs/DRT_{tag}_s42_2*", f"runs/ftDRT_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r.name.startswith("DRT_") and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labr_*.log")) + ["runs/r5_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labr_results.zip ] && say "runs/labr_results.zip $(md5sum runs/labr_results.zip | cut -c1-32) $(stat -c %s runs/labr_results.zip)"
say "R5_DONE"
