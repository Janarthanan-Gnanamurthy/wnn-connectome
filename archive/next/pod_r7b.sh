#!/usr/bin/env bash
# ROUND 7b (2026-11-12; Q's row-dropping gate caused selection bias, Q e1 0.62248 -> Q2: the gate BLENDS the truth target
# g*y + (1-g)*L, no row removed)  -- original ROUND 7 notes, user: 'fix the t1 degradation as well, find its cause'): cause = the truth-trained head fits
# unpredictable truth -> overconfident coarse outputs (t1 slope 0.918 -> 0.843) + cross-class mis-scaling. Fix: GATE the truth
# term per hold (tau 0.4, surprising truth dropped) and give t1 truth again. Base: PER-TARGET routed
# truth -- R0 (truth-calibrated head) gained on t0 (fine t0 +0.014, coarse t0 +0.001) and lost on t1 (non-fine t1 -0.0053),
# so t1 now trains on soft labels only. Base design (round 5):
# GRADIENT-ROUTED MIXED LOSS. loss = 0.25 * soft_loss(full model, LB-best soft labels) + 0.75 * truth_loss(output head on
# the backbone features, TRUE targets); the truth gradient reaches the backbone scaled by gamma. Truth calibrates the
# readout (the fine-tune shows truth is the right target at the output) while the representation learns only what the
# teachers explain (blending truth into the target let the backbone memorise noise: A1d, HL H90a75 NF -0.0041 / coarse -0.0080).
#   Q: --route-truth 0.75,0.5 --route-gate-tau 0.4 --route-gamma 0 (t0 0.75 truth, t1 0.5 truth, both gated)
# Everything else = the LB-best pretrain (3x320, trainBig2 + LAe2e w_la 0.5, alpha 0, 7 ep, b64, lr 6e-4, seed 42, trainy
# loss) and the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
# Log: runs/r7b_chain.log (R7B_START, SMOKE_OK, LANE_<tag>_DONE, results zip md5, R7B_DONE); step logs runs/labq2_*.log;
# results runs/labq2_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r7b_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none
        --hidden 320 --layers 3 --route-gamma 0 --route-gate-tau 0.4)
say "R7B_START lane Q2: per-target routed truth t0 0.75 / t1 0.5, truth target gated by blending (tau 0.4)"
if python3 -u train_distill.py --name smoke_Q2 "${COMMON[@]}" --route-truth 0.75,0.5 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labq2_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_Q2_2*
else
  say "SMOKE_FAILED (runs/labq2_smoke_try1.log)"; say "R7B_DONE"; exit 1
fi
lane() {
  local tag=$1 rt=$2 pre="DQ2T_$1_s42"
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --route-truth "$rt" --batch 64 --epochs 7 \
       > runs/labq2_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDQ2T_${tag}_H" --no-export --base-cache none > runs/labq2_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labq2_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane Q2 0.75,0.5 &
p1=$!
wait $p1
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep_pre = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labq2_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("Q2",):
        for pat in (f"runs/DQ2T_{tag}_s42_2*", f"runs/ftDQ2T_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r.name.startswith("DQ2T_") and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labq2_*.log")) + ["runs/r7b_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labq2_results.zip ] && say "runs/labq2_results.zip $(md5sum runs/labq2_results.zip | cut -c1-32) $(stat -c %s runs/labq2_results.zip)"
say "R7B_DONE"
