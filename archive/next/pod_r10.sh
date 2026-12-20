#!/usr/bin/env bash
# ROUND 10 (2026-11-13, prize gamble: "model size is the biggest gain" per the top players; the int4 + AVX2-emulation
# engine lifted our time cap -- W384 runs x0.60 / x0.76 of the LB-best's time): BIGGER MODELS on the EXACT LB-best recipe
# (trainBig2 + LAe2e soft labels w_la 0.5, alpha 0, 7 ep, b64, lr 6e-4, seed 42, dropout 0.10, no augmentation), then
# the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
#   L448: --layers 3 --hidden 448      L4X384: --layers 4 --hidden 384
# Gate (laptop): ft e2 non-fine H >= LB-best ft e2 (0.60570) - 0.0005 AND train fit (hard_corr) better than W384 (0.4968).
# Expects: dataset via /root/dl.sh (DL_DONE), labels/trainBig2_causal_mean.npy + trainLA_LAe2e_la.npy (boot_r3.sh does both).
# Log: runs/r10_chain.log (R10_START, SMOKE_OK, PRE_<tag>_DONE, FT_<tag>_DONE, results zip md5, R10_DONE); step logs
# runs/labw_*.log; results runs/labw_results.zip (pretrain e7 + ft e2 checkpoints, all H preds, run files).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r10_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "R10_START bigger models on the LB-best recipe: L448 (3x448) + L4X384 (4x384)"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || { say "FAILED: dataset download"; say "R10_DONE"; exit 1; }
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none --dropout 0.10)
if python3 -u train_distill.py --name smoke_W "${COMMON[@]}" --layers 3 --hidden 448 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labw_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_W_2*
else
  say "SMOKE_FAILED (runs/labw_smoke_try1.log)"; say "R10_DONE"; exit 1
fi
lane() {
  local tag=$1 layers=$2 hid=$3 pre="DBW_$1_s42"
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --layers "$layers" --hidden "$hid" --batch 64 --epochs 7 \
       > runs/labw_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDBW_${tag}_H" --no-export --base-cache none > runs/labw_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labw_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane L448 3 448 &
p1=$!; sleep 60
lane L4X384 4 384 &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labw_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("L448", "L4X384"):
        for pat in (f"runs/DBW_{tag}_s42_2*", f"runs/ftDBW_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    ok = str(rel) in keep or rel.name in ("groups.npy",) or rel.parent.name == "oof"
                    ok = ok or rel.name == ("epoch007.pt" if r.name.startswith("DBW_") else "epoch002.pt")
                    if ok:
                        z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labw_*.log")) + ["runs/r10_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labw_results.zip ] && say "runs/labw_results.zip $(md5sum runs/labw_results.zip | cut -c1-32) $(stat -c %s runs/labw_results.zip)"
say "R10_DONE"
