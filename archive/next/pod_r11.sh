#!/usr/bin/env bash
# ROUND 11 (2026-11-13, prize lottery ticket the user approved: "a large model trained directly on the true targets with no
# teacher labels, under heavy regularization" -- the top players' "complex model, regularized, bitter lesson"). Size = 3x416,
# the largest that fits the time limit safely (S416 ran 39m17s on the platform; ~48 min on the slowest host seen).
# Both lanes share the size-adjusted, heavily regularized routine: dropout 0.25, weight decay 0.05, lr 4.6e-4
# (= 6e-4 x 320/416), 10 epochs, batch 64, seed 42, cosine schedule, no augmentation. They differ ONLY in the target:
#   TR416: --alpha 1.0  -> TRUE targets only (no teacher labels)                                   = the ticket
#   SR416: --alpha 0.0  -> the LB-best soft labels (trainBig2 + LAe2e, w_la 0.5)                    = its control
# Then the LB-best fine-tune on each epoch-10 checkpoint (ft_valid --fold H, lr 1e-4, 6-epoch schedule, stop after 3).
# Pre-registered pick: fine-tune epoch 2. Laptop gate before any upload: ft e2 non-fine H >= LB-best ft e2 (0.60570).
# Expects: dataset via /root/dl.sh (DL_DONE), labels/trainBig2_causal_mean.npy + trainLA_LAe2e_la.npy (boot_r3.sh does both).
# Log: runs/r11_chain.log (R11_START, SMOKE_OK, PRE_<tag>_DONE, FT_<tag>_DONE, results zip md5, R11_DONE); step logs
# runs/labb_*.log; results runs/labb_results.zip (pretrain e10 + ft e2 checkpoints, all H preds, run files).
# With 2+ GPUs each lane gets its own GPU; with one GPU both lanes share it (3x384 used ~5 GB).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r11_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
NG=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NG" -ge 1 ] || NG=1
say "R11_START 3x416 heavy-reg lanes TR416 (true targets) + SR416 (soft labels); GPUs $NG"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || { say "FAILED: dataset download"; say "R11_DONE"; exit 1; }
COMMON=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
        --w-la 0.5 --no-export --base-cache none --layers 3 --hidden 416 --dropout 0.25 --wd 0.05 --lr 4.6e-4)
if python3 -u train_distill.py --name smoke_B "${COMMON[@]}" --alpha 1.0 --max-train-seqs 2 --epochs 1 --batch 2 \
     > runs/labb_smoke_try1.log 2>&1; then
  say "SMOKE_OK"; rm -rf runs/smoke_B_2*
else
  say "SMOKE_FAILED (runs/labb_smoke_try1.log)"; say "R11_DONE"; exit 1
fi
lane() {
  local tag=$1 alpha=$2 gpu=$3 pre="DBR_$1_s42"
  export CUDA_VISIBLE_DEVICES=$gpu
  if python3 -u train_distill.py --name "$pre" "${COMMON[@]}" --alpha "$alpha" --batch 64 --epochs 10 \
       > runs/labb_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d"
    python3 -u ft_valid.py --init "$d/checkpoints/epoch010.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
      --name "ftDBR_${tag}_H" --no-export --base-cache none > runs/labb_ft_${tag}_try1.log 2>&1 \
      && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/labb_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane TR416 1.0 0 &
p1=$!; sleep 60
lane SR416 0.0 $(( NG > 1 ? 1 : 0 )) &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/labb_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("TR416", "SR416"):
        for pat in (f"runs/DBR_{tag}_s42_2*", f"runs/ftDBR_{tag}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    ok = str(rel) in keep or rel.name == "groups.npy" or rel.parent.name == "oof"
                    ok = ok or rel.name == ("epoch010.pt" if r.name.startswith("DBR_") else "epoch002.pt")
                    if ok:
                        z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labb_*.log")) + ["runs/r11_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labb_results.zip ] && say "runs/labb_results.zip $(md5sum runs/labb_results.zip | cut -c1-32) $(stat -c %s runs/labb_results.zip)"
say "R11_DONE"
