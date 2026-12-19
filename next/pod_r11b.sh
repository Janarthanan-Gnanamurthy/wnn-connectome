#!/usr/bin/env bash
# ROUND 11b (2026-11-13, user: "yes add the dropout 0.25 fine-tunes too"): for each round-11 lane, a second fine-tune
# identical to the LB-best fine-tune EXCEPT --dropout 0.25 (keeps the pretrain's dropout; ft_valid's default is 0.10).
# Starts as soon as the lane's pretrain is done (PRE_<tag>_DONE in runs/r11_chain.log), in parallel with the main ft.
# Init = the same epoch-10 checkpoint. Pre-registered pick: epoch 2. Runs ftDBR_<tag>_d25_H.
# Log runs/r11b_chain.log (FTD25_<tag>_DONE, results zip md5, R11B_DONE); results runs/labb2_results.zip (written after
# R11_DONE so the watcher pulls both zips at once).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r11b_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "R11B_START dropout-0.25 fine-tunes for TR416 + SR416"
ftd() {
  local tag=$1
  until grep -q -E "PRE_${tag}_(DONE|FAILED)" runs/r11_chain.log 2>/dev/null; do sleep 30; done
  if grep -q "PRE_${tag}_FAILED" runs/r11_chain.log; then say "SKIP_${tag} (pretrain failed)"; return; fi
  local d; d=$(latest "DBR_${tag}_s42")
  python3 -u ft_valid.py --init "$d/checkpoints/epoch010.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --dropout 0.25 \
    --name "ftDBR_${tag}_d25_H" --no-export --base-cache none > runs/labb_ftd25_${tag}_try1.log 2>&1 \
    && say "FTD25_${tag}_DONE" || say "FTD25_${tag}_FAILED"
}
ftd TR416 &
p1=$!
ftd SR416 &
p2=$!
wait $p1 $p2
until grep -q R11_DONE runs/r11_chain.log 2>/dev/null; do sleep 30; done
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json"}
with zipfile.ZipFile("runs/labb2_results.zip", "w", zipfile.ZIP_STORED) as z:
    for tag in ("TR416", "SR416"):
        for r in sorted(glob.glob(f"runs/ftDBR_{tag}_d25_H_2*"))[-1:]:
            r = Path(r)
            for p in r.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(r)
                if str(rel) in keep or rel.name == "groups.npy" or rel.parent.name == "oof" or rel.name == "epoch002.pt":
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labb_ftd25_*.log")) + ["runs/r11b_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labb2_results.zip ] && say "runs/labb2_results.zip $(md5sum runs/labb2_results.zip | cut -c1-32) $(stat -c %s runs/labb2_results.zip)"
say "R11B_DONE"
