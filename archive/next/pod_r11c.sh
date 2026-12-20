#!/usr/bin/env bash
# ROUND 11c (2026-11-13): TR416's pretrain was stopped by hand after epoch 7 (overfitting: H e5 0.67424 peak, e6 0.67337,
# e7 0.66941), so the pre-registered epoch-10 init does not exist. Complete the user's approved fine-tunes for TR416 from
# its peak, epoch005.pt (NOTE: epoch chosen by H -> mildly optimistic): the standard LB-best ft (dropout 0.10) and the
# dropout-0.25 ft, in parallel. Runs ftDBR_TR416e5_H and ftDBR_TR416e5_d25_H; pick = ft epoch 2.
# Log runs/r11c_chain.log (FTE5_<v>_DONE, results zip md5, R11C_DONE); results runs/labb3_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/r11c_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
D=$(ls -d runs/DBR_TR416_s42_2* | sort | tail -1)
say "R11C_START TR416 fine-tunes from $D/checkpoints/epoch005.pt"
[ -f "$D/checkpoints/epoch005.pt" ] || { say "FAILED: no epoch005.pt"; say "R11C_DONE"; exit 1; }
ft() {
  local v=$1 drop=$2 name=$3
  python3 -u ft_valid.py --init "$D/checkpoints/epoch005.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --dropout "$drop" \
    --name "$name" --no-export --base-cache none > runs/labb_fte5_${v}_try1.log 2>&1 \
    && say "FTE5_${v}_DONE" || say "FTE5_${v}_FAILED"
}
ft std 0.10 ftDBR_TR416e5_H &
p1=$!
ft d25 0.25 ftDBR_TR416e5_d25_H &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json"}
with zipfile.ZipFile("runs/labb3_results.zip", "w", zipfile.ZIP_STORED) as z:
    for pat in ("runs/ftDBR_TR416e5_H_2*", "runs/ftDBR_TR416e5_d25_H_2*"):
        for r in sorted(glob.glob(pat))[-1:]:
            r = Path(r)
            for p in r.rglob("*"):
                if not p.is_file():
                    continue
                rel = p.relative_to(r)
                if str(rel) in keep or rel.name == "groups.npy" or rel.parent.name == "oof" or rel.name == "epoch002.pt":
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    d = Path(sorted(glob.glob("runs/DBR_TR416_s42_2*"))[-1])
    z.write(d / "checkpoints/epoch005.pt", f"runs/{d.name}/checkpoints/epoch005.pt")
    for p in sorted(glob.glob("runs/labb_fte5_*.log")) + ["runs/r11c_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labb3_results.zip ] && say "runs/labb3_results.zip $(md5sum runs/labb3_results.zip | cut -c1-32) $(stat -c %s runs/labb3_results.zip)"
say "R11C_DONE"
