#!/usr/bin/env bash
# INTERLEAVED-TBPTT test on the pod (2026-11-13; design by the user's session -43, see runs/ilv_20261113/chain.sh on the
# laptop). AUDIT FINDING: the training loop runs all 20 chunks of one batch back to back = 20 consecutive optimizer steps
# on the same 64 sequences. --interleave K round-robins the chunks of K batches (same rows / steps / schedule).
# Lanes (parallel on GPU 0): ILV6 = the exact LB-best pretrain command + --interleave 6; ILV20 = same with --interleave 20.
# Each then gets the standard LB-best fine-tune (ft_valid --fold H --lr 1e-4 --epochs 6 --stop-after 3, NO --interleave).
# Reference (DBT_L3H320_s42_20261108_004503, 5090, deterministic): pretrain H e1-e7 0.67299/0.67547/0.67603/0.67641/
# 0.67640/0.67653/0.67662; ft e1-e3 0.67735/0.68034/0.67969; ft e2 non-fine 0.60570.
# Log runs/ilv_chain.log (ILVP_START, PRE_<tag>_DONE, FT_<tag>_DONE, class scores, results zip md5, ILVP_DONE);
# step logs runs/labi_*.log; results runs/labi_results.zip.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/ilv_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
say "ILVP_START lanes ILV6 + ILV20 (LB-best recipe + --interleave K), then the LB-best ft"
lane() {
  local K=$1 tag=ILV$1 pre="DILV$1_L3H320_s42"
  if python3 -u train_distill.py --name "$pre" --no-include-valid --lr 6e-4 --seed 42 \
       --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 \
       --no-export --base-cache none --hidden 320 --layers 3 --batch 64 --epochs 7 --interleave "$K" \
       > runs/labi_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    if python3 -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
         --name "ftDILV${K}_H" --no-export --base-cache none > runs/labi_ft_${tag}_try1.log 2>&1; then
      local f; f=$(latest "ftDILV${K}_H")
      say "FT_${tag}_DONE $(grep -E 'epoch [0-9]+ eval' $f/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
      python3 -B score_h_classes.py $d/oof/ema_epoch07_pred.npy $f/oof/ema_epoch0*_pred.npy 2>&1 | grep -v -i warn \
        | while read -r l; do say "SCORE $l"; done
    else
      say "FT_${tag}_FAILED (runs/labi_ft_${tag}_try1.log)"
    fi
  else
    say "PRE_${tag}_FAILED (runs/labi_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
lane 6 &
p1=$!; sleep 30
lane 20 &
p2=$!
wait $p1 $p2
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
with zipfile.ZipFile("runs/labi_results.zip", "w", zipfile.ZIP_STORED) as z:
    for K in (6, 20):
        for pat in (f"runs/DILV{K}_L3H320_s42_2*", f"runs/ftDILV{K}_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    ok = str(rel) in keep or rel.name == "groups.npy" or rel.parent.name == "oof"
                    ok = ok or rel.name == ("epoch007.pt" if r.name.startswith("DILV") else "epoch002.pt")
                    if ok:
                        z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/labi_*.log")) + ["runs/ilv_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/labi_results.zip ] && say "runs/labi_results.zip $(md5sum runs/labi_results.zip | cut -c1-32) $(stat -c %s runs/labi_results.zip)"
say "ILVP_DONE"
