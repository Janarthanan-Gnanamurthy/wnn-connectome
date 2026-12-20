#!/usr/bin/env bash
# ROUND 12 (2026-11-13, user: "clearly something is wrong with training process ... bigger models clearly overfit! do
# something about it!"). AUDIT FINDING: the GRU blocks' only regulariser is per-row output dropout; the recurrent matrices
# (weight_hh, ~half of every block) get nothing but wd. FIX = AWD-LSTM regularisation (training only, export unchanged):
#   --wdrop 0.3 (DropConnect on weight_hh per chunk) --locked-drop (one output-dropout mask per seq/unit per chunk)
#   --in-drop 0.1 (locked dropout on the projected input).
# Lanes (each = an existing control + AWD only):
#   A416: SR416 recipe (3x416, LB-best soft labels, dropout 0.25, wd 0.05, lr 4.6e-4, 10 ep) + AWD
#         control SR416 H e1-e6 0.67220/0.67469/0.67588/0.67568/0.67640/0.67679, e10 0.67737; std ft e2 0.67876 / NF 0.60412
#   A320: LB-best pretrain recipe (3x320, dropout 0.1, wd 0.01, lr 6e-4, 7 ep) + AWD
#         control DBT_L3H320 e1-e7 0.67299/0.67547/0.67603/0.67641/0.67640/0.67653/0.67662; ft e2 0.68034 / NF 0.60570
# Each lane then gets the standard LB-best ft (no AWD; stop after 3) AND an AWD ft (same + AWD flags, lane dropout; stop
# after 4) from its last pretrain epoch. Log runs/awd_chain.log; results runs/laba_results.zip; AWD_DONE at the end.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/awd_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
NG=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NG" -ge 1 ] || NG=1
say "AWD_START lanes A320 + A416 + T416(truth only) (AWD wdrop 0.3 + locked + in-drop 0.1); GPUs $NG"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || { say "FAILED: dataset download"; say "AWD_DONE"; exit 1; }
LAB=(--no-include-valid --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     --w-la 0.5 --alpha 0.0 --no-export --base-cache none --batch 64)
AWD=(--wdrop 0.3 --locked-drop --in-drop 0.1)
if python3 -u train_distill.py --name smoke_AWD "${LAB[@]}" "${AWD[@]}" --hidden 64 --layers 2 --max-train-seqs 2 --epochs 1 \
     --batch 2 > runs/laba_smoke_try1.log 2>&1 && grep -q "AWD RNN REGULARISATION" runs/laba_smoke_try1.log; then
  say "SMOKE_OK"; rm -rf runs/smoke_AWD_2*
else
  say "SMOKE_FAILED (runs/laba_smoke_try1.log)"; say "AWD_DONE"; exit 1
fi
lane() {   # tag gpu last_epoch dropout -- pretrain args...
  local tag=$1 gpu=$2 last=$3 dr=$4; shift 4
  local pre="DAWD_${tag}_s42"
  export CUDA_VISIBLE_DEVICES=$gpu
  if python3 -u train_distill.py --name "$pre" "${LAB[@]}" "${AWD[@]}" --dropout "$dr" "$@" > runs/laba_pre_${tag}_try1.log 2>&1; then
    local d; d=$(latest "$pre")
    say "PRE_${tag}_DONE $d $(grep -E 'epoch [0-9]+ eval' $d/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    local ck; ck=$(printf "%s/checkpoints/epoch%03d.pt" "$d" "$last")
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name "ftDAWD_${tag}_H" \
      --no-export --base-cache none > runs/laba_ft_${tag}_try1.log 2>&1 && say "FT_${tag}_DONE" || say "FT_${tag}_FAILED"
    python3 -u ft_valid.py --init "$ck" --fold H --lr 1e-4 --epochs 6 --stop-after 4 --name "ftDAWD_${tag}_awd_H" \
      --dropout "$dr" "${AWD[@]}" --no-export --base-cache none > runs/laba_ftawd_${tag}_try1.log 2>&1 \
      && say "FTAWD_${tag}_DONE" || say "FTAWD_${tag}_FAILED"
  else
    say "PRE_${tag}_FAILED (runs/laba_pre_${tag}_try1.log)"
  fi
  say "LANE_${tag}_DONE"
}
# 2026-11-15 (last day): A320 first (same arch as the LB-best = fastest to package), then A416, then T416 = TR416 recipe
# (TRUE targets only, --alpha 1.0 overrides the LAB default) + AWD: control TR416 H e1-e7 0.6621/0.6674/0.6712/0.6733/0.6742/0.6733/0.6694
lane A320 0 7 0.10 --hidden 320 --layers 3 --wd 0.01 --lr 6e-4 --epochs 7 &
p1=$!; sleep 45
lane A416 0 10 0.25 --hidden 416 --layers 3 --wd 0.05 --lr 4.6e-4 --epochs 10 &
p2=$!; sleep 45
lane T416 0 10 0.25 --hidden 416 --layers 3 --wd 0.05 --lr 4.6e-4 --epochs 10 --alpha 1.0 &
p3=$!
wait $p1 $p2 $p3
python3 - <<'PYEOF'
import glob, zipfile
from pathlib import Path
keep = {"log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json"}
zp = Path("runs/laba_results.zip")
with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
    for tag in ("A416", "A320", "T416"):
        for pat in (f"runs/DAWD_{tag}_s42_2*", f"runs/ftDAWD_{tag}_H_2*", f"runs/ftDAWD_{tag}_awd_H_2*"):
            for r in sorted(glob.glob(pat))[-1:]:
                r = Path(r)
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    ok = str(rel) in keep or rel.name == "groups.npy" or rel.parent.name == "oof"
                    ok = ok or (r.name.startswith("DAWD_") and rel.name in ("epoch007.pt", "epoch010.pt"))
                    ok = ok or (r.name.startswith("ftDAWD_") and rel.name in ("epoch001.pt", "epoch002.pt", "epoch003.pt"))
                    if ok:
                        z.write(p, f"runs/{r.name}/{rel.as_posix()}")
    for p in sorted(glob.glob("runs/laba_*.log")) + ["runs/awd_chain.log"]:
        z.write(p, p)
PYEOF
[ -f runs/laba_results.zip ] && say "runs/laba_results.zip $(md5sum runs/laba_results.zip | cut -c1-32) $(stat -c %s runs/laba_results.zip)"
say "AWD_DONE"
