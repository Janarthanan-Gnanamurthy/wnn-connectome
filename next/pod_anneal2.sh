#!/usr/bin/env bash
# TEACHER-ANNEALING round 2 (2026-11-11 23:40): A1d (0 -> 1) peaked on H at epoch 4 (alpha ~0.57) and fell -0.005 by epoch 6
# -> A5 (ramp ends at 0.5). Copy of pod_anneal.sh with separate logs / eval dir / done marker so it can run beside round 1;
# its all-valid pass also scores the round-1 A1d checkpoints e4 / e6 / e7.
# Thesis: pretraining on teacher labels only (alpha 0) caps every student at its teachers' level (all-valid non-fine
# 0.605 vs teachers 0.599), so width / blocks / regularisation all tie. BAM!-style teacher annealing: the truth share of
# the target ramps per step 0 -> alpha_end (train_distill.py --alpha-end), teacher early (regularises the big model),
# true targets late (lets it pass the teacher).
#   lanes (LANES env, "tag:hidden:dropout:alpha_end ..."), everything else = the LB-best pretrain recipe. All 3x320:
#   user 2026-11-11 "3x384 doesn't fit under the platform time limit" (highway 3x384 int8 ~60 min; int4 never verified).
#     A1  3x320 dropout 0.1, alpha 0 -> 1     only the ramp differs from the LB-best pretrain
#     A5  3x320 dropout 0.1, alpha 0 -> 0.5
#     A1d 3x320 dropout 0.2, alpha 0 -> 1     guard against overfitting the true targets late in the ramp
#   control for every 320 lane: L3H320_big2 (the LB-best pretrain, 5090); a 384 lane would use DRA_W384 (if uploaded)
#   each: 7-ep pretrain, then the LB-best fine-tune on R (lr 1e-4, 6-ep schedule, stop after 3)
#   then eval_all_valid.py on all lane pretrains + both controls in one pass (non-fine all-valid = the gate, +0.001)
# Expects (boot_anneal.sh): dataset via /root/dl.sh (DL_DONE), labels/trainBig2_causal_mean.npy + trainLA_LAe2e_la.npy,
# runs/DRA_W384_s42_20261111_032842/ + runs/DBT_L3H320_s42_20261108_004503/ (epoch007.pt).
# Log: runs/anneal2_chain.log (LANE_<tag>_DONE per lane, ANNEAL2_DONE at the end).
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
LOG=runs/anneal2_chain.log
export PYTHONIOENCODING=utf-8 ARROW_DEFAULT_MEMORY_POOL=system
LANES=${LANES:-"A5:320:0.1:0.5"}
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
fail() { say "FAILED: $*"; say "ANNEAL2_DONE"; exit 1; }
say "START lanes: $LANES"

until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 20; done
grep -q DL_DONE /root/dl.log || fail "dataset download"
for spec in labels/trainBig2_causal_mean.npy:7f3d0e55383a73bf6f2502106e32f496 labels/trainLA_LAe2e_la.npy:9a2595811d19ce664d7941a966c7d702 \
            runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt:; do
  f=${spec%%:*}; want=${spec##*:}
  [ -f "$f" ] || fail "missing $f"
  [ -z "$want" ] || [ "$(md5sum "$f" | awk '{print $1}')" = "$want" ] || fail "md5 $f"
done
say "dataset + labels + control checkpoints ok"

COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none
        --layers 3 --batch 64 --epochs 7)
lane() {
  local tag=$1 hid=$2 drop=$3 aend=$4
  local pre=ANN_${tag}_s42
  say "PRE_${tag}_START 3x$hid dropout $drop alpha 0 -> $aend"
  python -u train_distill.py --name "$pre" "${COMMON[@]}" --hidden "$hid" --dropout "$drop" --alpha-end "$aend" \
    > runs/ann2_pre_$tag.log 2>&1 || { say "PRE_${tag}_FAILED"; return 1; }
  local d; d=$(latest "$pre")
  say "PRE_${tag}_DONE $(grep -E 'epoch [0-9]+ eval' "$d/log.txt" | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
  python -u ft_valid.py --init "$d/checkpoints/epoch007.pt" --fold H --lr 1e-4 --epochs 6 --stop-after 3 \
    --name "ftANN_${tag}_H" --no-export --base-cache none > runs/ann2_ft_$tag.log 2>&1 || { say "FT_${tag}_FAILED"; return 1; }
  local f; f=$(latest "ftANN_${tag}_H")
  say "LANE_${tag}_DONE ft H: $(grep -E 'epoch [0-9]+ eval' "$f/log.txt" | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
}
for spec in $LANES; do
  IFS=: read -r t h dr ae <<< "$spec"
  lane "$t" "$h" "$dr" "$ae" &
  sleep 30
done
wait
say "LANES_DONE"

CK=()
W384=runs/DRA_W384_s42_20261111_032842/checkpoints/epoch007.pt
[ -f "$W384" ] && CK+=(--ckpt "W384_ctrl=$W384=3x384 distilled control (dropout 0.1, laptop)")
for spec in $LANES; do
  t=${spec%%:*}; d=$(latest "ANN_${t}_s42")
  [ -f "$d/checkpoints/epoch007.pt" ] && CK+=(--ckpt "$t=$d/checkpoints/epoch007.pt=anneal $spec")
  for e in 3 5; do      # mid-ramp checkpoints (alpha ~e/7): does the late all-truth phase help or hurt?
    [ -f "$d/checkpoints/epoch00$e.pt" ] && CK+=(--ckpt "${t}_e$e=$d/checkpoints/epoch00$e.pt=anneal $spec e$e")
  done
done
d1=$(latest "ANN_A1d_s42")      # round-1 lane: its e4 (H peak) / e6 / e7 on all of valid
for e in 4 6 7; do [ -f "$d1/checkpoints/epoch00$e.pt" ] && CK+=(--ckpt "A1d_e$e=$d1/checkpoints/epoch00$e.pt=anneal A1d:320:0.2:1.0 e$e"); done
python -u eval_all_valid.py --out runs/allvalid_anneal2 --models L3H320_big2 "${CK[@]}" > runs/allvalid_anneal2.out 2>&1 \
  && say "ALLVALID_DONE" || say "ALLVALID_FAILED (runs/allvalid_anneal2.out)"
say "ANNEAL2_DONE"
