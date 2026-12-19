#!/usr/bin/env bash
# Step 1b "big teachers" (2026-11-08): the LB recipe with the causal soft labels swapped:
#   old labels/trainC_causal_mean.npy    = mean of four 2x128 hard-label teachers (H 0.6712 as a mean)
#   new labels/trainBig2_causal_mean.npy = mean of the two LB-proven big pretrains D256L3 e7 (LB 0.66366) and
#                                          D256L4 e7 (LB 0.66435); H 0.67700 as a mean (the 12-epoch pretrain, LB
#                                          -0.0017, is left out)
# look-ahead half unchanged (trainLA_LAe2e_la.npy, w_la 0.5, alpha 0). Pretrain 7 epochs, batch 64, lr 6e-4.
# Fine-tune unchanged (H fold, lr 1e-4, 6-epoch schedule; epoch 2 gets packaged, pre-registered). All packaged in int8 (engine3).
# Lanes (env LANES, "tag:layers:hidden ..."; default 4x256 + 3x320), all in parallel on GPU 0 (one RTX 5090).
# Run names: DBT_<tag>_s42 (pretrain), ftDBT_<tag>_H (fine-tune).
# usage (pod, from next/, after `mkdir -p runs`):  nohup setsid bash pod_bigt.sh < /dev/null > runs/bigt.out 2>&1 &
# log runs/bigt_chain.log: LANE_<tag>_DONE per lane, BIGT_DONE at the end.
set -uo pipefail
cd /root/wnn_connectome_starterpack/next || exit 1
PY=python3
LOG=runs/bigt_chain.log
LANES=${LANES:-"L4H256:4:256 L3H320:3:320"}
mkdir -p runs
export PYTHONIOENCODING=utf-8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CUDA_VISIBLE_DEVICES=0
say() { echo "[$(date +%F' '%T)] $*" >> "$LOG"; }
latest() { ls -d runs/$1_2* 2>/dev/null | sort | tail -1; }
step() {
  local name=$1; shift
  local rc
  for try in 1 2; do
    say "START $name (try $try)"
    "$PY" -B "$@" > "runs/bigt_${name}_try${try}.log" 2>&1
    rc=$?
    say "END $name exit=$rc"
    [ $rc -eq 0 ] && return 0
    sleep 30
  done
  return $rc
}
COMMON=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy
        --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0 --no-export --base-cache none)

say "bigt chain start (lanes: $LANES): python $($PY -c 'import torch,sys; print(sys.version.split()[0], torch.__version__, torch.cuda.get_device_name(0))')"
until grep -q -E "DL_DONE|DL_FAILED" /root/dl.log 2>/dev/null; do sleep 30; done
grep -q DL_FAILED /root/dl.log && { say "dataset download FAILED (see /root/dl.log)"; say "BIGT_DONE (failed)"; exit 1; }
for f in labels/trainBig2_causal_mean.npy labels/trainLA_LAe2e_la.npy ../datasets/train.parquet ../datasets/valid.parquet; do
  [ -f "$f" ] || { say "MISSING $f"; say "BIGT_DONE (failed)"; exit 1; }
done
"$PY" -c "import pyarrow, psutil" 2>/dev/null || { say "installing pyarrow psutil"; pip install -q pyarrow psutil > /dev/null 2>&1; }
say "inputs ready"

# smoke: every lane's architecture, 2 train seqs + 2 fine-tune batches
for spec in $LANES; do
  IFS=: read -r tag layers hid <<< "$spec"
  if step "smoke_pre_$tag" train_distill.py --name "smoke_DBT_$tag" "${COMMON[@]}" --hidden "$hid" --layers "$layers" \
       --max-train-seqs 2 --epochs 1 --batch 2 \
     && step "smoke_ft_$tag" ft_valid.py --init "$(latest "smoke_DBT_$tag")/checkpoints/epoch001.pt" --fold H --lr 1e-4 \
       --epochs 1 --max-batches 2 --name "smoke_ftDBT_${tag}_H" --no-export --base-cache none; then
    say "SMOKE_OK_$tag"
  else
    say "SMOKE FAILED ($tag)"; say "BIGT_DONE (failed)"; exit 1
  fi
done

lane() {
  local tag=$1 layers=$2 hid=$3
  local pre="DBT_${tag}_s42" ft="ftDBT_${tag}_H"
  if step "pre_$tag" train_distill.py --name "$pre" "${COMMON[@]}" --hidden "$hid" --layers "$layers" --batch 64 --epochs 7; then
    step "ft_$tag" ft_valid.py --init "$(latest "$pre")/checkpoints/epoch007.pt" --fold H --lr 1e-4 --name "$ft" \
      --no-export --base-cache none || say "ft_$tag FAILED"
  else
    say "pre_$tag FAILED"
  fi
  say "LANE_${tag}_DONE"
}
for spec in $LANES; do
  IFS=: read -r tag layers hid <<< "$spec"
  lane "$tag" "$layers" "$hid" &
  sleep 60
done
wait
say "summary: $(grep -c ' END .* exit=0' "$LOG") steps ok, $(grep -E ' END .* exit=[1-9]' "$LOG" | wc -l) failed tries"
say "BIGT_DONE"
