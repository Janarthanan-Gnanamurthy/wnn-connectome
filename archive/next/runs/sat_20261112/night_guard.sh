#!/usr/bin/env bash
# Overnight guard (user: "take care everything, if anything goes wrong. I'm gonna sleep!"). After dpa_chain.sh ends
# (DPA_DONE): if the pretrain FAILED, resume it ONCE from its last saved epoch (or restart if none), then run the
# all-valid eval and the fine-tune; if only the fine-tune FAILED, rerun it ONCE. Writes GUARD_DONE.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/sat_20261112/chain.log
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
export PYTHONIOENCODING=utf-8
PY=../venv/Scripts/python.exe
until grep -q DPA_DONE $L 2>/dev/null; do sleep 60; done
ft() {   # $1 = pretrain checkpoint
  say "GUARD START ftDPA_H (rerun)"
  $PY -u ft_valid.py --init "$1" --fold H --lr 1e-4 --epochs 6 --name ftDPA_H --no-export --base-cache none --prev-aux 0.3 \
    > runs/sat_20261112/ftDPA_H_retry.out 2>&1 \
    && say "GUARD DONE ftDPA_H $(grep -E 'epoch [0-9]+ eval' $(ls -d runs/ftDPA_H_2* | tail -1)/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')" \
    || say "GUARD FAILED ftDPA_H (second failure: left for the morning)"
}
if grep -q "FAILED DPA_L3H320_s42" $L; then
  P=$(ls -d runs/DPA_L3H320_s42_2* 2>/dev/null | tail -1); CK=$(ls $P/checkpoints/epoch00*.pt 2>/dev/null | sort | tail -1)
  ARGS=(--no-include-valid --lr 6e-4 --seed 42 --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
        --w-la 0.5 --alpha 0.0 --no-export --base-cache none --hidden 320 --layers 3 --batch 64 --epochs 7 --prev-aux 0.3)
  if [ -n "$CK" ]; then say "GUARD RESUME DPA pretrain from $CK"; $PY -u train_distill.py --name DPA_L3H320_s42_r "${ARGS[@]}" --resume "$CK" > runs/sat_20261112/DPA_pre_retry.out 2>&1
  else say "GUARD RESTART DPA pretrain (no checkpoint)"; $PY -u train_distill.py --name DPA_L3H320_s42_r "${ARGS[@]}" > runs/sat_20261112/DPA_pre_retry.out 2>&1; fi
  P2=$(ls -d runs/DPA_L3H320_s42_r_2* 2>/dev/null | tail -1)
  if [ -f "$P2/checkpoints/epoch007.pt" ]; then
    say "GUARD DONE DPA pretrain (retry) $(grep -E 'epoch [0-9]+ eval' $P2/log.txt | sed -E 's/.*epoch ([0-9]+) eval.*WP ([0-9.]+).*/e\1 \2/' | tr '\n' ' ')"
    $PY -u eval_all_valid.py --out runs/allvalid_dpa --models L3H320_big2 --ckpt "DPA=$P2/checkpoints/epoch007.pt=LB-best recipe + prev-aux 0.3" \
      > runs/sat_20261112/allvalid_dpa_retry.out 2>&1 && say "GUARD DONE all-valid" || say "GUARD FAILED all-valid"
    ft "$P2/checkpoints/epoch007.pt"
  else say "GUARD FAILED DPA pretrain retry (left for the morning)"; fi
elif grep -q "FAILED ftDPA_H" $L; then
  P=$(ls -d runs/DPA_L3H320_s42_2* | grep -v _r_ | tail -1); ft "$P/checkpoints/epoch007.pt"
fi
say "GUARD_DONE"
