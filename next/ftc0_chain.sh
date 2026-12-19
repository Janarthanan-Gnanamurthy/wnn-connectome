#!/usr/bin/env bash
# User 2026-11-09 23:22: "finetune c0 control and then package that ... should be uploaded by today".
# C0 = TX_C0_h128_s42 (2x128, 3-epoch pretrain, batch 32, seed 42, train only, label 0.5 causal + 0.5 LA).
# Fine-tune = the 0.66505 recipe (R with H held out, lr 1e-4, 6-epoch cosine stopped after epoch 3), then package
# fine-tune epochs 2 and 3 as engine2 fp16 zips (EMA weights, full-sequence parity) + valzip on 16 H seqs.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
PY=../venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
L=runs/tx_20261109; mkdir -p $L
say() { echo "[$(date +%F' '%T)] $*" >> $L/ftc0_chain.log; }
INIT=runs/TX_C0_h128_s42_20261109_230350/checkpoints/epoch003.pt
say "START ftC0"
"$PY" -B ft_valid.py --init "$INIT" --fold H --lr 1e-4 --epochs 6 --stop-after 3 --name ftTX_C0_H \
  --no-export --base-cache none > $L/ftC0.log 2>&1
rc=$?; FT=$(ls -d runs/ftTX_C0_H_2* | sort | tail -1)
say "END ftC0 exit=$rc $(grep -oE 'epoch [0-9] eval[^:]*: WP [0-9.]*' $L/ftC0.log | tr '\n' ';')"
[ $rc -eq 0 ] || { say FTC0_DONE; exit 1; }
export CUDA_VISIBLE_DEVICES=-1
for EP in 2 3; do
  NAME=solc_TXC0_h128_ft${EP}_fp16; OUT=ready_zips/$NAME.zip
  "$PY" -B export_ckpt.py --ckpt "$FT/checkpoints/epoch00$EP.pt" --weights ema --calib none --engine engine2 --fp16-pkg \
    --name "exp_$NAME" >> $L/ftC0_pkg.log 2>&1
  E=$(ls -d runs/exp_${NAME}_2* | sort | tail -1)
  if grep -q "parity pass (<=1e-5): True" "$E/log.txt"; then
    cp "$E/candidate_c2.zip" "$OUT"; say "ep$EP zip $(ls -la $OUT | awk '{print $5}') bytes md5 $(md5sum $OUT | cut -c1-32)"
    echo "== valzip ep$EP" >> $L/ftC0_pkg.log
    "$PY" -B valzip.py "$OUT" "$FT" "$EP" --n 16 2>&1 | grep -v "seq .*done" >> $L/ftC0_pkg.log
    say "ep$EP valzip: $(grep -iE 'pass|fail|WP|max' $L/ftC0_pkg.log | tail -2 | tr '\n' ' ' | cut -c1-200)"
  else
    say "ep$EP PARITY FAILED ($E/log.txt)"
  fi
done
say FTC0_DONE
