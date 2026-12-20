#!/usr/bin/env bash
# Pod version of hybrid_cmd.sh: wait for GPU 0 to free up (D2's fine-tune done), then run the verified hybrid command on GPU 0.
cd /root/wnn_connectome_starterpack/next || exit 1
until grep -qE "END ftD2_H|END D2_s43 exit=[1-9]" runs/pod_chain.log 2>/dev/null; do sleep 20; done
echo "[$(date +%T)] GPU0 free (D2 lane done) -> hybrid on GPU0" >> runs/pod_chain.log
export CUDA_VISIBLE_DEVICES=0
bash hybrid_cmd.sh
