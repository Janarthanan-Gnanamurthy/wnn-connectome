#!/usr/bin/env bash
# Local: wait for the LA50 teacher run to finish, upload its checkpoint (student + teacher + run metadata) to the Lium pod,
# and signal the pod's D3 lane with LA50_READY.
set -uo pipefail
cd /d/wnn_connectome_starterpack/next
LOG=runs/phaseC_chain.log
say() { echo "[$(date +%T)] $*" >> "$LOG"; }
K=/c/Users/janag/Downloads/lium_ed25519
SSH="ssh -i $K -o BatchMode=yes -o IdentitiesOnly=yes -o ServerAliveInterval=30 -p 20310 root@64.247.206.195"
say "push_la50: waiting for LA50 to finish (D3 moved to the pod)"
until grep -qE "\] done$|Traceback" runs/phaseC_LA50.log 2>/dev/null; do sleep 15; done
grep -q Traceback runs/phaseC_LA50.log && { say "LA50 FAILED"; exit 1; }
R=$(ls -d runs/LA50e2e_s45_2* | sort | tail -1)
say "END LA50 (done); uploading $R to the pod"
tar cf - "$R/config.json" "$R/split.json" "$R/summary.json" "$R/checkpoints/epoch005.pt" "$R/checkpoints/teacher_epoch005.pt" \
  | $SSH 'tar xf - --no-same-owner -C /root/wnn_connectome_starterpack/next && touch /root/wnn_connectome_starterpack/next/LA50_READY && echo ok' \
  >> "$LOG" 2>&1
say "push_la50: upload exit=$? (LA50_READY set on the pod)"
