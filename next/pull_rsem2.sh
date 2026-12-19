#!/usr/bin/env bash
# Local: copy round-2 results from the 5090 pod as they appear (logs, metrics, configs every pass; each fine-tune
# prediction file once; the best-looking fine-tune checkpoints at the end). Stops after RSEM2_DONE + a final pass.
K=/c/Users/janag/Downloads/lium_ed25519
KH=/c/Users/janag/.ssh/known_hosts_lium_zesty
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p 40020 root@90.95.14.255"
R=/root/wnn_connectome_starterpack/next/runs
D=/d/wnn_connectome_starterpack/next/runs/pod_rsem2_20261028
mkdir -p "$D"
cd "$D" || exit 1
final=0
while true; do
  $SSH "cd $R && tar cf - *.log rsem2_chain.log \$(ls -d RSEM_T6* CTRL_D256_2* ftRSEM_T6* ftCTRL_H* 2>/dev/null | sed 's|\$|/metrics.jsonl|') \$(ls -d RSEM_T6* CTRL_D256_2* ftRSEM_T6* ftCTRL_H* 2>/dev/null | sed 's|\$|/config.json|') 2>/dev/null" 2>/dev/null | tar xf - 2>/dev/null
  for f in $($SSH "cd $R && ls ft*/oof/ema_epoch0*_pred.npy 2>/dev/null"); do
    [ -s "$f" ] && continue
    mkdir -p "$(dirname "$f")"
    $SSH "cat $R/$f" > "$f.part" 2>/dev/null && mv "$f.part" "$f"
  done
  echo "[$(date +%T)] pass done, $(ls -1 ft*/oof/*.npy 2>/dev/null | wc -l) oof files local" >> pull.log
  [ $final -eq 1 ] && break
  grep -q RSEM2_DONE rsem2_chain.log 2>/dev/null && final=1 && continue
  sleep 240
done
# best checkpoints: per fine-tune, the epoch with the highest H in its metrics
for d in $(ls -d ft*/ 2>/dev/null); do
  d=${d%/}
  ep=$(/d/wnn_connectome_starterpack/venv/Scripts/python.exe -c "import json,sys; m=[json.loads(l) for l in open(sys.argv[1])]; print(max(m, key=lambda r: r['wp'])['epoch'])" "$d/metrics.jsonl" 2>/dev/null)
  [ -n "$ep" ] || continue
  f=$(printf "%s/checkpoints/epoch%03d.pt" "$d" "$ep")
  mkdir -p "$d/checkpoints"
  $SSH "cat $R/$f" > "$f.part" 2>/dev/null && mv "$f.part" "$f"
done
echo "[$(date +%T)] PULL_DONE" >> pull.log
