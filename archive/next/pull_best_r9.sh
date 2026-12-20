#!/usr/bin/env bash
# 2026-11-12 (user: "pull the best model to laptop and stop the pod after finetune"): targeted pull of the candidate
# models from cosmic-wolf-f5 (epoch-2 fine-tune checkpoints + their H predictions + small run files; P75/M1 epoch-7
# pretrains), per-file md5 check, then lium rm. Run from Git bash on the laptop.
set -uo pipefail
KH=/c/Users/janag/.ssh/known_hosts_lium_r3_40500
SSH="ssh -i /c/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p 40500 root@cryptodata.go.ro"
LIUM=/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe
P=/root/wnn_connectome_starterpack/next
N=/d/wnn_connectome_starterpack/next
cd "$N" || exit 1
LIST=$($SSH "cd $P; for pat in ftDMET_M1_H ftDPT_P75_H ftDPT_P75_lr5e5_H ftDPT_P75_lr3e5_H; do d=\$(ls -d runs/\${pat}_2* | sort | tail -1); for f in config.json log.txt metrics.jsonl summary.json split.json checkpoints/epoch002.pt oof/ema_epoch02_pred.npy oof/groups.npy; do [ -f \$d/\$f ] && echo \$d/\$f; done; done; for pat in DPT_P75_s42 DMET_M1_s42; do d=\$(ls -d runs/\${pat}_2* | sort | tail -1); for f in config.json log.txt metrics.jsonl checkpoints/epoch007.pt; do [ -f \$d/\$f ] && echo \$d/\$f; done; done")
echo "$LIST" | wc -l
s=$(date +%s)
$SSH "cd $P && tar cf - $(echo $LIST)" | tar xf - -C "$N" || { echo "PULL_FAILED (tar)"; exit 1; }
echo "pulled in $(( $(date +%s) - s )) s"
bad=0
for f in $LIST; do
  rm_=$($SSH "md5sum $P/$f" | cut -c1-32); lo=$(md5sum "$N/$f" | cut -c1-32)
  [ "$rm_" = "$lo" ] || { echo "MD5 MISMATCH $f"; bad=1; }
done
if [ $bad -eq 0 ]; then
  echo "ALL_MD5_OK ($(echo "$LIST" | wc -l) files)"
  PYTHONIOENCODING=utf-8 PYTHONUTF8=1 NO_COLOR=1 TERM=dumb "$LIUM" rm cosmic-wolf-f5 -y && echo "POD_REMOVED cosmic-wolf-f5" || echo "POD_KEPT (lium rm failed)"
else
  echo "POD_KEPT: md5 mismatch"
fi
