#!/usr/bin/env bash
# Local watcher for ROUND 5 (pod_teach.sh). Every pass: chain + step logs, metrics/config/log of every T_/D_/ft_ run,
# each teacher's H predictions, each fine-tune's epoch-3 and epoch-6 H predictions (+ groups) once.
# After TEACH_DONE: one final pass, then the fine-tune checkpoints (epochs 3 and 6) and the teacher checkpoints.
# usage: pull_teach.sh <port> <host> <known_hosts_file> <local_dir>
PORT=${1:?port}; HOST=${2:?host}; KH=${3:?known_hosts file}; D=${4:?local dir}
K=/c/Users/janag/Downloads/lium_ed25519
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST"
R=/root/wnn_connectome_starterpack/next_qr/runs
mkdir -p "$D"
cd "$D" || exit 1
fetch() {   # fetch <path relative to R> : once, atomically
  local f=$1
  [ -s "$f" ] && return 0
  mkdir -p "$(dirname "$f")"
  $SSH "cat $R/$f" > "$f.part" 2>/dev/null && [ -s "$f.part" ] && mv "$f.part" "$f" || rm -f "$f.part"
}
final=0
while true; do
  $SSH "cd $R && tar cf - teach_chain.log pod_teach.out teach_*.log \$(ls -d T_*_2* D_*_2* ft_*_2* 2>/dev/null | sed 's|\$|/metrics.jsonl|') \$(ls -d T_*_2* D_*_2* ft_*_2* 2>/dev/null | sed 's|\$|/config.json|') \$(ls -d T_*_2* D_*_2* ft_*_2* 2>/dev/null | sed 's|\$|/log.txt|') 2>/dev/null" 2>/dev/null | tar xf - 2>/dev/null
  for f in $($SSH "cd $R && ls T_*_2*/oof/teacher_epoch05_pred_fp16.npy T_*_2*/oof/groups.npy ft_*_2*/oof/ema_epoch03_pred.npy ft_*_2*/oof/ema_epoch06_pred.npy ft_*_2*/oof/groups.npy 2>/dev/null"); do
    fetch "$f"
  done
  echo "[$(date +%T)] pass: $(grep -c ' END .* exit=0' teach_chain.log 2>/dev/null) steps ok, $(ls -1 */oof/*.npy 2>/dev/null | wc -l) oof files local" >> pull.log
  [ $final -eq 1 ] && break
  grep -q TEACH_DONE teach_chain.log 2>/dev/null && final=1 && continue
  sleep 300
done
for f in $($SSH "cd $R && ls ft_*_2*/checkpoints/epoch003.pt ft_*_2*/checkpoints/epoch006.pt T_*_2*/checkpoints/epoch005.pt T_*_2*/checkpoints/teacher_epoch005.pt 2>/dev/null"); do
  fetch "$f"
done
echo "[$(date +%T)] PULL_DONE" >> pull.log
