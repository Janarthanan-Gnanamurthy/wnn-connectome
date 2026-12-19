#!/usr/bin/env bash
# Parallel chunked upload of large files to a pod (for slow, latency-bound routes where one ssh stream is throttled):
# split into 32 MiB chunks read with dd, push P chunks at a time over separate ssh connections, re-push any chunk whose
# remote size is wrong, then concatenate on the pod and compare md5 with the local file.
# usage: bash upload_chunks.sh <host> <port> <known_hosts file> <remote dir> <parallel> <local file> [<local file> ...]
set -uo pipefail
HOST=$1; PORT=$2; KH=$3; RDIR=$4; PAR=$5; shift 5
SSH=(ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile="$KH"
     -o ConnectTimeout=30 -o ServerAliveInterval=30 -p "$PORT" "root@$HOST")
CH=32
for f in "$@"; do
  b=$(basename "$f"); size=$(stat -c %s "$f"); n=$(( (size + CH * 1048576 - 1) / (CH * 1048576) ))
  "${SSH[@]}" "mkdir -p /root/up_$b && rm -f /root/up_$b/*"
  echo "[$(date +%T)] $b: $size bytes in $n chunks, $PAR in parallel"
  for pass in 1 2 3 4; do
    want=$(for i in $(seq 0 $((n - 1))); do s=$((size - i * CH * 1048576)); [ $s -gt $((CH * 1048576)) ] && s=$((CH * 1048576)); echo "$i $s"; done)
    have=$("${SSH[@]}" "cd /root/up_$b && for p in part*; do [ -f \$p ] && echo \${p#part} \$(stat -c %s \$p); done" 2>/dev/null | sort -n)
    todo=$(join -v1 <(echo "$want" | sort -k1,1) <(echo "$have" | sort -k1,1) | awk '{print $1}'; \
           join <(echo "$want" | sort -k1,1) <(echo "$have" | sort -k1,1) | awk '$2 != $3 {print $1}')
    todo=$(echo "$todo" | grep -v '^$' | sort -n | uniq)
    [ -z "$todo" ] && break
    echo "[$(date +%T)]   pass $pass: $(echo "$todo" | wc -l) chunks to push"
    echo "$todo" | xargs -P "$PAR" -I{} sh -c "dd if='$f' bs=1M skip=\$(( {} * $CH )) count=$CH status=none | \
      ssh -i C:/Users/janag/Downloads/lium_ed25519 -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile='$KH' \
      -o ConnectTimeout=30 -o ServerAliveInterval=30 -p $PORT root@$HOST 'cat > /root/up_$b/part{}' || true"
  done
  lm=$(md5sum "$f" | cut -c1-32)
  rm_=$("${SSH[@]}" "cd /root/up_$b && cat \$(ls part* | sort -t t -k2 -n) > $RDIR/$b && md5sum $RDIR/$b | cut -c1-32 && rm -rf /root/up_$b")
  if [ "$lm" = "$rm_" ]; then echo "[$(date +%T)] $b OK md5 $lm"; else echo "[$(date +%T)] $b MD5 MISMATCH local $lm remote $rm_"; exit 1; fi
done
echo "[$(date +%T)] UPLOAD_DONE"
