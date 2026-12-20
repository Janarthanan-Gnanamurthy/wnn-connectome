#!/usr/bin/env bash
# Local watcher for pod gentle-raven-a4 (pod_iswap.sh). Pulls each lane's run dirs into next/runs/ when
# LANE_<tag>_DONE appears, the pod logs + all-valid results into runs/pod_iswap_20261111/podlogs/ at ISWAP_DONE.
# Never removes the pod (the user decides). Log: runs/pod_iswap_20261111/pull.log (PULL_DONE at the end).
set -uo pipefail
cd /d/wnn_connectome_starterpack/next || exit 1
K=C:/Users/janag/Downloads/lium_ed25519; KH=C:/Users/janag/.ssh/known_hosts_lium_iswap_40050
SSH="ssh -i $K -o IdentitiesOnly=yes -o BatchMode=yes -o UserKnownHostsFile=$KH -o ConnectTimeout=30 -o ServerAliveInterval=30 -p 40050 root@45.13.107.249"
P=/root/wnn_connectome_starterpack/next
D=runs/pod_iswap_20261111; L=$D/pull.log
mkdir -p $D/podlogs
say() { echo "[$(date +%F' '%T)] $*" >> $L; }
declare -A got
pull_tag() {
  local tag=$1 dirs d ok=1
  dirs=$($SSH "cd $P && ls -d runs/ISW_${tag}_s42_2* runs/ftISW_${tag}_H_2* 2>/dev/null") || return 1
  [ -z "$dirs" ] && return 1
  for d in $dirs; do
    $SSH "cd $P && tar cf - $d" | tar xf - || ok=0
    rm=$($SSH "cd $P && find $d -type f | sort | xargs md5sum" | md5sum | cut -c1-12)
    lo=$(find $d -type f | sort | xargs md5sum | md5sum | cut -c1-12)
    [ "$rm" = "$lo" ] && say "pulled $d (md5 ok)" || { say "pulled $d MD5 MISMATCH"; ok=0; }
  done
  return $((1 - ok))
}
say "WATCH_START"
while true; do
  $SSH "cat $P/runs/iswap_chain.log" > $D/podlogs/iswap_chain.log.tmp 2>/dev/null && mv $D/podlogs/iswap_chain.log.tmp $D/podlogs/iswap_chain.log
  for tag in S320 S320F S416 S416F; do
    if [ -z "${got[$tag]:-}" ] && grep -q "LANE_${tag}_DONE" $D/podlogs/iswap_chain.log 2>/dev/null; then
      pull_tag $tag && { got[$tag]=1; say "PULLED_$tag"; } || say "PULL_FAILED_$tag (retry next round)"
    fi
  done
  if grep -q ISWAP_DONE $D/podlogs/iswap_chain.log 2>/dev/null; then
    for tag in S320 S320F S416 S416F; do [ -z "${got[$tag]:-}" ] && pull_tag $tag && got[$tag]=1 && say "PULLED_$tag (late)"; done
    $SSH "cd $P && tar cf - runs/allvalid_iswap runs/allvalid_iswap.out runs/iswap_chain.log runs/build_a6.log runs/lab_*.log runs/pre_*.log runs/ft_*.log labels/*_log.txt 2>/dev/null" | tar xf - -C $D/podlogs
    say "pod logs + all-valid results pulled"
    say "PULL_DONE"
    exit 0
  fi
  sleep 180
done
