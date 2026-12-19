#!/usr/bin/env bash
# Width round W384 + W352 (3x384 / 3x352 highway, LB-0.66505 recipe, 7-epoch pretrain + R fine-tune, e2 packaged).
# usage (Git bash on the laptop, after the user has created a 1x RTX 5090 pod):  bash go.sh <pod name> <host> <port>
# 1. boot_lvy.sh: dataset download, code + the two label files, launches pod_regA.sh (default LANES = W384, W352)
# 2. server-side safety net: the pod removes itself after 300 min whatever happens
# 3. finish_regA.sh (pull + md5, regA_report, all-valid eval, pod removal) and post_regA.sh (int4 zips + checks), detached
set -uo pipefail
POD=${1:?pod name}; HOST=${2:?host}; PORT=${3:?port}
N=/d/wnn_connectome_starterpack/next
cd "$N" || exit 1
RUN=pod_regA_$(date +%Y%m%d)
mkdir -p "runs/$RUN"
LABELS="trainBig2_causal_mean:trainBig2 trainLA_LAe2e_la:trainLA_LAe2e" CHAIN=pod_regA.sh RUN=$RUN \
  bash boot_lvy.sh "$PORT" "$HOST" "0" 2>&1 | tee "runs/$RUN/boot.log"
grep -q BOOT_DONE "runs/$RUN/boot.log" || { echo "boot failed (runs/$RUN/boot.log)"; exit 1; }
cp /c/Users/janag/.ssh/known_hosts_lium_lvy_$PORT /c/Users/janag/.ssh/known_hosts_lium_regA_$PORT
/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe rm "$POD" --in 300m -y --name-only 2>&1 | tee -a "runs/$RUN/boot.log"
nohup bash finish_regA.sh "$POD" "$HOST" "$PORT" "W384:7 W352:7" > "runs/$RUN/finish.out" 2>&1 < /dev/null &
nohup bash post_regA.sh "W384:384 W352:352" > "runs/$RUN/post.out" 2>&1 < /dev/null &
echo "GO_DONE: finisher + post started; logs runs/$RUN/{regA_chain.log,finish.log,post.log}"
