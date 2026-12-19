#!/usr/bin/env bash
# Lattice Latch finisher: runs the watcher written by boot_latch.sh (pulls the run dirs when the chain writes
# LVY_DONE), writes the local report (latch_report.py -> runs/pod_latch_<date>/RESULTS.md), then REMOVES the pod.
# Only start it if you want the pod removed automatically:
#   Start-Process -WindowStyle Hidden "C:\Program Files\Git\bin\bash.exe" -ArgumentList "/d/wnn_connectome_starterpack/next/finish_latch.sh <pod name> [<run dir>]"
POD=${1:?pod name (lium ps)}
N=/d/wnn_connectome_starterpack/next
D=${2:-$(ls -d $N/runs/pod_latch_2* 2>/dev/null | sort | tail -1)}
LIUM="/c/Users/janag/AppData/Roaming/Python/Python311/Scripts/lium.exe"
[ -f "$D/watch.sh" ] || { echo "no watcher in '$D' (run boot_latch.sh first)"; exit 1; }
note() { echo "[$(date +%F' '%T)] $*" >> "$D/finish.log"; }
note "finisher start (pod $POD)"
bash "$D/watch.sh"
n=$(ls -d $N/runs/ftLATCH_H_2* $N/runs/ftLATCHb_H_2* 2>/dev/null | wc -l)
if [ "$n" -lt 2 ] && ! grep -qE "FAILED|failed\)" "$D/lvy_chain.log" 2>/dev/null; then
  note "only $n/2 fine-tune run dirs after the pull -> one more pull attempt"
  bash "$D/watch.sh"
fi
cd "$N" && OMP_NUM_THREADS=4 ../venv/Scripts/python.exe -B latch_report.py --out "$D" >> "$D/finish.log" 2>&1 \
  && note "report written: $D/RESULTS.md" || note "report FAILED (run latch_report.py by hand)"
"$LIUM" rm "$POD" -y --name-only >> "$D/finish.log" 2>&1 && note "POD_REMOVED" || note "pod removal FAILED -- remove it by hand"
"$LIUM" ps >> "$D/finish.log" 2>&1
note "FINISH_DONE"
