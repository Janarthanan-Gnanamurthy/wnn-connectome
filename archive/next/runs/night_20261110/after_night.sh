#!/usr/bin/env bash
# After night_chain.sh finishes (NIGHT_DONE): re-run the int4 PTQ probe (its first run crashed on a group-size assert) on
# the then-free GPU and log into the same chain log (INT4_RERUN rc=...), then AFTER_DONE.
cd /d/wnn_connectome_starterpack/next || exit 1
L=runs/night_20261110
say() { echo "[$(date +%F' '%T)] $*" >> "$L/chain.log"; }
until grep -q NIGHT_DONE "$L/chain.log" 2>/dev/null; do sleep 60; done
sleep 30
PYTHONIOENCODING=utf-8 ../venv/Scripts/python.exe -B int4_probe.py --out runs/int4_probe_20261110.json > "$L/int4_probe2.out" 2>&1
say "INT4_RERUN rc=$? :: $(grep -E '^(int|fp32)' "$L/int4_probe2.out" | awk -F'  ' '{print $1, $2, $3}' | tr '\n' ';')"
say "AFTER_DONE"
