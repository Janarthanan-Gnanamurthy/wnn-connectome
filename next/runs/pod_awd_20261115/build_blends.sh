#!/usr/bin/env bash
# 2026-11-15 last hours: two-member 50/50 blends in the format of the public-best pair (engine3 int8 + int4 WX/RH/GATE,
# vpemu engine):   ENS2_BT320_M1 = LB-best 3x320 ft e2 + M1 (metric-exact pretrain) ft e2
#                  ENS2_HS2_M1   = HS2 two-speed ft e2    + M1 ft e2
# For each: package_ensemble (engine2 fp16, 1 check group) -> make_e3_zip --q8 --q4=WX,RH,GATE -> swap_engine vpemu ->
# engine on all 256 H sequences (WP + agreement with the torch blend of the members' saved H predictions).
# Then one pinned timing run of both against the public pair zip, W384 and S416. Log: build_blends.log
set -uo pipefail
N=/d/wnn_connectome_starterpack/next
PY=/d/wnn_connectome_starterpack/venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8 CUDA_VISIBLE_DEVICES=-1
cd "$N" || exit 1
BEST=runs/ftDBT_L3H320_H_20261108_012924
HS2=runs/ftDHS_HS2_H_20261109_000646
M1=runs/ftDMET_M1_H_20261112_215932
zips=()
build() {   # name runA runB
  local name=$1 a=$2 b=$3
  local out=ready_zips/solc_${name}_e3q8q4wrg_vpemu.zip
  echo "===== $name: $a + $b"
  rm -f "ready_zips/solc_${name}_e3q8q4wrg.zip" "$out"
  "$PY" -B package_ensemble.py --ckpts "$a/checkpoints/epoch002.pt" "$b/checkpoints/epoch002.pt" --fp16 --name "$name" \
    --engine engine2 --check-groups 1 2>&1 | grep -E "member |m[01] w=|wrote|max\|C ensemble|Traceback|Error" | cut -c1-200
  local e; e=$(ls -d runs/ensemble_${name}_2* | sort | tail -1)
  [ -f "$e/candidate_c.zip" ] || { echo "BUILD_FAILED $name (ensemble package)"; return 1; }
  "$PY" -B engine3/make_e3_zip.py "$e/candidate_c.zip" "ready_zips/solc_${name}_e3q8q4wrg.zip" --q8 --q4=WX,RH,GATE 2>&1 | tail -2 | cut -c1-200
  "$PY" -B engine3/swap_engine.py "ready_zips/solc_${name}_e3q8q4wrg.zip" engine3/gru_engine_vpemu.c "$out" || { echo "BUILD_FAILED $name (swap)"; return 1; }
  rm -f "ready_zips/solc_${name}_e3q8q4wrg.zip"
  local d; d=$(mktemp -d); (cd "$d" && unzip -q "$N/$out")
  "$PY" -B engine_eval.py "$(cygpath -w "$d")" i8 "$a" 2 --out "runs/pod_awd_20261115/${name}_H.npy" 2>&1 | grep -E "^engine|^i8:" | cut -c1-220
  "$PY" -B - "$name" "$a" "$b" <<'PYEOF'
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r"D:\wnn_connectome_starterpack\next")
import nextlib as NL
name, a, b = sys.argv[1:4]
G = np.load(Path(a) / "oof/groups.npy")
T = (np.load(Path(a) / "oof/ema_epoch02_pred.npy").astype(np.float64) + np.load(Path(b) / "oof/ema_epoch02_pred.npy").astype(np.float64)) / 2
E = np.load(f"runs/pod_awd_20261115/{name}_H.npy").astype(np.float64)
rd = NL.SeqReader(); Y, S = [], []
for g in G:
    _, y, s = rd.read("valid", int(g)); Y.append(np.clip(y, -2, 2)); S.append(s)
Y = np.stack(Y).astype(np.float64); S = np.stack(S)
def wp(P):
    r = []
    for j in range(2):
        y, p = Y[S][:, j], np.clip(P[S][:, j], -2, 2); w = np.abs(y); W = w.sum(); my, mp = (w*y).sum()/W, (w*p).sum()/W
        r.append((w*(y-my)*(p-mp)).sum()/np.sqrt((w*(y-my)**2).sum()*(w*(p-mp)**2).sum()))
    return float(np.mean(r))
E = E.reshape(T.shape) if E.shape != T.shape else E
print(f"BLEND_CHECK {name}: engine zip WP on 256 H {wp(E):.5f} | torch blend {wp(T):.5f} | diff {wp(E)-wp(T):+.5f} | mean |engine - torch| on scored rows {np.abs(E-T)[S].mean():.4f}")
PYEOF
  md5sum "$out"; ls -la "$out" | awk '{print $5, $NF}'
  zips+=("$out")
}
build ENS2_BT320_M1 "$BEST" "$M1"
build ENS2_HS2_M1 "$HS2" "$M1"
echo "===== timing (pinned): public pair (real 42 min typical / 55m16s slow host), W384 (34m46s), S416 (39m17s)"
"$PY" -B time_zips.py ready_zips/solc_ENS2_BT320_HS2_e3q8q4wrg_vpemu.zip 42.0 ready_zips/solc_RA_W384_ft2_e3q4wrg_vpemu.zip \
  ready_zips/solc_ISW_S416_ft2_e3q8q4wrg_vpemu.zip "${zips[@]}" 2>&1 | tail -8 | cut -c1-200
echo "BUILD_BLENDS_DONE"
