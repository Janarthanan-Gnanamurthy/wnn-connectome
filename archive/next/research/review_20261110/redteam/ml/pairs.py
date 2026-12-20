"""Joint distribution of (t0, t1) in ticks, scored vs unscored, per class (valid; y/mask mmaps). CPU."""
import sys, io
from pathlib import Path
from collections import Counter
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); T = 20000
Y = np.load(NEXT / "cache" / "y.npy", mmap_mode="r"); M = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
VC = np.load(NEXT / "folds" / "valid_unit_class.npy"); U = [0.12543, 0.24133, 0.46854, 0.65687]
rng = np.random.default_rng(5); names = ["fine", "u241", "u469", "coarse"]
for c in (3, 2, 1, 0):
    seqs = rng.choice(np.flatnonzero(VC == c), 120, replace=False)
    cs, cu = Counter(), Counter(); wsum = Counter(); res = []
    for g in seqs:
        y = np.asarray(Y[g, 99:], np.float64); m = np.asarray(M[g, 99:]).astype(bool)
        k = np.round(y / U[c]).astype(int); res.append(np.abs(y / U[c] - k).max())
        key = k[:, 0] * 1000 + k[:, 1]
        a, b = np.unique(key[m], return_counts=True); cs.update(dict(zip(a.tolist(), b.tolist())))
        a, b = np.unique(key[~m], return_counts=True); cu.update(dict(zip(a.tolist(), b.tolist())))
    ts, tu = sum(cs.values()), sum(cu.values())
    print(f"\n== {names[c]} (unit {U[c]}): max rounding residual {max(res):.4f}; scored rows {ts}, unscored {tu}")
    print("   (t0,t1) ticks : share of scored / share of unscored / P(scored)   | metric weight share t0, t1 (clipped) among scored")
    def dec(key):
        a = int(np.round(key / 1000)); return a, key - a * 1000
    W0 = sum(min(abs(dec(k)[0]) * U[c], 2) * v for k, v in cs.items()); W1 = sum(min(abs(dec(k)[1]) * U[c], 2) * v for k, v in cs.items())
    for key, v in sorted(cs.items(), key=lambda kv: -kv[1])[:22]:
        a, b = dec(key)
        print(f"   ({a:+d},{b:+d}) : {v/ts:.4f} / {cu.get(key,0)/tu:.4f} / {v/(v+cu.get(key,0)):.3f}   | {min(abs(a)*U[c],2)*v/W0:.3f} {min(abs(b)*U[c],2)*v/W1:.3f}")
    print("   top unscored states:", [(dec(k), round(v / tu, 4), round(cs.get(k, 0) / (cs.get(k, 0) + v), 3)) for k, v in sorted(cu.items(), key=lambda kv: -kv[1])[:10]])
