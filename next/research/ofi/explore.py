"""Book layout of the anonymised i0 / i1 columns: per column the value range, step size, how often it moves, and how
its changes line up with the other columns, on one coarse and one fine valid sequence."""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

np.set_printoptions(linewidth=200, precision=4, suppress=True)
vc = NL.valid_classes()
R = NL.SeqReader()
for cls in (3, 0):
    g = int(np.flatnonzero(vc == cls)[0])
    X, Y, S = R.read("valid", g)
    print(f"\n=== valid seq {g} class {cls} (unit {NL.UNITS[cls]})")
    for base, name in ((0, "i0"), (52, "i1")):
        P, V = X[:, base:base + 22], X[:, base + 22:base + 44]
        print(f"-- {name} price-like p0..p21: row 0..2 / mean / std / frac rows changed / median |step| when changed")
        print(P[:3]); print(P.mean(0)); print(P.std(0))
        dP = np.diff(P, axis=0)
        print((dP != 0).mean(0))
        print(np.array([np.median(np.abs(d[d != 0])) if (d != 0).any() else 0 for d in dP.T]))
        print(f"-- {name} volume-like v0..v21: row 0..2 / mean / std / min")
        print(V[:3]); print(V.mean(0)); print(V.std(0)); print(V.min(0))
        print(f"-- {name} trades dp0..3 dv0..3 rows 0..4, frac nonzero")
        T = X[:, base + 44:base + 52]
        print(T[:5]); print((T != 0).mean(0))
    print("-- a0..a7 rows 0..2, mean, std"); print(X[:3, 104:]); print(X[:, 104:].mean(0)); print(X[:, 104:].std(0))
    print("-- targets t0 t1 rows 99..104, frac nonzero", Y[99:105].ravel(), (Y[99:] != 0).mean(0))
