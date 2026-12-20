"""Eyeball the structure: per hold (marker to marker) the i0 price code, the targets in units, spread, scored rows."""
import sys, io
from collections import Counter
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
vc = NL.valid_classes(); U = NL.UNITS[3]
print("UNITS", NL.UNITS, "A6", NL.A6_COL_RAW, "marker", NL.MARKER_VALUE, "warmup", NL.WARMUP)
seqs = np.flatnonzero(vc == 3)[:3]
reader = NL.SeqReader()
MASK = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
for g in seqs:
    X, Y, third = reader.read("valid", int(g))
    X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float64)
    sc = np.asarray(MASK[g]).astype(bool)
    print(f"\n=== valid seq {g}: X {X.shape} Y {Y.shape} third {type(third).__name__} scored rows {sc.sum()}")
    P = np.round(X[:, 0:22], 4)
    mk = np.abs(X[:, NL.A6_COL_RAW] - np.float32(NL.MARKER_VALUE)) < np.float32(NL.MARKER_TOL)
    starts = np.flatnonzero(mk)
    keys = [P[i].tobytes() for i in range(len(P))]
    cnt_all = Counter(keys); ids = {k: i for i, (k, _) in enumerate(cnt_all.most_common())}
    print("rows:", len(P), "markers:", len(starts), "distinct price states over all rows:", len(cnt_all),
          "top shares:", [round(c / len(P), 3) for _, c in cnt_all.most_common(8)])
    cm = Counter(ids[keys[i]] for i in starts); print("state ids on marker rows:", cm.most_common(8))
    cn = Counter(ids[keys[i]] for i in np.flatnonzero(~mk)); print("state ids on non-marker rows:", cn.most_common(8))
    lv = np.round(Y / U).astype(int)
    # does the target change off-marker?
    ch = np.flatnonzero((np.diff(lv, axis=0) != 0).any(1)) + 1
    print("target-change rows:", len(ch), "of which marker rows:", int(mk[ch].sum()))
    print("hold#  row  len  code  nonmarker-codes-in-hold  t0 t1  spread  scored_rows_in_hold")
    for h in range(40, 100):
        s0, s1 = starts[h], starts[h + 1]
        inner = Counter(ids[keys[i]] for i in range(s0 + 1, s1))
        print(f"{h:4d} {s0:6d} {s1 - s0:4d}  c{ids[keys[s0]]:<3d} {dict(inner.most_common(3))!s:28s} {lv[s0,0]:3d} {lv[s0,1]:3d}   S={-(lv[s0,0]+lv[s0,1])}   {int(sc[s0:s1].sum())}")
