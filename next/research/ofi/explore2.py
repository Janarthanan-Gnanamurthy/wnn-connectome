"""Is each 11-column book group a fixed linear mix of the 11 levels? Per group (i0/i1 x bid/ask x price/volume), on the
rows where the group changes: SVD of the row-to-row change (share of the first component), the change norm in tick
units, and whether the first direction is the same in every sequence (|cos| between sequences)."""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

np.set_printoptions(linewidth=200, precision=3, suppress=True)
vc = NL.valid_classes()
R = NL.SeqReader()
GROUPS = {"i0 bid p": slice(0, 11), "i0 ask p": slice(11, 22), "i0 bid v": slice(22, 33), "i0 ask v": slice(33, 44),
          "i1 bid p": slice(52, 63), "i1 ask p": slice(63, 74)}
dirs = {k: [] for k in GROUPS}
for cls in (3, 0, 1):
    for g in np.flatnonzero(vc == cls)[:3]:
        X, Y, S = R.read("valid", int(g))
        u = NL.UNITS[cls]
        print(f"\n=== seq {g} class {cls} unit {u}")
        for k, sl in GROUPS.items():
            D = np.diff(X[:, sl].astype(np.float64), axis=0)
            D = D[np.abs(D).sum(1) > 0]
            s = np.linalg.svd(D, compute_uv=False)
            _, _, vt = np.linalg.svd(D, full_matrices=False)
            dirs[k].append(vt[0])
            share = s ** 2 / (s ** 2).sum()
            nrm = np.linalg.norm(D, axis=1)
            q = np.quantile(nrm, [0.1, 0.5, 0.9])
            print(f"{k}: changed rows {len(D) / 19999:.3f} | SV share {share[:4]} | |d| q10/50/90 {q} "
                  f"(/u {q / u})")
print("\n|cos| of the first change direction between sequences (rows/cols = the 9 sequences above)")
for k, v in dirs.items():
    V = np.array(v)
    print(k); print(np.abs(V @ V.T))
