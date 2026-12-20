"""WP per tick class x target (t0 / t1) on H for saved H prediction files. usage: python split_targets.py LABEL=PRED.npy ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

cls = np.load(Path(__file__).resolve().parent / "folds/valid_unit_class.npy")
specs = [a.split("=", 1) for a in sys.argv[1:]]
G = np.load(Path(specs[0][1]).parent / "groups.npy")
rd = NL.SeqReader()
Y, S = [], []
for g in G:
    _, y, s = rd.read("valid", int(g))
    Y.append(np.clip(y, -2, 2)); S.append(s)
Y = np.stack(Y).astype(np.float64); S = np.stack(S); C = cls[G]


def wp1(y, p):
    w = np.abs(y); W = w.sum(); my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())


groups = [("fine", C == 0), ("u241", C == 1), ("u469", C == 2), ("coarse", C == 3), ("non-fine", C != 0)]
print(" " * 26 + "".join(f"{n + ' ' + t:>14s}" for n, _ in groups for t in ("t0", "t1")))
for lab, f in specs:
    assert (np.load(Path(f).parent / "groups.npy") == G).all(), f
    P = np.clip(np.load(f).astype(np.float64), -2, 2)
    line = f"{lab:26s}"
    for _, sel in groups:
        rows = S & sel[:, None]
        for j in range(2):
            line += f"{wp1(Y[rows][:, j], P[rows][:, j]):14.4f}"
    print(line, flush=True)
