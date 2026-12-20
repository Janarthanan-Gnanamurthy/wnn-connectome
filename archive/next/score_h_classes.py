"""Total / non-fine / coarse WP on H of saved H prediction files (oof/ema_epochNN_pred.npy, full 20k-row H sequences).
Targets + scored mask via nextlib.SeqReader (official mask, warm-up rows off). Runs anywhere the toolkit + dataset are.
usage (from next/): python score_h_classes.py <pred.npy> [<pred.npy> ...]   (groups.npy is read next to each file)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

cls_all = np.load(Path(__file__).resolve().parent / "folds/valid_unit_class.npy")
cache = {}


def truth(groups):
    key = tuple(int(g) for g in groups)
    if key not in cache:
        rd = NL.SeqReader()
        Ys, Ss = [], []
        for g in key:
            _, Y, S = rd.read("valid", g)
            Ys.append(np.clip(Y, -2, 2)); Ss.append(S)
        cache[key] = (np.stack(Ys), np.stack(Ss))
    return cache[key]


def wp(Y, P, sel):
    out = []
    for j in range(2):
        y = Y[sel][..., j].astype(np.float64); p = np.clip(P[sel][..., j], -2, 2).astype(np.float64)
        w = np.abs(y); W = w.sum(); my, mp = (w * y).sum() / W, (w * p).sum() / W
        out.append((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))
    return float(np.mean(out))


for f in sys.argv[1:]:
    f = Path(f)
    G = np.load(f.parent / "groups.npy")
    Y, S = truth(G)
    P = np.load(f).astype(np.float32)
    C = cls_all[G]
    rows = S.copy()
    nf = rows & (C != 0)[:, None]; co = rows & (C == 3)[:, None]
    print(f"{f.parent.parent.name[:24]:24s} {f.stem[4:11]}  all {wp(Y, P, rows):.5f}  non-fine {wp(Y, P, nf):.5f}  coarse {wp(Y, P, co):.5f}", flush=True)
