"""Follow-up to i1_leadlag_test.py: the two strongest i1 features (x_i1_since_i0_move, in-sample |corr| 0.113 with the
error; i1_act 0.090) tested as plain LINEAR corrections, cross-fitted over H halves (no trees, so no overfitting room).
Also a per-sequence-demeaned version (removes sequence-level drift, the usual reason in-sample corr does not transfer)."""
import io, random, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(__file__).resolve().parent; sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
P = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)
fs, ps, ys, sq, cl = [], [], [], [], []
rd = NL.SeqReader()
for i, g in enumerate(H):
    X = np.asarray(rd.read("valid", int(g))[0], np.float64)
    out = []
    for base in (0, 52):
        mid = (X[:, base] + X[:, base + 11]) / 2; dm = np.diff(mid, prepend=mid[0])
        s = pd.Series(np.abs(dm)).ewm(span=1024, adjust=False).mean().to_numpy() + 1e-6
        out.append((dm, s))
    (dm0, s0), (dm1, s1) = out
    last0 = np.maximum.accumulate(np.where(dm0 != 0, np.arange(T), 0))
    cum1 = np.cumsum(dm1 / s1); x1 = cum1 - cum1[last0]
    act1 = pd.Series((dm1 != 0).astype(float)).ewm(span=256, adjust=False).mean().to_numpy()
    rows = np.flatnonzero(M[i])
    f = np.stack([x1, act1], 1)[rows]
    fs.append(f); ps.append(np.clip(P[i, rows], -2, 2)); ys.append(np.clip(Y[i, rows], -2, 2))
    sq.append(np.full(len(rows), i)); cl.append(np.full(len(rows), VC[i]))
F, Pp, Yy, Sq, Cl = (np.concatenate(z) for z in (fs, ps, ys, sq, cl))
W = np.abs(Yy); half = Sq % 2 == 0; Rr = Yy - Pp; NF = Cl != 0
def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum())
def wp(q, sel=None):
    sel = np.ones(len(Yy), bool) if sel is None else sel
    return float(np.mean([wcorr(q[sel, k], Yy[sel, k], W[sel, k]) for k in (0, 1)]))
base, bnf = wp(Pp), wp(Pp, NF)
# demeaned within sequence (causal running mean would be stricter; full-seq mean is an optimistic upper bound)
Fd = F.copy()
for g in range(256):
    r = Sq == g; Fd[r] -= F[r].mean(0)
for name, j, FF in (("x_i1_since_i0_move", 0, F), ("i1_act", 1, F), ("x_i1_since_i0_move demeaned (non-causal UB)", 0, Fd)):
    corr = np.zeros_like(Pp); coefs = []
    for k in (0, 1):
        for tr, te in ((half, ~half), (~half, half)):
            x, r, w = FF[tr, j], Rr[tr, k], W[tr, k] + 1e-3
            xm, rm = (w * x).sum() / w.sum(), (w * r).sum() / w.sum()
            b = (w * (x - xm) * (r - rm)).sum() / (w * (x - xm) ** 2).sum()
            coefs.append(b); corr[te, k] = b * (FF[te, j] - xm)
    line = f"{name:44s} coefs(k0 h1,h2 | k1 h1,h2) " + " ".join(f"{c:+.4f}" for c in coefs) + " |"
    for a in (0.5, 1.0):
        q = Pp + a * corr
        line += f" x{a}: all {wp(q) - base:+.5f} NF {wp(q, NF) - bnf:+.5f}"
    print(line)
