"""In-sample permutation test of 'optimize_donchian' (CPU, 2 threads).
Statistic: the best |weighted corr| between any Donchian feature (26 i0 price columns x N {16,64,256,1024} x {pos, brk})
and LB-best's error (y - p), per target, on H scored rows -- i.e. what an in-sample optimiser would pick.
Null: the same optimisation after circularly shifting each sequence's error series by a random offset (keeps all
autocorrelation and per-sequence structure, breaks the feature-error alignment). 40 shifts.
Also the same statistic for the TARGET itself (does a Donchian rule predict y at all, before the model?)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

H = list(NL.heldout_groups())
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
COLS = list(range(0, 22)) + list(range(44, 48))
WINS = (16, 64, 256, 1024)
reader = NL.SeqReader()
F_l, R_l, Y_l, idx_l = [], [], [], []
start = 0
for i, g in enumerate(H):
    X = np.asarray(reader.read("valid", int(g))[0], np.float32)
    rows = np.flatnonzero(M[i])
    df = pd.DataFrame(X[:, COLS])
    feats = []
    for j in range(len(COLS)):
        s = df.iloc[:, j]
        for w in WINS:
            hi = s.shift(1).rolling(w, min_periods=2).max().to_numpy()
            lo = s.shift(1).rolling(w, min_periods=2).min().to_numpy()
            x = s.to_numpy()
            rng = hi - lo
            pos = np.clip(np.where(rng > 1e-9, (x - lo) / np.where(rng > 1e-9, rng, 1) - 0.5, 0.0), -1.5, 1.5)
            feats.append(np.nan_to_num(pos[rows]))
            feats.append(np.nan_to_num(np.where(x > hi, 1.0, np.where(x < lo, -1.0, 0.0))[rows]))
    F_l.append(np.stack(feats, 1).astype(np.float32))
    yy = np.clip(Y[i, rows], -2, 2)
    R_l.append(yy - np.clip(P[i, rows], -2, 2)); Y_l.append(yy)
    idx_l.append((start, start + len(rows))); start += len(rows)
F = np.concatenate(F_l); R = np.concatenate(R_l); Yy = np.concatenate(Y_l)
del F_l
W = np.abs(Yy)
Fz = (F - F.mean(0)) / (F.std(0) + 1e-9)


def best_abs_corr(target, w):
    """max over features of |weighted corr(feature, target)| (vectorised)."""
    sw = w.sum()
    tm = (w * target).sum() / sw
    tc = target - tm
    fm = (w[:, None] * Fz).sum(0) / sw
    cov = (w[:, None] * (Fz - fm) * tc[:, None]).sum(0)
    vf = (w[:, None] * (Fz - fm) ** 2).sum(0)
    vt = (w * tc ** 2).sum()
    c = cov / np.sqrt(vf * vt + 1e-12)
    return float(np.nanmax(np.abs(c)))


rng = np.random.default_rng(0)


def shifted(arr):
    out = np.empty_like(arr)
    for a, b in idx_l:
        k = rng.integers(1, max(b - a, 2))
        out[a:b] = np.roll(arr[a:b], k, axis=0)
    return out


for nm, tgt in (("error of LB-best (y - p)", R), ("target y itself", Yy)):
    for k in (0, 1):
        real = best_abs_corr(tgt[:, k], W[:, k])
        null = []
        for _ in range(40):
            ts = shifted(np.stack([tgt[:, k], W[:, k]], 1))
            null.append(best_abs_corr(ts[:, 0], ts[:, 1]))
        null = np.array(null)
        p = (1 + (null >= real).sum()) / (1 + len(null))
        print(f"{nm:26s} t{k}: real best |corr| {real:.3f} | null (40 shifts) median {np.median(null):.3f}, "
              f"95th pct {np.percentile(null, 95):.3f}, max {null.max():.3f} | p = {p:.3f}")
