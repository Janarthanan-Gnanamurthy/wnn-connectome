"""Donchian breakout features vs LB-best on H (CPU, 2 threads). Everything cross-fitted over two halves of H sequences.
Features per price-like i0 column (22 book price-like + 4 trade price) and window N in {16, 64, 256, 1024}:
  pos  = (x_t - min_{t-N..t-1}) / (max - min) - 0.5   (channel position, clipped +-1.5)
  brk  = +1 if x_t > max_{t-N..t-1}, -1 if x_t < min_{t-N..t-1}, else 0   (breakout)
Tests: (a) 'optimize_donchian': best single (column, N, feature) chosen on one half as a linear residual correction,
scored on the other half; (b) ridge on all features; (c) LightGBM on all features + prediction; (d) peak detection AUC."""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

H = list(NL.heldout_groups())
n = len(H)
vc = NL.valid_classes()[H]
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
COLS = list(range(0, 22)) + list(range(44, 48))           # i0 book price-like + i0 trade price
WINS = (16, 64, 256, 1024)
reader = NL.SeqReader()
F_l, R_l, P_l, Y_l, S_l, C_l = [], [], [], [], [], []
names = [f"{'pos' if f == 0 else 'brk'}_c{c}_N{w}" for c in COLS for w in WINS for f in (0, 1)]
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
            brk = np.where(x > hi, 1.0, np.where(x < lo, -1.0, 0.0))
            feats.append(np.nan_to_num(pos[rows]))
            feats.append(np.nan_to_num(brk[rows]))
    F_l.append(np.stack(feats, 1).astype(np.float32))
    yy = np.clip(Y[i, rows], -2, 2)
    R_l.append(yy - np.clip(P[i, rows], -2, 2)); P_l.append(np.clip(P[i, rows], -2, 2)); Y_l.append(yy)
    S_l.append(np.full(len(rows), i)); C_l.append(np.full(len(rows), vc[i]))
Fx, Rr, Pp, Yy, Sq, Cl = (np.concatenate(a) for a in (F_l, R_l, P_l, Y_l, S_l, C_l))
del F_l
W = np.abs(Yy)
half = (Sq % 2 == 0)
print(f"H: {n} seqs, {len(Yy):,} scored rows, {Fx.shape[1]} Donchian features; break rate N=64 col0 {np.abs(Fx[:, 1]).mean():.3f}")


def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum() + 1e-12)


def wp(pred, sel=None):
    sel = np.ones(len(Yy), bool) if sel is None else sel
    return float(np.mean([wcorr(pred[sel, k], Yy[sel, k], W[sel, k]) for k in (0, 1)]))


base, base_c = wp(Pp), wp(Pp, Cl == 3)
print(f"LB-best on these rows: all {base:.4f}, coarse {base_c:.4f}")

print("\n(a) optimize_donchian: best single feature as a residual correction, chosen on one half, scored on the other")
out = np.zeros_like(Pp)
for tr, te in ((half, ~half), (~half, half)):
    for k in (0, 1):
        best = None
        for j in range(Fx.shape[1]):
            f = Fx[tr, j]
            w = W[tr, k] + 1e-3
            fm = (w * f).sum() / w.sum()
            var = (w * (f - fm) ** 2).sum()
            if var < 1e-9:
                continue
            beta = (w * (f - fm) * (Rr[tr, k] - (w * Rr[tr, k]).sum() / w.sum())).sum() / var
            gain = wp(np.where(np.arange(2)[None] == k, Pp + beta * (Fx[:, [j]] - fm), Pp)[tr]) if False else None
            score = abs(wcorr(f, Rr[tr, k], w))
            if best is None or score > best[0]:
                best = (score, j, beta, fm)
        _, j, beta, fm = best
        out[te, k] = Pp[te, k] + beta * (Fx[te, j] - fm)
        print(f"   t{k}, fit on {'A' if tr[0] else 'B'}: picked {names[j]} (|corr| with the error {best[0]:.3f})")
print(f"   -> all {wp(out):.4f} ({wp(out) - base:+.4f}), coarse {wp(out, Cl == 3):.4f} ({wp(out, Cl == 3) - base_c:+.4f})")

print("\n(b) ridge on all Donchian features (standardised), residual correction")
mu, sd = Fx.mean(0), Fx.std(0) + 1e-6
Z = (Fx - mu) / sd
for lam in (1e2, 1e4, 1e6):
    corr = np.zeros_like(Pp)
    for k in (0, 1):
        for tr, te in ((half, ~half), (~half, half)):
            w = W[tr, k] + 1e-3
            zm = (w[:, None] * Z[tr]).sum(0) / w.sum()
            Zc = Z[tr] - zm
            rm = (w * Rr[tr, k]).sum() / w.sum()
            A = (Zc * w[:, None]).T @ Zc + lam * np.eye(Z.shape[1])
            beta = np.linalg.solve(A, (Zc * w[:, None]).T @ (Rr[tr, k] - rm))
            corr[te, k] = rm + (Z[te] - zm) @ beta
    pr = Pp + corr
    print(f"   ridge {lam:g}: all {wp(pr):.4f} ({wp(pr) - base:+.4f}), coarse {wp(pr, Cl == 3):.4f} ({wp(pr, Cl == 3) - base_c:+.4f})")

print("\n(c) LightGBM on all Donchian features + the prediction, residual correction")
PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.5,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=2, verbose=-1, seed=0)
Xg = np.concatenate([Fx, Pp], 1)
corr = np.zeros_like(Pp)
for k in (0, 1):
    for tr, te in ((half, ~half), (~half, half)):
        bst = lgb.train(PR, lgb.Dataset(Xg[tr], label=Rr[tr, k], weight=W[tr, k] + 1e-3), 200)
        corr[te, k] = bst.predict(Xg[te], num_threads=2)
for a in (0.25, 0.5, 1.0):
    pr = Pp + a * corr
    print(f"   + {a:4.2f} x correction: all {wp(pr):.4f} ({wp(pr) - base:+.4f}), coarse {wp(pr, Cl == 3):.4f} ({wp(pr, Cl == 3) - base_c:+.4f})")

print("\n(d) peak detection: AUC for 'this row is a peak' (|y| >= 1)")
big = (np.abs(Yy) >= 1).any(1)


def auc(score, lab):
    o = np.argsort(score, kind="stable")
    rk = np.empty(len(score)); rk[o] = np.arange(1, len(score) + 1)
    npos = lab.sum()
    return (rk[lab].sum() - npos * (npos + 1) / 2) / (npos * (len(lab) - npos))


print(f"   model's own |prediction|: {auc(np.abs(Pp).max(1), big):.3f}")
bestd = max(((auc(np.abs(Fx[:, j]), big), names[j]) for j in range(Fx.shape[1])))
print(f"   best single Donchian feature (in-sample pick, optimistic): {bestd[1]} AUC {bestd[0]:.3f}")
clf = np.zeros(len(Yy))
PC = dict(PR, objective="binary")
for tr, te in ((half, ~half), (~half, half)):
    bst = lgb.train(PC, lgb.Dataset(np.concatenate([np.abs(Fx[tr]), np.abs(Pp[tr])], 1), label=big[tr].astype(float)), 200)
    clf[te] = bst.predict(np.concatenate([np.abs(Fx[te]), np.abs(Pp[te])], 1), num_threads=2)
c2 = np.zeros(len(Yy))
for tr, te in ((half, ~half), (~half, half)):
    bst = lgb.train(PC, lgb.Dataset(np.abs(Pp[tr]), label=big[tr].astype(float)), 200)
    c2[te] = bst.predict(np.abs(Pp[te]), num_threads=2)
print(f"   LightGBM on |prediction| only: {auc(c2, big):.3f} | on |prediction| + all Donchian features: {auc(clf, big):.3f} (cross-fitted)")
