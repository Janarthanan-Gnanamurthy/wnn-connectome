"""Coarse look-back diagnostics (CPU, 2 threads): is anything left in the inputs for coarse?
A1 residual screen: corr of LB-best's coarse residual (y - p) with each raw input and its 8-row change (scored rows).
A2 residual model: LightGBM on [raw inputs, 8-row changes, p] -> residual, cross-fitted over halves of coarse H;
   WP of p + r_hat vs p (if ~0, the inputs hold nothing the GRU did not use).
A3 where coarse loses vs the LA50 teacher: by rows since the last quote change and by spread width."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import look_lab as LL  # noqa: E402

H = list(NL.heldout_groups())
vc = NL.valid_classes()
CO = [g for g in H if vc[g] == 3]
idx = [H.index(g) for g in CO]
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)[idx]
LA = np.asarray(T.load_src(T.RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy", H), np.float32)[idx]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[CO], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[CO]).astype(bool)
mk = LL.markers_H(H)[idx]
reader = NL.SeqReader()
U = float(NL.UNITS[3])
feats, res, pp, yy, sq, age, spread, la = [], [], [], [], [], [], [], []
for i, g in enumerate(CO):
    X = np.asarray(reader.read("valid", int(g))[0], np.float32)[:, :112]
    rows = np.flatnonzero(M[i])
    rows = rows[rows >= 8]
    dx = X[rows] - X[rows - 8]
    feats.append(np.concatenate([X[rows], dx], 1))
    pp.append(P[i, rows]); yy.append(np.clip(Y[i, rows], -2, 2)); la.append(LA[i, rows])
    res.append(np.clip(Y[i, rows], -2, 2) - np.clip(P[i, rows], -2, 2))
    sq.append(np.full(len(rows), i))
    m = np.flatnonzero(mk[i])
    last = m[np.searchsorted(m, rows, side="right") - 1] if m.size else np.zeros(len(rows), int)
    age.append(rows - last)
    spread.append(np.rint(-(Y[i, rows, 0] + Y[i, rows, 1]) / U))
Fx = np.concatenate(feats); Rr = np.concatenate(res); Pp = np.concatenate(pp); Yy = np.concatenate(yy)
Sq = np.concatenate(sq); Ag = np.concatenate(age); Sp = np.concatenate(spread); La = np.concatenate(la)
print(f"coarse H: {len(CO)} seqs, {len(Yy):,} scored rows")
W = np.abs(Yy)


def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum() + 1e-12)


print("\nA1 residual screen (|y|-weighted correlation of the residual with each input; 224 inputs per target)")
for k in (0, 1):
    c = np.array([wcorr(Fx[:, j], Rr[:, k], W[:, k]) for j in range(Fx.shape[1])])
    top = np.argsort(-np.abs(c))[:5]
    names = [("x" if j < 112 else "dx8") + f"[{j % 112}]" for j in top]
    print(f"   t{k}: max |corr| {np.abs(c).max():.3f}, top: " + ", ".join(f"{n} {c[j]:+.3f}" for n, j in zip(names, top))
          + f" | for scale: corr(prediction, target) {wcorr(Pp[:, k], Yy[:, k], W[:, k]):+.3f}")


def wp(yv, pv, wv):
    return float(np.mean([wcorr(pv[:, k], yv[:, k], wv[:, k]) for k in (0, 1)]))


print("\nA2 residual model (LightGBM, cross-fitted over two halves of the coarse sequences)")
half = (Sq % 2 == 0)
Rhat = np.zeros_like(Rr)
PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.5,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=2, verbose=-1, seed=0)
Xr = np.concatenate([Fx, Pp], 1)
for k in (0, 1):
    for tr, te in ((half, ~half), (~half, half)):
        bst = lgb.train(PR, lgb.Dataset(Xr[tr], label=Rr[tr, k], weight=W[tr, k] + 1e-3), 200)
        Rhat[te, k] = bst.predict(Xr[te], num_threads=2)
base = wp(Yy, Pp, W)
for a in (0.25, 0.5, 1.0):
    print(f"   prediction + {a:4.2f} x predicted residual: coarse score {wp(Yy, Pp + a * Rhat, W):.4f} (model alone {base:.4f})")
r2 = [1 - (W[:, k] * (Rr[:, k] - Rhat[:, k]) ** 2).sum() / (W[:, k] * (Rr[:, k] - (W[:, k] * Rr[:, k]).sum() / W[:, k].sum()) ** 2).sum() for k in (0, 1)]
print(f"   residual explained out of sample (weighted R2): t0 {r2[0]:+.4f}, t1 {r2[1]:+.4f}")

print("\nA3 where coarse loses (score on the bucket's rows; LA50 teacher alongside)")
for nm, sel in (("0-2 rows after a quote change", Ag <= 2), ("3-15 rows", (Ag > 2) & (Ag <= 15)),
                ("16-60 rows", (Ag > 15) & (Ag <= 60)), ("> 60 rows into a hold", Ag > 60),
                ("1-tick spread", Sp == 1), ("2+ tick spread", Sp >= 2)):
    print(f"   {nm:32s} {100 * W[sel].sum() / W.sum():4.0f}% of the weight | model {wp(Yy[sel], Pp[sel], W[sel]):.3f} | "
          f"teacher {wp(Yy[sel], La[sel], W[sel]):.3f}")

print("\nA2b linear (ridge) residual model on the same inputs, cross-fitted; plus the top-3 'move' inputs only")
def ridge_fit(X, y, w, lam):
    Xm = (w[:, None] * X).sum(0) / w.sum(); Xc = X - Xm
    A = (Xc * w[:, None]).T @ Xc + lam * np.eye(X.shape[1]); b = (Xc * w[:, None]).T @ (y - (w * y).sum() / w.sum())
    beta = np.linalg.solve(A, b); return beta, Xm, (w * y).sum() / w.sum()
mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
Z = (Xr - mu) / sd
for nm, cols in (("all 226 inputs", np.arange(Z.shape[1])), ("inputs 35, 89, 91 only", np.array([35, 89, 91]))):
    for lam in (1e3, 1e5):
        Rl = np.zeros_like(Rr)
        for k in (0, 1):
            for tr, te in ((half, ~half), (~half, half)):
                beta, xm, ym = ridge_fit(Z[tr][:, cols], Rr[tr, k], W[tr, k] + 1e-3, lam)
                Rl[te, k] = ym + (Z[te][:, cols] - xm) @ beta
        print(f"   {nm:24s} ridge {lam:g}: prediction + residual model -> coarse {wp(Yy, Pp + Rl, W):.4f} (model alone {base:.4f})")
