"""Can a FUTURE Donchian breakout be a useful teaching target for the GRU? (CPU, 2 threads, cross-fitted over H halves)
Labels at row t (26 i0 price-like columns, past channel N=64 rows ending at t):
  up_K = share of columns whose max over rows t+1..t+K exceeds the channel high; dn_K the same for the low; K 10/50/200.
(a) ORACLE ceiling: LB-best prediction corrected with the TRUE future breakouts (LightGBM on residual) -> metric gain.
(b) LEARNABILITY: how well the past predicts net_K = up_K - dn_K: from the model's output alone vs + past channel features.
(c) TWO-STAGE: the causal forecast of the breakouts (out-of-fold) used to correct the prediction -> metric gain
    (what a perfectly learned breakout head could pass on to y)."""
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
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
COLS = list(range(0, 22)) + list(range(44, 48))
N, KS, PAST = 64, (10, 50, 200), (16, 64, 256)
reader = NL.SeqReader()
lab_l, past_l, p_l, y_l, sq_l = [], [], [], [], []
for i, g in enumerate(H):
    X = pd.DataFrame(np.asarray(reader.read("valid", int(g))[0], np.float32)[:, COLS])
    rows = np.flatnonzero(M[i])
    hi, lo = X.rolling(N, min_periods=2).max(), X.rolling(N, min_periods=2).min()       # channel up to and incl. t
    labs = []
    for K in KS:
        fmax = X[::-1].rolling(K, min_periods=1).max()[::-1].shift(-1)                 # max over t+1..t+K
        fmin = X[::-1].rolling(K, min_periods=1).min()[::-1].shift(-1)
        labs += [(fmax > hi).mean(1).to_numpy(), (fmin < lo).mean(1).to_numpy()]
    lab_l.append(np.nan_to_num(np.stack(labs, 1)[rows]).astype(np.float32))
    feats = []
    for w in PAST:                                                                     # causal channel summaries
        h1, l1 = X.shift(1).rolling(w, min_periods=2).max(), X.shift(1).rolling(w, min_periods=2).min()
        rng = (h1 - l1).where((h1 - l1) > 1e-9)
        feats += [((X - l1) / rng - 0.5).clip(-1.5, 1.5).mean(1).to_numpy(), (X > h1).mean(1).to_numpy(),
                  (X < l1).mean(1).to_numpy()]
    past_l.append(np.nan_to_num(np.stack(feats, 1)[rows]).astype(np.float32))
    p_l.append(np.clip(P[i, rows], -2, 2)); y_l.append(np.clip(Y[i, rows], -2, 2)); sq_l.append(np.full(len(rows), i))
LAB, PAST_F, Pp, Yy, Sq = (np.concatenate(a) for a in (lab_l, past_l, p_l, y_l, sq_l))
W = np.abs(Yy); half = Sq % 2 == 0; R = Yy - Pp
PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=2, verbose=-1, seed=0)
print(f"H scored rows {len(Yy):,}; breakout rates (share of columns breaking out): "
      + ", ".join(f"K{K} up {LAB[:, 2 * j].mean():.3f} dn {LAB[:, 2 * j + 1].mean():.3f}" for j, K in enumerate(KS)))


def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum())


def wp(q): return float(np.mean([wcorr(q[:, k], Yy[:, k], W[:, k]) for k in (0, 1)]))


def oof(Xf, target, weight=None, rounds=150):
    out = np.zeros(len(target))
    for tr, te in ((half, ~half), (~half, half)):
        b = lgb.train(PR, lgb.Dataset(Xf[tr], label=target[tr], weight=None if weight is None else weight[tr]), rounds)
        out[te] = b.predict(Xf[te], num_threads=2)
    return out


def correct(Xf, tag):
    c = np.stack([oof(Xf, R[:, k], W[:, k] + 1e-3) for k in (0, 1)], 1)
    best = max((wp(Pp + a * c), a) for a in (0.25, 0.5, 1.0))
    print(f"   {tag}: best {best[0]:.4f} ({best[0] - base:+.4f}) at {best[1]} x correction")


base = wp(Pp)
print(f"LB-best {base:.4f}\n(a) ceiling: correct the prediction with the TRUE future breakouts")
correct(np.concatenate([Pp, LAB], 1), "true breakouts K10/50/200")
print("(b) learnability of net breakout (up - dn), out-of-fold R^2:")
fc = []
for j, K in enumerate(KS):
    net = LAB[:, 2 * j] - LAB[:, 2 * j + 1]
    r = {}
    for nm, Xf in (("model output only", Pp), ("output + past channels", np.concatenate([Pp, PAST_F], 1))):
        f = oof(Xf, net); r[nm] = 1 - ((net - f) ** 2).mean() / net.var()
        if nm != "model output only":
            fc.append(f)
    print(f"   K{K:3d}: from model output only {r['model output only']:.3f} | + past channel features "
          f"{r['output + past channels']:.3f}")
print("(c) two-stage: the causal breakout forecast (out-of-fold) used to correct the prediction")
correct(np.concatenate([Pp, np.stack(fc, 1)], 1), "forecast breakouts")
correct(np.concatenate([Pp, PAST_F], 1), "past channel features directly (reference)")
