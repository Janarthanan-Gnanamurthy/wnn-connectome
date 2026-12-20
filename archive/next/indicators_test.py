"""Classic indicator combo (user paste 2026-11-07: Donchian + MACD + volume oscillator + stochastic + MA midline,
"combining indicators reduces false signals") vs LB-best on H. CPU, 2 threads, cross-fitted over H halves.
Price indicators averaged over the 26 i0 price-like columns (anonymous, so no single 'close'); MACD made scale-free by
each column's EMA of |dx|. Volume oscillators on i0 bid / ask book volume and i0 trade volume. Confirmation flags =
breakout AND volume oscillator > 0 / AND MACD histogram agrees. LightGBM (trees = indicator interactions) corrects
the prediction's residual; best of 3 shrink factors (optimistic)."""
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
vc = NL.valid_classes()[H]
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
PC = list(range(0, 22)) + list(range(44, 48))
VOL = dict(bid=list(range(22, 33)), ask=list(range(33, 44)), trade=list(range(48, 52)))
names = []
F_l, p_l, y_l, sq_l, c_l = [], [], [], [], []


def ema(df, span): return df.ewm(span=span, adjust=False).mean()


for i, g in enumerate(H):
    Xa = np.asarray(reader.read("valid", int(g))[0], np.float32) if i else None
    if i == 0:
        reader = NL.SeqReader(); Xa = np.asarray(reader.read("valid", int(g))[0], np.float32)
    X = pd.DataFrame(Xa[:, PC])
    rows = np.flatnonzero(M[i])
    f, nm = [], []
    scale = ema(X.diff().abs(), 256) + 1e-6
    hist_sign = {}
    for fast, slow, sig in ((12, 26, 9), (48, 104, 36), (192, 416, 144)):           # MACD at 3 speeds
        macd = (ema(X, fast) - ema(X, slow)) / scale
        signal = ema(macd, sig)
        hist = macd - signal
        hist_sign[fast] = np.sign(hist.mean(1).to_numpy())
        f += [macd.mean(1).to_numpy(), signal.mean(1).to_numpy(), hist.mean(1).to_numpy()]
        nm += [f"macd{fast}", f"macd{fast}_signal", f"macd{fast}_hist"]
    vo = {}
    for side, cols in VOL.items():                                                   # volume oscillators
        v = pd.Series(Xa[:, cols].sum(1))
        for fast, slow in ((5, 20), (50, 200)):
            o = ((ema(v, fast) - ema(v, slow)) / (ema(v, slow).abs() + 1e-6)).to_numpy()
            vo[(side, fast)] = o
            f.append(o); nm.append(f"vo_{side}_{fast}_{slow}")
    for N in (20, 64, 256):                                                          # Donchian / stochastic / midline
        hi, lo = X.shift(1).rolling(N, min_periods=2).max(), X.shift(1).rolling(N, min_periods=2).min()
        rng = (hi - lo).where((hi - lo) > 1e-9)
        k = ((X - lo) / rng).clip(-0.5, 1.5)
        mid = ((X - (hi + lo) / 2) / rng).clip(-1.5, 1.5)
        up, dn = (X > hi).mean(1).to_numpy(), (X < lo).mean(1).to_numpy()
        f += [k.mean(1).to_numpy(), ema(k.mean(1), 3).to_numpy(), ema(k.mean(1), 16).to_numpy(), mid.mean(1).to_numpy(), up, dn]
        nm += [f"stochK{N}", f"stochD{N}", f"stochK{N}_ma16", f"midline{N}", f"brk_up{N}", f"brk_dn{N}"]
        vconf = vo[("trade", 5)] > 0
        f += [up * vconf, dn * vconf, up * (hist_sign[12] > 0), dn * (hist_sign[12] < 0)]
        nm += [f"brk_up{N}_volconf", f"brk_dn{N}_volconf", f"brk_up{N}_macdconf", f"brk_dn{N}_macdconf"]
    F_l.append(np.nan_to_num(np.stack(f, 1)[rows]).astype(np.float32)); names = nm
    p_l.append(np.clip(P[i, rows], -2, 2)); y_l.append(np.clip(Y[i, rows], -2, 2))
    sq_l.append(np.full(len(rows), i)); c_l.append(np.full(len(rows), vc[i]))
F, Pp, Yy, Sq, Cl = (np.concatenate(a) for a in (F_l, p_l, y_l, sq_l, c_l))
W = np.abs(Yy); half = Sq % 2 == 0; R = Yy - Pp
PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=2, verbose=-1, seed=0)


def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum())


def wp(q, sel=None):
    sel = np.ones(len(Yy), bool) if sel is None else sel
    return float(np.mean([wcorr(q[sel, k], Yy[sel, k], W[sel, k]) for k in (0, 1)]))


base, base_c = wp(Pp), wp(Pp, Cl == 3)
big = (np.abs(Yy) >= 1)
print(f"H scored rows {len(Yy):,}, {F.shape[1]} indicator features; LB-best {base:.4f} (coarse {base_c:.4f})")
print("single indicators: |weighted corr| with the model's error (top 6, in-sample):")
cs = sorted(((max(abs(wcorr(F[:, j], R[:, k], W[:, k] + 1e-3)) for k in (0, 1)), names[j]) for j in range(F.shape[1])), reverse=True)
print("   " + ", ".join(f"{n} {c:.3f}" for c, n in cs[:6]))
gain_imp = np.zeros(F.shape[1])
for feats, tag in ((np.concatenate([Pp, F], 1), "prediction + all indicators"),):
    corr = np.zeros_like(Pp)
    for k in (0, 1):
        for tr, te in ((half, ~half), (~half, half)):
            b = lgb.train(PR, lgb.Dataset(feats[tr], label=R[tr, k], weight=W[tr, k] + 1e-3), 200)
            corr[te, k] = b.predict(feats[te], num_threads=2)
            gain_imp += b.feature_importance("gain")[2:]
    for a in (0.25, 0.5, 1.0):
        q = Pp + a * corr
        pk = np.mean([wcorr(q[big[:, k], k], Yy[big[:, k], k], W[big[:, k], k]) - wcorr(Pp[big[:, k], k], Yy[big[:, k], k], W[big[:, k], k]) for k in (0, 1)])
        print(f"   {tag} + {a:4.2f} x correction: all {wp(q):.4f} ({wp(q) - base:+.4f}) | coarse {wp(q, Cl == 3) - base_c:+.4f} | "
              f"on peak rows (|y|>=1) {pk:+.4f}")
o = np.argsort(-gain_imp)[:8]
print("   most used by the trees: " + ", ".join(f"{names[j]}" for j in o))
