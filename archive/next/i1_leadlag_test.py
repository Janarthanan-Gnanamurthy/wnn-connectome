"""Two-instrument (i1) lead-lag probe vs the LB-best 3x320 (ft e2) on H. CPU only, cross-fitted over H halves.

Question (Discord hint from baselinemax 2026-11-06: "two separate instruments ... concatenation is the most basic thing"):
does the second instrument i1 carry causal information about i0's targets that the GRU misses?

Stage 1: lead-lag structure. Cross-correlation of i0 mid changes with i1 mid changes at lags -8..+8 rows
         (positive lag = i1 moves first).
Stage 2: residual test. LightGBM on (prediction + causal features) -> y - p, cross-fitted over H halves, best of 3 shrinks.
         Variant A = i0-only features (control: same kind of features without i1),
         Variant B = i0 + i1 + cross-instrument features. The i1 value is B - A.
Gate for any GPU work: B >= A + 0.002 on non-fine H and B - base >= +0.002.
"""
import io
import random
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
P = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)

LAGS = (1, 4, 16, 64, 256)
XC_LAGS = range(-8, 9)
xc_num = {k: 0.0 for k in XC_LAGS}; xc_den0 = 0.0; xc_den1 = 0.0


def inst_feats(X, base, tag):
    """Causal features of one instrument; base = 0 for i0, 52 for i1."""
    bid, ask = X[:, base + 0], X[:, base + 11]
    mid = (bid + ask) / 2
    spr = ask - bid
    dm = np.diff(mid, prepend=mid[0])
    scale = pd.Series(np.abs(dm)).ewm(span=1024, adjust=False).mean().to_numpy() + 1e-6
    bv = X[:, base + 22: base + 33]; av = X[:, base + 33: base + 44]
    f, nm = {}, []
    for L in LAGS:
        r = np.zeros_like(mid); r[L:] = mid[L:] - mid[:-L]
        f[f"{tag}_ret{L}"] = r / scale
    f[f"{tag}_spread"] = spr / (scale * 10)
    f[f"{tag}_imb1"] = (bv[:, 0] - av[:, 0]) / (np.abs(bv[:, 0]) + np.abs(av[:, 0]) + 1e-6)
    f[f"{tag}_imb5"] = (bv[:, :5].sum(1) - av[:, :5].sum(1)) / (np.abs(bv[:, :5]).sum(1) + np.abs(av[:, :5]).sum(1) + 1e-6)
    tv = X[:, base + 48: base + 52] if base == 0 else X[:, 100:104]
    tvs = pd.Series(tv.sum(1))
    f[f"{tag}_tvol_osc"] = ((tvs.ewm(span=8, adjust=False).mean() - tvs.ewm(span=128, adjust=False).mean())
                            / (tvs.ewm(span=128, adjust=False).mean().abs() + 1e-6)).to_numpy()
    # rows since the instrument's mid last changed, and its EMA of activity
    ch = dm != 0
    last = np.maximum.accumulate(np.where(ch, np.arange(len(ch)), 0))
    f[f"{tag}_since_move"] = np.log1p(np.arange(len(ch)) - last)
    f[f"{tag}_act"] = pd.Series(ch.astype(np.float32)).ewm(span=256, adjust=False).mean().to_numpy()
    return f, mid, dm, scale


F_A, F_B, p_l, y_l, sq_l, c_l = [], [], [], [], [], []
names_A = names_B = None
reader = NL.SeqReader()
for i, g in enumerate(H):
    X = np.asarray(reader.read("valid", int(g))[0], np.float32)
    f0, mid0, dm0, s0 = inst_feats(X, 0, "i0")
    f1, mid1, dm1, s1 = inst_feats(X, 52, "i1")
    # stage 1: cross-correlation of scaled mid changes (whole sequence after warm-up)
    a, b = dm0[99:] / s0[99:], dm1[99:] / s1[99:]
    for k in XC_LAGS:          # corr(d i0(t), d i1(t-k)); k>0 = i1 leads
        if k >= 0:
            xc_num[k] += float((a[k:] * b[:len(b) - k]).sum())
        else:
            xc_num[k] += float((a[:k] * b[-k:]).sum())
    xc_den0 += float((a * a).sum()); xc_den1 += float((b * b).sum())
    # cross-instrument features
    fx = {}
    for L in LAGS:
        r0, r1 = f0[f"i0_ret{L}"], f1[f"i1_ret{L}"]
        fx[f"x_rel{L}"] = r1 - r0                                   # i1 moved more than i0 (scale-free)
        fx[f"x_agree{L}"] = np.sign(r1) * np.sign(r0)
    ch0 = dm0 != 0
    last0 = np.maximum.accumulate(np.where(ch0, np.arange(T), 0))
    cum1 = np.cumsum(dm1 / s1)
    fx["x_i1_since_i0_move"] = cum1 - cum1[last0]                    # i1 move since i0 last moved (lead-lag signal)
    d0s, d1s = pd.Series(dm0 / s0), pd.Series(dm1 / s1)
    for k in (1, 4):
        fx[f"x_corr_lead{k}"] = d0s.rolling(512, min_periods=64).corr(d1s.shift(k)).fillna(0).to_numpy()
    fx["x_corr0"] = d0s.rolling(512, min_periods=64).corr(d1s).fillna(0).to_numpy()
    fx["x_lead_sig"] = fx["x_corr_lead1"] * fx["x_i1_since_i0_move"]
    rows = np.flatnonzero(M[i])
    A = {**f0}
    B = {**f0, **f1, **fx}
    names_A, names_B = list(A), list(B)
    F_A.append(np.nan_to_num(np.stack([A[n] for n in names_A], 1)[rows]).astype(np.float32))
    F_B.append(np.nan_to_num(np.stack([B[n] for n in names_B], 1)[rows]).astype(np.float32))
    p_l.append(np.clip(P[i, rows], -2, 2)); y_l.append(np.clip(Y[i, rows], -2, 2))
    sq_l.append(np.full(len(rows), i)); c_l.append(np.full(len(rows), VC[i]))
    if i % 64 == 63:
        print(f"  read {i + 1}/256", flush=True)

print("STAGE 1 lead-lag: corr(d mid i0 (t), d mid i1 (t-k)), all H rows after warm-up (k>0 = i1 leads)")
den = np.sqrt(xc_den0 * xc_den1)
print("   " + " ".join(f"k{k:+d}:{xc_num[k] / den:+.3f}" for k in XC_LAGS))

FA, FB, Pp, Yy, Sq, Cl = (np.concatenate(z) for z in (F_A, F_B, p_l, y_l, sq_l, c_l))
W = np.abs(Yy); half = Sq % 2 == 0; Rr = Yy - Pp


def wcorr(a, b, w):
    am, bm = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - am) * (b - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (b - bm) ** 2).sum())


def wp(q, sel=None):
    sel = np.ones(len(Yy), bool) if sel is None else sel
    return float(np.mean([wcorr(q[sel, k], Yy[sel, k], W[sel, k]) for k in (0, 1)]))


NF = Cl != 0
base, base_nf, base_c = wp(Pp), wp(Pp, NF), wp(Pp, Cl == 3)
print(f"\nH scored rows {len(Yy):,}; LB-best ft e2: all {base:.5f} | non-fine {base_nf:.5f} | coarse {base_c:.5f}")
print("in-sample |weighted corr| of single i1/cross features with the model's error (top 8):")
cs = []
for j, n in enumerate(names_B):
    if n.startswith("i0_"):
        continue
    cs.append((max(abs(wcorr(FB[:, j], Rr[:, k], W[:, k] + 1e-3)) for k in (0, 1)), n))
cs.sort(reverse=True)
print("   " + ", ".join(f"{n} {c:.3f}" for c, n in cs[:8]))

PR = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.8,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=6, verbose=-1, seed=0)
res = {}
for F, names, tag in ((FA, names_A, "A: i0-only features"), (FB, names_B, "B: i0 + i1 + cross")):
    feats = np.concatenate([Pp, F], 1)
    corr = np.zeros_like(Pp); imp = np.zeros(F.shape[1])
    for k in (0, 1):
        for tr, te in ((half, ~half), (~half, half)):
            bst = lgb.train(PR, lgb.Dataset(feats[tr], label=Rr[tr, k], weight=W[tr, k] + 1e-3), 200)
            corr[te, k] = bst.predict(feats[te], num_threads=6)
            imp += bst.feature_importance("gain")[2:]
    print(f"\n{tag} ({F.shape[1]} features)")
    best = -1
    for a in (0.25, 0.5, 1.0):
        q = Pp + a * corr
        d_all, d_nf, d_c = wp(q) - base, wp(q, NF) - base_nf, wp(q, Cl == 3) - base_c
        best = max(best, d_nf)
        print(f"   + {a:4.2f} x correction: all {d_all:+.5f} | non-fine {d_nf:+.5f} | coarse {d_c:+.5f}")
    res[tag[0]] = best
    o = np.argsort(-imp)[:8]
    print("   most used: " + ", ".join(names[j] for j in o))
print(f"\nVERDICT: best non-fine delta A {res['A']:+.5f}, B {res['B']:+.5f}, i1 value (B - A) {res['B'] - res['A']:+.5f}; "
      f"gate B - A >= +0.002 and B >= +0.002 -> {'GO' if (res['B'] - res['A'] >= 0.002 and res['B'] >= 0.002) else 'NO-GO'}")
