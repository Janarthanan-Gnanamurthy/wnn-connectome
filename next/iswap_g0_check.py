"""G0 feasibility check for instrument-swap training (CPU, train sequences).
(1) are i1 columns encoded like i0 columns (same-index marginals, change rates)?
(2) is the a6 target-change marker a deterministic function of i0 book/trade changes (so it can be recomputed for i1)?
(3) which a-features follow i0 events vs i1 events?"""
import sys
from pathlib import Path
import numpy as np
NEXT = Path(__file__).resolve().parent; sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa
rng = np.random.default_rng(0); G = sorted(rng.choice(10607, 40, replace=False))
rd = NL.SeqReader(); Xs = [rd.read("train", int(g), targets=False)[0] for g in G]
X = np.concatenate(Xs)
names = ["bid p%d" % k for k in range(11)] + ["ask p%d" % k for k in range(11)] + ["bid v%d" % k for k in range(11)] + \
        ["ask v%d" % k for k in range(11)] + ["trade p%d" % k for k in range(4)] + ["trade v%d" % k for k in range(4)]
print("(1) i0 column j vs i1 column j+52: quantile distance (in i0 sd units, q01..q99) | change rate i0 / i1")
qs = np.linspace(0.01, 0.99, 25); rows = []
for j in range(52):
    a, b = X[:, j], X[:, j + 52]
    sd = a.std() + 1e-9
    qd = np.abs(np.quantile(a, qs) - np.quantile(b, qs)).mean() / sd
    # best partner among all i1 columns
    cand = [np.abs(np.quantile(a, qs) - np.quantile(X[:, 52 + k], qs)).mean() / sd for k in range(52)]
    ca = np.mean([np.mean(np.diff(x[:, j]) != 0) for x in Xs]); cb = np.mean([np.mean(np.diff(x[:, j + 52]) != 0) for x in Xs])
    rows.append((j, qd, int(np.argmin(cand)), ca, cb))
    print(f"  {names[j]:10s} qdist {qd:6.3f}  best i1 partner {names[int(np.argmin(cand))]:10s}  chg {ca:.3f} / {cb:.3f}")
same = sum(r[2] == r[0] for r in rows); print(f"  same-index best partner: {same}/52")
print("\n(2) a6 marker vs events (pooled rows t>=1)")
mk, e0p, e0t, e1p, e1t, e0q, e1q = [], [], [], [], [], [], []
for x in Xs:
    d = np.diff(x, axis=0) != 0
    mk.append(np.abs(x[1:, 110] + np.float32(5.19934)) < 1e-3)
    e0p.append(d[:, 0:22].any(1)); e0t.append(d[:, 44:52].any(1)); e0q.append(d[:, [0, 11]].any(1))
    e1p.append(d[:, 52:74].any(1)); e1t.append(d[:, 96:104].any(1)); e1q.append(d[:, [52, 63]].any(1))
mk, e0p, e0t, e1p, e1t, e0q, e1q = map(np.concatenate, (mk, e0p, e0t, e1p, e1t, e0q, e1q))
print(f"  marker rate {mk.mean():.4f}")
for nm, e in (("i0 any price chg", e0p), ("i0 any trade chg", e0t), ("i0 best quote chg", e0q), ("i0 quote&trade", e0q & e0t),
              ("i0 price&trade", e0p & e0t), ("i1 any price chg", e1p), ("i1 any trade chg", e1t), ("i1 quote&trade", e1q & e1t)):
    print(f"  {nm:18s} rate {e.mean():.4f} | P(event|marker) {e[mk].mean():.3f} | P(marker|event) {mk[e].mean():.3f}")
print("\n(3) a-feature change vs i0 / i1 events: P(a_k changes | i0 price chg), P(.. | i1 price chg), P(.. | neither)")
for k in range(8):
    ch = np.concatenate([np.diff(x[:, 104 + k]) != 0 for x in Xs])
    nei = ~e0p & ~e1p
    print(f"  a{k}: change rate {ch.mean():.3f} | i0 {ch[e0p].mean():.3f} | i1 {ch[e1p].mean():.3f} | neither {ch[nei].mean():.3f} | distinct {len(np.unique(X[:, 104 + k]))}")
