"""Checkpoint 1 (G0b) of the instrument-swap recipe: can the a6 target-change marker and a6 itself be rebuilt from
instrument-0 columns (+ shared a-features) alone? If yes, the same rule applied to instrument 1 gives a valid a6 for
swapped sequences.

Marker = a6 == -5.19934 (col 110). Every marker row has an i0 price-vector change; only ~59 % of i0 price changes are
markers. Classifier: LightGBM on i0 columns at t and t-1 (+ deltas) for rows where the i0 price vector changed.
Gate: accuracy >= 98 % on those rows of held-out train sequences.
a6 between markers: regression on rows since the last marker and shared a-feature differences since that marker.
End-to-end: predicted markers -> rebuilt a6 vs the real a6 on held-out sequences (R^2, exact-marker agreement).
CPU only; sequences are read in a process pool.  usage: python iswap_g0b_marker.py [N_TRAIN_SEQ] [N_TEST_SEQ]"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
OUT = NEXT / "runs" / "iswap_g0_20261111"
MK = np.float32(-5.19934)
SHARED_A = [104, 105, 106, 107, 108, 109]          # a0..a5 (shared clock/context, see g0.log)
_reader = None


def _rd():
    global _reader
    if _reader is None:
        import nextlib as NL
        _reader = NL.SeqReader()
    return _reader


def marker_feats(X, base):
    """rows t>=1 where the instrument's price vector (cols base..base+21) changed -> (row idx, features)."""
    P = X[:, base:base + 22]
    ch = np.flatnonzero((P[1:] != P[:-1]).any(1)) + 1
    cur = X[ch, base:base + 52]
    prev = X[ch - 1, base:base + 52]
    F = np.concatenate([cur, prev, cur - prev], 1)
    return ch, F


def a6_feats(X, mk_rows):
    """features for a6 at every row given marker rows (bool array): log1p(rows since marker), shared a-feature
    differences since the last marker, current shared a-features."""
    T = len(X)
    idx = np.arange(T)
    last = np.maximum.accumulate(np.where(mk_rows, idx, -1))
    has = last >= 0
    li = np.where(has, last, 0)
    k = np.where(has, idx - li, -1).astype(np.float32)
    A = X[:, SHARED_A]
    dA = A - A[li]
    F = np.concatenate([np.log1p(np.maximum(k, 0))[:, None], k[:, None], dA, A], 1).astype(np.float32)
    return F, has


def work(g):
    X = _rd().read("train", int(g), targets=False)[0]
    mk = np.abs(X[:, 110] - MK) < 1e-3
    ch, F = marker_feats(X, 0)
    Fa, has = a6_feats(X, mk)
    sel = has & ~mk
    sub = np.flatnonzero(sel)[::8]                     # thin the a6 regression rows
    mono = [(np.diff(X[:, c]) > 0).mean() for c in range(104, 112)]
    return g, ch, F, mk[ch], Fa[sub], X[sub, 110], mono


def main():
    n_tr = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    n_te = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    import lightgbm as lgb
    rng = np.random.default_rng(7)
    G = rng.choice(10607, n_tr + n_te, replace=False)
    t0 = time.time()
    res = {}
    with Pool(12) as pool:
        for r in pool.imap_unordered(work, [int(g) for g in G], chunksize=1):
            res[r[0]] = r
            if len(res) % 50 == 0:
                print(f"  read {len(res)}/{len(G)} ({time.time() - t0:.0f}s)", flush=True)
    res = [res[int(g)] for g in G]
    print(f"read {len(res)} train sequences in {time.time() - t0:.0f}s (12 processes)", flush=True)
    tr, te = res[:n_tr], res[n_tr:]
    mono = np.mean([r[6] for r in res], 0)
    print("share of rows where a_k increases (1.0 = clock-like): " + ", ".join(f"a{k} {m:.3f}" for k, m in enumerate(mono)))

    # ---- marker classifier
    Xtr = np.concatenate([r[2] for r in tr]); ytr = np.concatenate([r[3] for r in tr])
    Xte = np.concatenate([r[2] for r in te]); yte = np.concatenate([r[3] for r in te])
    print(f"price-change rows: train {len(ytr):,} (marker share {ytr.mean():.3f}), test {len(yte):,} ({yte.mean():.3f})")
    P = dict(objective="binary", learning_rate=0.1, num_leaves=127, min_data_in_leaf=50, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, num_threads=24, verbose=-1, seed=0)
    bst = lgb.train(P, lgb.Dataset(Xtr, ytr.astype(np.float32)), 400)
    pte = bst.predict(Xte, num_threads=24)
    acc = ((pte > 0.5) == yte).mean()
    tp = ((pte > 0.5) & yte).sum(); prec = tp / max((pte > 0.5).sum(), 1); rec = tp / max(yte.sum(), 1)
    print(f"MARKER RULE (i0 cols t, t-1, delta): test accuracy {acc:.4f} | precision {prec:.4f} recall {rec:.4f} "
          f"| gate >= 0.98 -> {'PASS' if acc >= 0.98 else 'FAIL'}", flush=True)
    names = [f"{w}{c}" for w in ("cur", "prev", "d") for c in range(52)]
    imp = bst.feature_importance("gain"); o = np.argsort(-imp)[:12]
    print("   top features: " + ", ".join(f"{names[j]} {imp[j] / imp.sum():.2f}" for j in o))
    bst.save_model(str(OUT / "marker_rule.lgb"))

    # ---- a6 regression between markers (true markers)
    Atr = np.concatenate([r[4] for r in tr]); btr = np.concatenate([r[5] for r in tr])
    Ate = np.concatenate([r[4] for r in te]); bte = np.concatenate([r[5] for r in te])
    P2 = dict(objective="regression", learning_rate=0.1, num_leaves=127, min_data_in_leaf=100, num_threads=24,
              verbose=-1, seed=0)
    reg = lgb.train(P2, lgb.Dataset(Atr, btr), 400)
    r2 = 1 - ((reg.predict(Ate, num_threads=24) - bte) ** 2).mean() / bte.var()
    r2k = 1 - ((lgb.train(P2, lgb.Dataset(Atr[:, :2], btr), 200).predict(Ate[:, :2]) - bte) ** 2).mean() / bte.var()
    an = ["log1p_k", "k"] + [f"d_a{c - 104}" for c in SHARED_A] + [f"a{c - 104}" for c in SHARED_A]
    imp = reg.feature_importance("gain"); o = np.argsort(-imp)[:6]
    print(f"A6 BETWEEN MARKERS (true markers): R^2 {r2:.4f} (rows-since-marker only {r2k:.4f}); top: "
          + ", ".join(f"{an[j]} {imp[j] / imp.sum():.2f}" for j in o), flush=True)
    reg.save_model(str(OUT / "a6_reg.lgb"))

    # ---- end to end on held-out sequences: rebuild a6 from i0 columns only
    r2s, agree = [], []
    rd = _rd()
    for g, *_ in te[:40]:
        X = rd.read("train", int(g), targets=False)[0]
        a6, real_mk = X[:, 110].copy(), np.abs(X[:, 110] - MK) < 1e-3
        ch, F = marker_feats(X, 0)
        mk = np.zeros(len(X), bool); mk[ch[bst.predict(F, num_threads=24) > 0.5]] = True
        Fa, has = a6_feats(X, mk)
        rb = np.where(mk, MK, reg.predict(Fa, num_threads=24)).astype(np.float32)
        ok = has & real_mk.cumsum().astype(bool)
        r2s.append(1 - ((rb[ok] - a6[ok]) ** 2).mean() / a6[ok].var()); agree.append((mk == real_mk)[1:].mean())
    print(f"END-TO-END a6 rebuild from i0 columns (40 held-out seqs): R^2 {np.mean(r2s):.4f} (min {np.min(r2s):.4f}) | "
          f"marker agreement on all rows {np.mean(agree):.4f}")

    # ---- the same rule on instrument 1 (what the swapped sequences would get)
    rates = []
    for g, *_ in te[:40]:
        X = rd.read("train", int(g), targets=False)[0]
        ch1, F1 = marker_feats(X, 52)
        p1 = bst.predict(F1, num_threads=24) if len(ch1) else np.zeros(0)
        ch0, _ = marker_feats(X, 0)
        rates.append((len(ch0) / len(X), (np.abs(X[:, 110] - MK) < 1e-3).mean(), len(ch1) / len(X),
                      (p1 > 0.5).sum() / len(X), np.mean((p1 > 0.2) & (p1 < 0.8)) if len(p1) else 0))
    r = np.mean(rates, 0)
    print(f"ON INSTRUMENT 1: i0 price-change rate {r[0]:.4f} -> marker rate {r[1]:.4f} | i1 price-change rate {r[2]:.4f} "
          f"-> predicted marker rate {r[3]:.4f} | share of i1 change rows with an unsure prediction (0.2-0.8) {r[4]:.3f}")


if __name__ == "__main__":
    main()
