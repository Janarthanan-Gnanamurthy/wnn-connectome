"""kill_audit helpers: read h_moments.npz, score subsets, paired comparisons. CPU, tiny."""
import json
import random
from pathlib import Path

import numpy as np

P1 = Path(__file__).resolve().parent
NEXT = Path("D:/wnn_connectome_starterpack/next")
Z = np.load(P1 / "h_moments.npz", allow_pickle=False)
NAMES = [str(n) for n in Z["names"]]
PM = Z["pm"]            # (F, 256, 2, 3)  Sp, Spp, Syp
YM = Z["ymom"]          # (256, 2, 3)     W, Sy, Syy
H = [int(h) for h in Z["H"]]
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
_cat = {c["g"]: c for c in json.loads((NEXT / "runs" / "seq_categories_H.json").read_text())}
UNCH = np.array([not _cat[g]["chained"] for g in H])
ALL = np.arange(256)
NF = np.flatnonzero(VC != 0)
FINE = np.flatnonzero(VC == 0)
C1 = np.flatnonzero(VC == 1)
C2 = np.flatnonzero(VC == 2)
CO = np.flatnonzero(VC == 3)
NFU = np.flatnonzero((VC != 0) & UNCH)
NFC = np.flatnonzero((VC != 0) & ~UNCH)
UN = np.flatnonzero(UNCH)
IDX = {n: i for i, n in enumerate(NAMES)}


def find(run, ep):
    """run = unique substring of the run folder (prefix match on the last folder), ep int."""
    suf = f"/oof/ema_epoch{ep:02d}_pred.npy"
    stems = [(n, n[: -len(suf)]) for n in NAMES if n.endswith(suf)]
    if "/" in run:      # nested path prefix
        c = [n for n, s in stems if s.startswith(run)]
    else:               # top-level run folder prefix
        c = [n for n, s in stems if "/" not in s and s.startswith(run)]
    if len(c) != 1:
        c2 = [n for n in c if n[: -len(suf)] == run]
        if len(c2) == 1:
            c = c2
    if len(c) != 1:
        raise KeyError(f"{run} e{ep}: {len(c)} matches {c[:4]}")
    return IDX[c[0]]


def mom(run, ep=None):
    i = run if isinstance(run, (int, np.integer)) else find(run, ep)
    return PM[i]


def wp_sums(y, p):
    """y (...,2,3) summed W,Sy,Syy; p (...,2,3) summed Sp,Spp,Syp -> mean r over 2 targets."""
    W, Sy, Syy = y[..., 0], y[..., 1], y[..., 2]
    Sp, Spp, Syp = p[..., 0], p[..., 1], p[..., 2]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))
    return r.mean(-1)


def wp(m, idx=ALL):
    return float(wp_sums(YM[idx].sum(0), m[idx].sum(0)))


def combine_targets(m0, m1):
    """Specialists: target 0 from m0, target 1 from m1."""
    m = m0.copy(); m[:, 1] = m1[:, 1]
    return m


def avg_preds_not_possible():
    raise NotImplementedError("blends need raw predictions (cross moments between models are not stored)")


def boot(a, b, idx, n_boot=2000, seed=0):
    """Paired bootstrap over sequences of WP(a)-WP(b) on subset idx."""
    n = len(idx)
    rng = np.random.default_rng(seed)
    C = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)
    yb = (C @ YM[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    ab = (C @ a[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    bb = (C @ b[idx].reshape(n, -1)).reshape(n_boot, 2, 3)
    d = wp_sums(yb, ab) - wp_sums(yb, bb)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), float((d > 0).mean())


def loo(a, b, idx):
    """influence of each sequence on the delta (delta_full - delta_without_i)."""
    ys, as_, bs = YM[idx].sum(0), a[idx].sum(0), b[idx].sum(0)
    full = wp_sums(ys, as_) - wp_sums(ys, bs)
    inf = np.array([full - (wp_sums(ys - YM[i], as_ - a[i]) - wp_sums(ys - YM[i], bs - b[i])) for i in idx])
    return float(full), inf


def cmp(a, b, idx=NF):
    full, inf = loo(a, b, idx)
    k = np.ones(len(idx), bool); k[np.argsort(-inf)[:3]] = False
    k2 = np.ones(len(idx), bool); k2[np.argsort(inf)[:3]] = False
    lo, hi, p = boot(a, b, idx)
    return dict(d=full, lo=lo, hi=hi, p=p, drop3=wp(a, idx[k]) - wp(b, idx[k]),
                dropworst3=wp(a, idx[k2]) - wp(b, idx[k2]), helped=float((inf > 0).mean()))


def line(a, b):
    """One-line summary: total, non-fine (CI, P, drop-best-3, helped), unchained non-fine, per class."""
    t = wp(a) - wp(b)
    c = cmp(a, b, NF)
    u = wp(a, NFU) - wp(b, NFU)
    per = " ".join(f"{wp(a, ix) - wp(b, ix):+.4f}" for ix in (FINE, C1, C2, CO))
    return (f"tot {t:+.4f} | NF {c['d']:+.4f} [{c['lo']:+.4f},{c['hi']:+.4f}] P{c['p']:.2f} d3 {c['drop3']:+.4f} "
            f"help {100 * c['helped']:.0f}% | NFunch {u:+.4f} | f/1/2/co {per}")


def scores(m):
    return dict(all=wp(m), nf=wp(m, NF), fine=wp(m, FINE), c1=wp(m, C1), c2=wp(m, C2), co=wp(m, CO),
                nfu=wp(m, NFU), un=wp(m, UN))
