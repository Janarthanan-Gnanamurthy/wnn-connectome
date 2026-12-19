"""Target-distribution comparison WITHOUT the competition metric (user 2026-11-12: "comparing the wp scores is unfair.
compare how it captures target distribution with a different metric"). All-valid scored rows (1,873 seqs, pretrain
predictions from eval_all_valid.py), t0 and t1 pooled, clipped to [-2, 2] like the targets. CPU, read-only.

A. SHAPE -- does the histogram of predictions look like the histogram of targets? (lower = closer)
   W1    Wasserstein-1 (earth mover's) distance between the two value distributions
   KS    Kolmogorov-Smirnov: largest gap between the two CDFs
   JSD   Jensen-Shannon divergence of 80-bin histograms on [-2, 2], in bits (0 = identical, 1 = disjoint)
   QQ    mean |quantile_p - quantile_y| over the 1st..99th percentiles
   tail  99th pct of |p| / 99th pct of |y|   (1.0 = reaches as far out as the targets; higher = closer to 1 is better)
B. ROW BY ROW -- is the right value predicted on the right row?
   MAE / RMSE                     plain errors (lower = better)
   rho_s   Spearman rank correlation, unweighted (higher = better)
   sign    sign(p) == sign(y) on rows with y != 0 (higher = better)
   bin     |p| lands in the same size bin as |y|, bins [0,.25) [.25,.5) [.5,1) [1,1.5) [1.5,2]  (higher = better)
   bin+-1  same or neighbouring size bin (higher = better)
   big_dir / big_cap   rows |y| >= 1: direction right / share of the move predicted (higher = better)
usage: python anneal_dist2.py <allvalid dir> [<allvalid dir> ...]   (first dir wins for duplicate tags)"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

NEXT = Path(__file__).resolve().parent
CLASS_NAMES = ["fine", "u241", "u469", "coarse"]
dirs = [Path(d) for d in sys.argv[1:]]
SI = np.load(dirs[0] / "scored_index.npy")
for d in dirs[1:]:
    assert np.array_equal(np.load(d / "scored_index.npy"), SI), f"{d}: different scored rows"
g, st = SI[:, 0].astype(np.int64), SI[:, 1].astype(np.int64)
Yall = np.load(NEXT / "cache" / "y.npy", mmap_mode="r")
y = np.empty((len(g), 2), np.float64)
for s in np.unique(g):
    a, b = np.searchsorted(g, [s, s + 1])
    y[a:b] = np.clip(np.asarray(Yall[s], np.float32)[st[a:b]], -2, 2)
cls = np.load(NEXT / "folds" / "valid_unit_class.npy")[g]

preds = {}
for d in dirs:
    for t in json.load(open(d / "results.json"))["results"]:
        p = np.clip(np.load(d / f"{t}_scored_pred.npy").astype(np.float64), -2, 2)
        if t in preds:
            print(f"(duplicate {t} in {d.name}: max |diff| vs first copy {np.abs(p - preds[t]).max():.2e} -- hardware drift check)")
        else:
            preds[t] = p
order = sorted(preds, key=lambda t: (t != "L3H320_big2", t))
EDGES = np.array([0.25, 0.5, 1.0, 1.5])
QS = np.linspace(0.01, 0.99, 99)
HB = np.linspace(-2, 2, 81)


def jsd(a, b):
    pa = np.histogram(a, HB)[0].astype(np.float64) + 1e-12; pa /= pa.sum()
    pb = np.histogram(b, HB)[0].astype(np.float64) + 1e-12; pb /= pb.sum()
    m = 0.5 * (pa + pb)
    return float(0.5 * (pa * np.log2(pa / m)).sum() + 0.5 * (pb * np.log2(pb / m)).sum())


def metrics(yy, pp, ys_sorted):
    yf, pf = yy.ravel(), pp.ravel()
    ps = np.sort(pf)
    allv = np.concatenate([ys_sorted, ps])
    ks = float(np.max(np.abs(np.searchsorted(ys_sorted, allv, "right") / len(ys_sorted)
                              - np.searchsorted(ps, allv, "right") / len(ps))))
    nz = yf != 0
    by, bp = np.searchsorted(EDGES, np.abs(yf), "right"), np.searchsorted(EDGES, np.abs(pf), "right")
    big = np.abs(yf) >= 1.0
    return dict(W1=float(np.mean(np.abs(ps - ys_sorted))), KS=ks, JSD=jsd(yf, pf),
                QQ=float(np.mean(np.abs(np.quantile(pf, QS) - np.quantile(yf, QS)))),
                tail=float(np.quantile(np.abs(pf), 0.99) / np.quantile(np.abs(yf), 0.99)),
                MAE=float(np.mean(np.abs(pf - yf))), RMSE=float(np.sqrt(np.mean((pf - yf) ** 2))),
                rho_s=float(np.corrcoef(rankdata(pf), rankdata(yf))[0, 1]),
                sign=float(np.mean(np.sign(pf[nz]) == np.sign(yf[nz]))),
                bin=float(np.mean(by == bp)), bin1=float(np.mean(np.abs(by - bp) <= 1)),
                big_dir=float(np.mean(np.sign(pf[big]) == np.sign(yf[big]))),
                big_cap=float(np.mean(pf[big] * np.sign(yf[big])) / np.mean(np.abs(yf[big]))))


LOWER = {"W1", "KS", "JSD", "QQ", "MAE", "RMSE"}
A = ["W1", "KS", "JSD", "QQ", "tail"]
B = ["MAE", "RMSE", "rho_s", "sign", "bin", "bin1", "big_dir", "big_cap"]
print(f"All-valid scored rows: {len(g):,} x 2 targets. Models: {', '.join(order)}\n")
for scope, sel in [("ALL", np.ones(len(g), bool)), ("NON-FINE", cls != 0), ("COARSE", cls == 3),
                   ("U469", cls == 2), ("U241", cls == 1), ("FINE", cls == 0)]:
    ys = np.sort(y[sel].ravel())
    res = {t: metrics(y[sel], preds[t][sel], ys) for t in order}
    for name, cols in (("A. shape of the value distribution", A), ("B. row-by-row agreement", B)):
        best = {}
        for c in cols:
            vals = {t: res[t][c] for t in order}
            best[c] = (min(vals, key=lambda t: abs(vals[t] - 1)) if c == "tail" else
                       min(vals, key=vals.get) if c in LOWER else max(vals, key=vals.get))
        print(f"== {scope} ({sel.sum():,} rows) -- {name}   (* = best)")
        print(f"  {'model':13s} " + " ".join(f"{c:>9s}" for c in cols))
        for t in order:
            print(f"  {t:13s} " + " ".join(f"{res[t][c]:8.4f}{'*' if best[c] == t else ' '}" for c in cols))
    print()
