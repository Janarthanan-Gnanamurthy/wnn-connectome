"""How well do the teacher-annealing pretrains capture the TARGET DISTRIBUTION (user 2026-11-12: "comparing the WP scores
with LB best is unfair, we should see how good it captures the target distribution")? All-valid scored rows (1,873 seqs,
eval_all_valid.py predictions), both targets pooled, per tick class. CPU, read-only.
  sd_ratio   std(p) / std(y)                      1.0 = same spread as the targets
  slope      |y|-weighted regression y ~ p        1.0 = calibrated; > 1 predictions too timid, < 1 too bold
             (an ideal causal predictor E[y|past] has slope 1 and sd_ratio ~= its correlation, i.e. < 1)
  big_cap    rows |y| >= 1: mean(p * sign(y)) / mean(|y|)   share of a big move the model predicts (signed)
  big_dir    rows |y| >= 1: sign(p) == sign(y)
  q99 p/y    99th pct of |p| / 99th pct of |y|     tail reach
  W1         Wasserstein-1 distance between the p and y value distributions (lower = closer shapes)
  WP         the metric (|y|-weighted Pearson, mean of t0/t1)
usage: python anneal_dist.py <allvalid dir> [<allvalid dir> ...]   (tags from all dirs; same scored_index required)"""
import json
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
CLASS_NAMES = ["fine", "u241", "u469", "coarse"]
dirs = [Path(d) for d in sys.argv[1:]] or [NEXT / "runs/pod_anneal_20261111/podlogs/runs/allvalid_anneal"]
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

preds, notes = {}, {}
for d in dirs:
    res = json.load(open(d / "results.json"))["results"]
    for t in res:
        if t not in preds:
            preds[t] = np.clip(np.load(d / f"{t}_scored_pred.npy").astype(np.float64), -2, 2)
            notes[t] = res[t].get("note", "")


def wp(yy, pp):
    out = []
    for k in range(2):
        w = np.abs(yy[:, k]); W = w.sum()
        my, mp = (w * yy[:, k]).sum() / W, (w * pp[:, k]).sum() / W
        cov = (w * (yy[:, k] - my) * (pp[:, k] - mp)).sum()
        out.append(cov / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))


def stats(yy, pp):
    yf, pf = yy.ravel(), pp.ravel()
    w = np.abs(yf)
    my, mp = np.average(yf, weights=w), np.average(pf, weights=w)
    slope = np.average((yf - my) * (pf - mp), weights=w) / np.average((pf - mp) ** 2, weights=w)
    big = np.abs(yf) >= 1.0
    sgn = np.sign(yf[big])
    n = min(len(yf), 400_000)
    ix = np.random.default_rng(0).choice(len(yf), n, replace=False) if len(yf) > n else np.arange(len(yf))
    w1 = float(np.mean(np.abs(np.sort(pf[ix]) - np.sort(yf[ix]))))
    return dict(sd_ratio=pf.std() / yf.std(), slope=slope,
                big_cap=float(np.mean(pf[big] * sgn) / np.mean(np.abs(yf[big]))) if big.any() else float("nan"),
                big_dir=float(np.mean(np.sign(pf[big]) == sgn)) if big.any() else float("nan"),
                q99=float(np.quantile(np.abs(pf), 0.99) / np.quantile(np.abs(yf), 0.99)), W1=w1, WP=wp(yy, pp))


order = sorted(preds, key=lambda t: (t != "L3H320_big2", t))
cols = ["sd_ratio", "slope", "big_cap", "big_dir", "q99", "W1", "WP"]
print(f"All-valid scored rows: {len(g):,} rows x 2 targets, {len(np.unique(g))} seqs; big rows |y|>=1: "
      f"{(np.abs(y) >= 1).mean():.1%} of values\n")
for scope, sel in [("ALL", np.ones(len(g), bool)), ("NON-FINE", cls != 0)] + [(c.upper(), cls == k) for k, c in enumerate(CLASS_NAMES)]:
    print(f"== {scope} ({sel.sum():,} rows)   target sd {y[sel].std():.3f}")
    print(f"  {'model':14s} " + " ".join(f"{c:>8s}" for c in cols))
    for t in order:
        s = stats(y[sel], preds[t][sel])
        print(f"  {t:14s} " + " ".join(f"{s[c]:8.4f}" for c in cols))
    print()
print("notes: " + "; ".join(f"{t} = {notes[t]}" for t in order))
