"""Cross-fitted output recalibration to the SCORED tilted mean E_w[y | p, class], on all 1,873 valid sequences.
Model = a PRETRAIN checkpoint (never saw valid) from next/runs/allvalid_20261110. Chain-grouped 5 folds. CPU, read-only."""
import sys, io, json
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); AV = NEXT / "runs" / "allvalid_20261110"; T = 20000
TAG = sys.argv[1] if len(sys.argv) > 1 else "L3H320_big2"
SI = np.load(AV / "scored_index.npy"); g = SI[:, 0].astype(np.int64); st = SI[:, 1].astype(np.int64)
Yall = np.load(NEXT / "cache" / "y.npy", mmap_mode="r")
y = np.empty((len(g), 2), np.float64)
for s in range(1873):
    a, b = np.searchsorted(g, [s, s + 1]); y[a:b] = np.clip(np.asarray(Yall[s], np.float32)[st[a:b]], -2, 2)
p = np.clip(np.load(AV / f"{TAG}_scored_pred.npy").astype(np.float64), -2, 2)
F = json.loads((NEXT / "folds" / "folds_K5_chain2026.json").read_text()); fold = np.array(F["fold"]); VC = np.array(F["unit_class"])
vc2 = np.load(NEXT / "folds" / "valid_unit_class.npy"); assert (vc2 == VC).all()
cls = VC[g]; fr = fold[g]; w = np.abs(y)
def moms(pp):
    m = np.zeros((1873, 2, 6))
    for k in range(2):
        m[:, k, 0] = np.bincount(g, w[:, k], 1873); m[:, k, 1] = np.bincount(g, w[:, k]*y[:, k], 1873); m[:, k, 2] = np.bincount(g, w[:, k]*y[:, k]**2, 1873)
        m[:, k, 3] = np.bincount(g, w[:, k]*pp[:, k], 1873); m[:, k, 4] = np.bincount(g, w[:, k]*pp[:, k]**2, 1873); m[:, k, 5] = np.bincount(g, w[:, k]*y[:, k]*pp[:, k], 1873)
    return m
def wp_s(s):
    W, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy*Sp/W) / np.sqrt((Syy - Sy*Sy/W) * (Spp - Sp*Sp/W))).mean(-1)
ALL = np.arange(1873); NF = np.flatnonzero(VC != 0); CL = [np.flatnonzero(VC == c) for c in range(4)]
mb = moms(p); print(f"{TAG}: all {wp_s(mb.sum(0)):.5f} NF {wp_s(mb[NF].sum(0)):.5f} per class {[round(float(wp_s(mb[c].sum(0))),4) for c in CL]}")
rng = np.random.default_rng(0)
def boot(ma, ix, nb=1000):
    n = len(ix); C = rng.multinomial(n, np.full(n, 1/n), size=nb).astype(np.float64)
    d = wp_s((C @ ma[ix].reshape(n, -1)).reshape(nb, 2, 6)) - wp_s((C @ mb[ix].reshape(n, -1)).reshape(nb, 2, 6))
    return np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()
def pav(v, wt):
    v = list(v); wt = list(wt); out_v, out_w, out_n = [], [], []
    for a, b in zip(v, wt):
        out_v.append(a); out_w.append(b); out_n.append(1)
        while len(out_v) > 1 and out_v[-2] > out_v[-1]:
            ww = out_w[-2] + out_w[-1]; vv = (out_v[-2]*out_w[-2] + out_v[-1]*out_w[-1]) / ww; nn = out_n[-2] + out_n[-1]
            out_v[-2:] = [vv]; out_w[-2:] = [ww]; out_n[-2:] = [nn]
    return np.repeat(out_v, out_n)
def fit_apply(tr, te, k, NB, mono, key_tr=None, key_te=None):
    edges = np.quantile(p[tr, k], np.linspace(0, 1, NB + 1)[1:-1]); bt = np.searchsorted(edges, p[tr, k]); be = np.searchsorted(edges, p[te, k])
    sw = np.bincount(bt, w[tr, k], NB); t = np.bincount(bt, w[tr, k]*y[tr, k], NB) / np.maximum(sw, 1e-9)
    if mono: t = pav(t, np.maximum(sw, 1e-9))
    # linear interpolation between bin centres (mean p per bin) to avoid a step function
    cen = np.bincount(bt, p[tr, k], NB) / np.maximum(np.bincount(bt, minlength=NB), 1)
    return np.interp(p[te, k], cen, t)
def report(nm, q, insample=None):
    m = moms(q); lo, hi, pr = boot(m, ALL); lo2, hi2, pr2 = boot(m, NF)
    s = f"{nm:52s} all {wp_s(m.sum(0))-wp_s(mb.sum(0)):+.5f} [{lo:+.5f},{hi:+.5f}] P{pr:.2f} | NF {wp_s(m[NF].sum(0))-wp_s(mb[NF].sum(0)):+.5f} [{lo2:+.5f},{hi2:+.5f}] P{pr2:.2f} | class " + " ".join(f"{wp_s(m[c].sum(0))-wp_s(mb[c].sum(0)):+.4f}" for c in CL)
    print(s)
for NB, mono in ((20, False), (20, True), (60, True), (150, True)):
    q = p.copy(); qin = p.copy()
    for c in range(4):
        sc = cls == c
        for k in range(2):
            for f in range(5):
                tr = np.flatnonzero(sc & (fr != f)); te = np.flatnonzero(sc & (fr == f)); q[te, k] = fit_apply(tr, te, k, NB, mono)
            a = np.flatnonzero(sc); qin[a, k] = fit_apply(a, a, k, NB, mono)
    report(f"per class x target, {NB} bins{', monotone' if mono else ''}: CROSS-FIT", q); report("     same, in-sample", qin)
for NB, mono in ((60, True),):
    q = p.copy()
    for k in range(2):
        for f in range(5):
            tr = np.flatnonzero(fr != f); te = np.flatnonzero(fr == f); q[te, k] = fit_apply(tr, te, k, NB, mono)
    report(f"class-agnostic per target, {NB} bins, monotone: CROSS-FIT", q)
# per-class affine (cross-fit): scale+offset per class and target by weighted least squares
q = p.copy()
for c in range(4):
    sc = cls == c
    for k in range(2):
        for f in range(5):
            tr = np.flatnonzero(sc & (fr != f)); te = np.flatnonzero(sc & (fr == f)); ww = w[tr, k]
            mp_, my_ = (ww*p[tr, k]).sum()/ww.sum(), (ww*y[tr, k]).sum()/ww.sum(); b = (ww*(p[tr, k]-mp_)*(y[tr, k]-my_)).sum()/(ww*(p[tr, k]-mp_)**2).sum()
            q[te, k] = my_ + b*(p[te, k]-mp_)
report("per class x target affine: CROSS-FIT", q)
# 2-D map per class: bins on (p0,p1)
for NB in (8, 14):
    q = p.copy()
    for c in range(4):
        sc = cls == c
        for f in range(5):
            tr = np.flatnonzero(sc & (fr != f)); te = np.flatnonzero(sc & (fr == f))
            e0 = np.quantile(p[tr, 0], np.linspace(0, 1, NB+1)[1:-1]); e1 = np.quantile(p[tr, 1], np.linspace(0, 1, NB+1)[1:-1])
            bt = np.searchsorted(e0, p[tr, 0])*NB + np.searchsorted(e1, p[tr, 1]); be = np.searchsorted(e0, p[te, 0])*NB + np.searchsorted(e1, p[te, 1])
            for k in range(2):
                sw = np.bincount(bt, w[tr, k], NB*NB); t = np.bincount(bt, w[tr, k]*y[tr, k], NB*NB); 
                # shrink toward the 1-D model output mean of the bin when weight is small
                pm = np.bincount(bt, w[tr, k]*p[tr, k], NB*NB)
                val = (t + 50.0 * pm / np.maximum(sw, 1e-9) * (sw > 0)) / (sw + 50.0)
                val = np.where(sw > 0, val, np.nan); out = val[be]; out = np.where(np.isnan(out), p[te, k], out); q[te, k] = out
    report(f"per class 2-D ({NB}x{NB}) tilted mean, shrunk: CROSS-FIT", q)
