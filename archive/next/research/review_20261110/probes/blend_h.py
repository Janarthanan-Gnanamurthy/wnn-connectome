"""Blend analysis on saved H predictions (CPU, read-only). Base = LB-best 3x320 ft e2."""
import json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.clip(np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
idx = np.flatnonzero(M.ravel()); sid = (idx // T).astype(np.int64)
ys = Y.reshape(-1, 2)[idx].astype(np.float64); w = np.abs(ys); del Y
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
NF = np.flatnonzero(VC != 0); CO = np.flatnonzero(VC == 3); ALL = np.arange(256)
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
UNCH = np.array([not cat[g]["chained"] for g in H]); NFU = np.flatnonzero((VC != 0) & UNCH)
def moms(p):
    m = np.zeros((256, 2, 6))
    for k in range(2):
        m[:, k, 0] = np.bincount(sid, w[:, k], 256); m[:, k, 1] = np.bincount(sid, w[:, k] * ys[:, k], 256)
        m[:, k, 2] = np.bincount(sid, w[:, k] * ys[:, k] ** 2, 256); m[:, k, 3] = np.bincount(sid, w[:, k] * p[:, k], 256)
        m[:, k, 4] = np.bincount(sid, w[:, k] * p[:, k] ** 2, 256); m[:, k, 5] = np.bincount(sid, w[:, k] * ys[:, k] * p[:, k], 256)
    return m
def wp_s(s):
    W, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))).mean(-1)
def wp(m, ix=ALL): return float(wp_s(m[ix].sum(0)))
rng = np.random.default_rng(0)
def boot(a, b, ix, nb=2000):
    n = len(ix); C = rng.multinomial(n, np.full(n, 1 / n), size=nb).astype(np.float64)
    d = wp_s((C @ a[ix].reshape(n, -1)).reshape(nb, 2, 6)) - wp_s((C @ b[ix].reshape(n, -1)).reshape(nb, 2, 6))
    return np.percentile(d, 2.5), np.percentile(d, 97.5), (d > 0).mean()
def drop3(a, b, ix):
    full = wp(a, ix) - wp(b, ix)
    inf = np.array([full - (wp(a, ix[ix != i]) - wp(b, ix[ix != i])) for i in ix])
    k = np.ones(len(ix), bool); k[np.argsort(-inf)[:3]] = False
    return wp(a, ix[k]) - wp(b, ix[k]), (inf > 0).mean()
def load(rel):
    P = np.asarray(np.load(R / rel, mmap_mode="r"))
    assert P.shape == (256, T, 2), (rel, P.shape)
    return np.clip(P.reshape(-1, 2)[idx].astype(np.float64), -2, 2)
def wcorr(a, b):
    out = []
    for k in range(2):
        ww = w[:, k]; ma = (ww * a[:, k]).sum() / ww.sum(); mb = (ww * b[:, k]).sum() / ww.sum()
        out.append((ww * (a[:, k] - ma) * (b[:, k] - mb)).sum() / np.sqrt((ww * (a[:, k] - ma) ** 2).sum() * (ww * (b[:, k] - mb) ** 2).sum()))
    return float(np.mean(out))
E = "oof/ema_epoch%02d_pred.npy"
MODELS = json.loads(Path(sys.argv[1]).read_text())
P = {}
for tag, rel, ep in MODELS:
    try: P[tag] = load(f"{rel}/{E % ep}")
    except Exception as e: print("LOAD FAIL", tag, repr(e))
base_tag = MODELS[0][0]; base = P[base_tag]; mb = moms(base)
print(f"scored rows {len(idx)}; base = {base_tag}: all {wp(mb):.5f} NF {wp(mb, NF):.5f} coarse {wp(mb, CO):.5f}")
print(f"{'partner':28s} {'all':>7s} {'NF':>7s} {'corr':>6s} | blend 50/50: dAll   dNF [95% CI] P>0  d3   help | NFunch | best a: dNF")
for tag in P:
    if tag == base_tag: continue
    p = P[tag]; mp = moms(p); c = wcorr(base, p)
    bl = moms(0.5 * base + 0.5 * p)
    lo, hi, pr = boot(bl, mb, NF); d3, hp = drop3(bl, mb, NF)
    best = max(((wp(moms((1 - a) * base + a * p), NF) - wp(mb, NF)), a) for a in (0.2, 0.3, 0.4, 0.5, 0.6))
    print(f"{tag:28s} {wp(mp):.5f} {wp(mp, NF):.5f} {c:.4f} | {wp(bl)-wp(mb):+.4f} {wp(bl, NF)-wp(mb, NF):+.4f} [{lo:+.4f},{hi:+.4f}] {pr:.2f} {d3:+.4f} {100*hp:.0f}% | {wp(bl, NFU)-wp(mb, NFU):+.4f} | a={best[1]:.1f}: {best[0]:+.4f}")
# multi-member blends
for combo in json.loads(Path(sys.argv[2]).read_text()):
    if not all(t in P for t in combo): print("skip", combo); continue
    avg = sum(P[t] for t in combo) / len(combo); bl = moms(avg)
    lo, hi, pr = boot(bl, mb, NF); d3, hp = drop3(bl, mb, NF)
    print(f"MEAN{combo}: dAll {wp(bl)-wp(mb):+.4f} dNF {wp(bl, NF)-wp(mb, NF):+.4f} [{lo:+.4f},{hi:+.4f}] P{pr:.2f} d3 {d3:+.4f} help {100*hp:.0f}% coarse {wp(bl, CO)-wp(mb, CO):+.4f} NFunch {wp(bl, NFU)-wp(mb, NFU):+.4f}")
