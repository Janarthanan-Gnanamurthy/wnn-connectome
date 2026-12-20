"""Is the GRU blind to small / signed feature changes (order-flow-like information)?
(1) census of |dx| magnitudes by column group; (2) cross-fitted stacker on H scored rows of the LB-best model:
LightGBM([p0,p1]) vs LightGBM([p0,p1] + sign(dx) and EMAs of sign(dx)).  CPU, read-only."""
import sys, io, random, time
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.signal import lfilter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
CLS = int(sys.argv[1]) if len(sys.argv) > 1 else 3; NSEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 48
H = sorted(random.Random(42).sample(range(1873), 256)); vc = NL.valid_classes()
P = np.load(NEXT / "runs" / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")
hs = [i for i, g in enumerate(H) if vc[g] == CLS][:NSEQ]
reader = NL.SeqReader(); t0 = time.time()
GR = {"i0_p": (0, 22), "i0_v": (22, 44), "i0_dp": (44, 48), "i0_dv": (48, 52), "i1_p": (52, 74), "i1_v": (74, 96), "i1_dp": (96, 100), "i1_dv": (100, 104), "a": (104, 112)}
USE = list(range(0, 52)) + list(range(74, 96)) + list(range(96, 104)) + [109, 110, 111]
AL = (0.5, 0.1, 0.02)
census = {k: [] for k in GR}; F = []; Yl = []; Pl = []; G = []
for n, i in enumerate(hs):
    g = H[i]; X, Y, S = reader.read("valid", int(g)); X = np.asarray(X, np.float32)
    dx = np.zeros_like(X); dx[1:] = X[1:] - X[:-1]
    if n < 12:
        for k, (a, b) in GR.items():
            d = np.abs(dx[99:, a:b]); d = d[d > 0]
            if d.size: census[k].append(np.percentile(d, [1, 10, 25, 50, 75]).tolist() + [float((np.abs(dx[99:, a:b]) > 0).mean()), float((d < 1e-3).mean()), float((d < 1e-2).mean())])
    sg = np.sign(dx[:, USE]).astype(np.float32)
    feats = [sg] + [lfilter([a], [1, -(1 - a)], sg, axis=0).astype(np.float32) for a in AL]
    idx = np.flatnonzero(S)
    F.append(np.concatenate([f[idx] for f in feats], 1)); Yl.append(np.clip(Y[idx], -2, 2)); Pl.append(np.clip(np.asarray(P[i])[idx], -2, 2)); G.append(np.full(len(idx), n))
print(f"class {CLS}: read {len(hs)} H seqs in {time.time()-t0:.0f}s")
print("1. |dx| census over nonzero changes (first 12 seqs; median across seqs): group  p1  p10  p25  p50  p75 | share of rows*cols changed | share of nonzero |dx| < 1e-3, < 1e-2")
for k, v in census.items():
    if v: m = np.median(np.array(v), 0); print(f"   {k:6s} {m[0]:.5f} {m[1]:.5f} {m[2]:.5f} {m[3]:.4f} {m[4]:.4f} | {m[5]:.4f} | {m[6]:.3f} {m[7]:.3f}")
F = np.concatenate(F); Y = np.concatenate(Yl).astype(np.float64); Pm = np.concatenate(Pl).astype(np.float64); G = np.concatenate(G)
print("rows", F.shape, "mem MB", F.nbytes >> 20)
def wp2(y, p, sel=None):
    out = []
    for k in range(2):
        yy, q = (y[:, k], p[:, k]) if sel is None else (y[sel, k], p[sel, k]); w = np.abs(yy); my = (w*yy).sum()/w.sum(); mq = (w*q).sum()/w.sum()
        out.append((w*(yy-my)*(q-mq)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(q-mq)**2).sum()))
    return float(np.mean(out))
nseq = len(hs); fold = np.arange(nseq) % 4; rf = fold[G]
par = dict(objective="regression", learning_rate=0.05, num_leaves=31, min_data_in_leaf=300, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0, verbose=-1, num_threads=4, seed=1)
def cv(Xf, rounds=250):
    out = np.zeros_like(Pm)
    for k in range(2):
        w = np.abs(Y[:, k])
        for f in range(4):
            tr = (rf != f) & (w > 0); te = rf == f
            m = lgb.train(par, lgb.Dataset(Xf[tr], Y[tr, k], weight=w[tr]), rounds); out[te, k] = m.predict(Xf[te])
    return out
t0 = time.time(); base = wp2(Y, Pm)
qa = cv(Pm.astype(np.float32)); print(f"2. raw model WP on these rows {base:.5f}; stacker [p0,p1] only (cross-fit) {wp2(Y, qa):.5f}  ({time.time()-t0:.0f}s)")
XB = np.concatenate([Pm.astype(np.float32), F], 1); qb = cv(XB); print(f"   stacker [p0,p1] + sign(dx) + EMAs of sign(dx) ({XB.shape[1]} feats, cross-fit) {wp2(Y, qb):.5f}  ({time.time()-t0:.0f}s)")
d = wp2(Y, qb) - wp2(Y, qa)
rng = np.random.default_rng(0); bs = []
seq_rows = [np.flatnonzero(G == s) for s in range(nseq)]
for _ in range(300):
    pick = np.concatenate([seq_rows[s] for s in rng.integers(0, nseq, nseq)]); bs.append(wp2(Y, qb, pick) - wp2(Y, qa, pick))
print(f"   gain of the sign features over the p-only stacker: {d:+.5f}  bootstrap 95% CI [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]  P>0 {(np.array(bs)>0).mean():.2f}")
print(f"   and vs the raw model: {wp2(Y, qb)-base:+.5f}")
