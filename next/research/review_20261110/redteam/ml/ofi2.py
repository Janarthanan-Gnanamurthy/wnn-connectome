"""Residual stacker (init_score = model prediction) on H scored rows of the LB-best model: do sign(dx) features and their EMAs
(order-flow-like information, incl. changes too small for the LayerNorm'd linear input to see) add anything?  CPU, read-only."""
import sys, io, random, time
from pathlib import Path
import numpy as np, lightgbm as lgb
from scipy.signal import lfilter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
CLS = int(sys.argv[1]) if len(sys.argv) > 1 else 3; NSEQ = int(sys.argv[2]) if len(sys.argv) > 2 else 96
H = sorted(random.Random(42).sample(range(1873), 256)); vc = NL.valid_classes()
P = np.load(NEXT / "runs" / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")
M = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
hs = [i for i, g in enumerate(H) if vc[g] == CLS][:NSEQ]
ntot = sum(int(np.asarray(M[H[i], 99:]).sum()) for i in hs)
USE = list(range(0, 44)) + list(range(48, 52)) + list(range(74, 96)); AL = (0.5, 0.1, 0.02); NFE = len(USE) * (1 + len(AL))
F = np.zeros((ntot, NFE), np.float32); Y = np.zeros((ntot, 2)); Pm = np.zeros((ntot, 2)); G = np.zeros(ntot, np.int32)
reader = NL.SeqReader(); t0 = time.time(); o = 0
for n, i in enumerate(hs):
    g = H[i]; X, Yy, S = reader.read("valid", int(g)); X = np.asarray(X, np.float32)
    sg = np.zeros((20000, len(USE)), np.float32); sg[1:] = np.sign(X[1:, USE] - X[:-1, USE])
    idx = np.flatnonzero(S); k = len(idx)
    F[o:o+k, :len(USE)] = sg[idx]
    for j, a in enumerate(AL): F[o:o+k, len(USE)*(j+1):len(USE)*(j+2)] = lfilter([a], [1, -(1 - a)], sg, axis=0)[idx]
    Y[o:o+k] = np.clip(Yy[idx], -2, 2); Pm[o:o+k] = np.clip(np.asarray(P[i])[idx], -2, 2); G[o:o+k] = n; o += k
assert o == ntot; print(f"class {CLS}: {len(hs)} H seqs, {ntot} scored rows, {NFE} sign features, read {time.time()-t0:.0f}s")
def wp2(y, p, sel=None):
    out = []
    for k in range(2):
        yy, q = (y[:, k], p[:, k]) if sel is None else (y[sel, k], p[sel, k]); w = np.abs(yy); my = (w*yy).sum()/w.sum(); mq = (w*q).sum()/w.sum()
        out.append((w*(yy-my)*(q-mq)).sum()/np.sqrt((w*(yy-my)**2).sum()*(w*(q-mq)**2).sum()))
    return float(np.mean(out))
nseq = len(hs); fold = np.arange(nseq) % 4; rf = fold[G]; base = wp2(Y, Pm)
def cv(Xf, rounds, par):
    out = Pm.copy()
    for k in range(2):
        w = np.abs(Y[:, k])
        for f in range(4):
            tr = (rf != f) & (w > 0); te = rf == f
            m = lgb.train(par, lgb.Dataset(Xf[tr], Y[tr, k], weight=w[tr], init_score=Pm[tr, k]), rounds); out[te, k] = Pm[te, k] + m.predict(Xf[te], raw_score=True)
    return out
rng = np.random.default_rng(0); seq_rows = [np.flatnonzero(G == s) for s in range(nseq)]
def ci(qa, qb):
    bs = []
    for _ in range(300):
        pick = np.concatenate([seq_rows[s] for s in rng.integers(0, nseq, nseq)]); bs.append(wp2(Y, qb, pick) - wp2(Y, qa, pick))
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5), (np.array(bs) > 0).mean()
XA = Pm.astype(np.float32); XB = np.concatenate([XA, F], 1); del F
print(f"raw model WP {base:.5f}")
for rounds, leaves, mdl in ((40, 7, 2000), (120, 15, 1000)):
    par = dict(objective="regression", learning_rate=0.03, num_leaves=leaves, min_data_in_leaf=mdl, feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, num_threads=4, seed=1)
    t0 = time.time(); qa = cv(XA, rounds, dict(par, feature_fraction=1.0)); qb = cv(XB, rounds, par)
    lo, hi, pr = ci(qa, qb); lo2, hi2, pr2 = ci(Pm, qb)
    print(f"residual GBM {rounds} trees x {leaves} leaves: [p0,p1] only {wp2(Y, qa)-base:+.5f}; + sign features {wp2(Y, qb)-base:+.5f}; sign-feature gain {wp2(Y, qb)-wp2(Y, qa):+.5f} [{lo:+.5f},{hi:+.5f}] P>0 {pr:.2f}; vs raw model CI [{lo2:+.5f},{hi2:+.5f}] P>0 {pr2:.2f}  ({time.time()-t0:.0f}s)")
# weighted ridge on the residual (linear, cross-fit)
Fz = XB[:, 2:]; mu = Fz.mean(0); sd = Fz.std(0) + 1e-6
for lam in (1e3, 1e4):
    out = Pm.copy()
    for k in range(2):
        w = np.abs(Y[:, k]); r = Y[:, k] - Pm[:, k]
        for f in range(4):
            tr = rf != f; te = rf == f; Z = (Fz[tr] - mu) / sd; A = (Z * w[tr, None]).T @ Z; b = (Z * w[tr, None]).T @ r[tr]
            beta = np.linalg.solve(A + lam * np.eye(A.shape[0]), b); out[te, k] = Pm[te, k] + ((Fz[te] - mu) / sd) @ beta
    lo, hi, pr = ci(Pm, out); print(f"weighted ridge residual on sign features, lambda {lam:g}: {wp2(Y, out)-base:+.5f} [{lo:+.5f},{hi:+.5f}] P>0 {pr:.2f}")
