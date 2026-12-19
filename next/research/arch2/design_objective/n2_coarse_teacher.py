"""n2 (shares setup with n1). DIAGNOSTIC (training-free, CPU, cached predictions only): where is the label noise a student trains on, at which
time scale, and how much of it does a K-row look-ahead soft label remove?

Rows: H (256 held-out valid sequences, same split as research/labels/a1), ALL rows t>=99 (the rows a student trains on),
training weights w = |clip y| + 0.1. ckbest is out-of-sample on H.

g  := causal readout m_0 (per-class weighted ridge on ckbest's own (p0,p1)) -- stand-in for E[y|past]
mK := proxy look-ahead teacher (a1 features: ckbest predictions at rows t..t+K, segment structure in (t,t+K]),
      fitted per class / target with weights |y|+0.1 on one half of H (stride-2 rows), applied to the other half.
Label noise seen by the student (w.r.t. g):
   hard labels : e_h = y - g
   soft labels : e_s = alpha*(y - mK) + (mK - g)          (target alpha*y + (1-alpha)*mK)
Long-run variance at block length L (weighted residual sums over non-overlapping blocks, constant direction):
   LRV(L) = sum_b (sum_{t in b} w_t e_t)^2 / sum_t w_t
 L=1 -> plain weighted noise variance; large L -> noise that is replicated over long stretches (what limits the
 effective sample size of slowly varying directions).  SNR multiplier = LRV_h(L) / LRV_s(L).
Also: same in the 'prediction direction' phi = g - mean(g) (sum w e phi), and the share of LRV_h(L=2000) carried by rows
with no target change within the next 25 rows ('quiet' rows).
"""
import json, random, sys, time
from pathlib import Path
import numpy as np

C = Path(r"D:\wnn_connectome_starterpack\next\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\arch2\design_objective")
T = 20000; WARM = 99
H = sorted(random.Random(42).sample(range(1873), 256))
Y = np.load(C / "y.npy", mmap_mode="r"); P = np.load(C / "ckbest.npy", mmap_mode="r")
cls = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
Hy = np.clip(np.asarray(Y[H], np.float32), -2, 2)
Hp = np.asarray(P[H], np.float32)
Hc = cls[H]
rng = np.random.RandomState(7)
half = np.zeros(256, int)
for c in range(4):
    ix = np.where(Hc == c)[0]; rng.shuffle(ix); half[ix[: len(ix) // 2]] = 1

chg = np.zeros((256, T), bool)
chg[:, 1:] = np.any(Hy[:, 1:] != Hy[:, :-1], axis=-1)
nxt = np.full((256, T), T, np.int64)
for i in range(256):
    idx = np.where(chg[i])[0]
    pos = np.searchsorted(idx, np.arange(T), side="right")
    nxt[i] = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)], T)
dist_next = nxt - np.arange(T)[None, :]
CS = np.cumsum(chg, axis=1).astype(np.float32)
lag_grid = [1, 2, 3, 5, 8, 12, 16, 25, 35, 50, 75, 100, 150, 200]
rows = np.arange(WARM, T)


def feats(i, K):
    p = Hp[i]; r = rows
    f = [np.ones(len(r)), p[r, 0], p[r, 1]]
    if K > 0:
        for d in [d for d in lag_grid if d <= K]:
            rr = np.minimum(r + d, T - 1); f += [p[rr, 0], p[rr, 1]]
        tau = np.minimum(np.minimum(r + K, nxt[i, r] - 1), T - 1)
        noc = (nxt[i, r] > r + K).astype(np.float32)
        f += [p[tau, 0], p[tau, 1], noc, noc * p[tau, 0], noc * p[tau, 1],
              np.minimum(dist_next[i, r], K + 1) / (K + 1.0),
              (CS[i, np.minimum(r + K, T - 1)] - CS[i, r]) / max(1.0, K / 10.0)]
    return np.stack(f, 1).astype(np.float64)


def crossfit(K, lam=1e-3):
    pred = np.zeros((256, len(rows), 2), np.float32)
    for c in range(4):
        for h in range(2):
            tr = [i for i in range(256) if Hc[i] == c and half[i] != h]
            te = [i for i in range(256) if Hc[i] == c and half[i] == h]
            A = [None, None]; b = [None, None]
            for i in tr:
                X = feats(i, K)[::2]; yy = Hy[i, rows][::2]
                for j in range(2):
                    w = np.abs(yy[:, j]) + 0.1
                    Aj = (X * w[:, None]).T @ X; bj = (X * w[:, None]).T @ yy[:, j]
                    A[j] = Aj if A[j] is None else A[j] + Aj; b[j] = bj if b[j] is None else b[j] + bj
            betas = []
            for j in range(2):
                Aj = A[j].copy(); s = lam * np.trace(Aj) / Aj.shape[0]
                Aj += s * np.eye(Aj.shape[0]); Aj[0, 0] -= s
                betas.append(np.linalg.solve(Aj, b[j]))
            for i in te:
                X = feats(i, K)
                for j in range(2):
                    pred[i, :, j] = X @ betas[j]
    return pred


def wp1(y, p, w):
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))


Ls = [1, 25, 100, 500, 2000, 19901]


def lrv(e, w, L, phi=None):
    """e,w (n_seq, n_rows); returns sum_b (sum w e phi)^2 / sum w phi^2 over blocks of length L (per target)."""
    n = e.shape[1] // L * L
    z = (w * e)[:, :n] if phi is None else (w * e * phi)[:, :n]
    d = w[:, :n] if phi is None else (w * phi * phi)[:, :n]
    bs = z.reshape(z.shape[0], -1, L).sum(-1)
    return float((bs ** 2).sum() / d.sum())



M = np.load(C / "mask.npy", mmap_mode="r")
Hm = np.asarray(M[H]).astype(bool)[:, rows]
yR = Hy[:, rows]; dn = dist_next[:, rows]
UNIT = 0.6569


def wauc(lbl, score, w):
    o = np.argsort(score, kind="mergesort"); l = lbl[o]; ww = w[o]
    pos = ww * l; neg = ww * (1 - l)
    cneg = np.cumsum(neg) - neg
    return float((pos * (cneg + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def wp1(y, p, w):
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))


res = {}
preds = {"g": crossfit(0), "m25": crossfit(25), "m50": crossfit(50)}
co = np.where(Hc == 3)[0]
k = np.rint(yR[co] / UNIT).astype(int)
big = ((k[..., 0] >= 1) & (k[..., 1] <= -3)) | ((k[..., 1] >= 1) & (k[..., 0] <= -3))
# episode segment index inside big episodes: first constant segment of a big run = 'start'
segstart = np.zeros_like(big)
for a in range(len(co)):
    b = big[a]; y = yR[co[a]]
    newseg = np.r_[True, np.any(y[1:] != y[:-1], -1)]
    runstart = b & ~np.r_[False, b[:-1]]
    # first segment of each big run: rows from runstart until next segment change
    first = np.zeros(len(b), bool); on = False
    for t in np.where(b)[0][:0]:
        pass
    idx_run = np.cumsum(runstart); idx_seg = np.cumsum(newseg)
    seg_at_runstart = np.zeros(idx_run.max() + 2, int)
    seg_at_runstart[idx_run[runstart]] = idx_seg[runstart]
    first = b & (idx_seg == seg_at_runstart[idx_run])
    segstart[a] = first
sc = Hm[co]
w_abs = np.abs(yR[co]).sum(-1)
quiet = dn[co] > 25
res["coarse_scored_rows"] = int(sc.sum())
res["big_share_of_weight_scored"] = float((w_abs * sc * big).sum() / (w_abs * sc).sum())
res["big_weight_share_with_change_within25"] = float((w_abs * sc * big * ~quiet).sum() / (w_abs * sc * big).sum())
res["big_firstseg_share_of_big_weight"] = float((w_abs * sc * segstart).sum() / (w_abs * sc * big).sum())
d = yR[co][..., 0] - yR[co][..., 1]
for name, P_ in preds.items():
    pc = P_[co]; s_ = pc[..., 0] - pc[..., 1]
    r = {}
    for sub, msk in {"coarse_all": sc, "big": sc & big, "big_quiet": sc & big & quiet, "big_near": sc & big & ~quiet,
                     "big_firstseg": sc & segstart, "nonbig": sc & ~big, "quiet": sc & quiet, "near": sc & ~quiet}.items():
        mm = msk & (d != 0)
        r[sub + "_dirAUC"] = wauc((d[mm] > 0).astype(np.float64), s_[mm].astype(np.float64), np.abs(d[mm]).astype(np.float64))
        r[sub + "_WP"] = float(np.mean([wp1(yR[co][..., j][msk], np.clip(pc[..., j][msk], -2, 2), np.abs(yR[co][..., j][msk])) for j in range(2)]))
    res[name] = r
    print(name, json.dumps({kk: round(v, 4) for kk, v in r.items()}), flush=True)
print(json.dumps({kk: v for kk, v in res.items() if not isinstance(v, dict)}))
json.dump(res, open(OUT / "n2_coarse_teacher.json", "w"), indent=1)
