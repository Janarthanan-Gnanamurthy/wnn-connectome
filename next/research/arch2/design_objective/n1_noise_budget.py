"""DIAGNOSTIC (training-free, CPU, cached predictions only): where is the label noise a student trains on, at which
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


t0 = time.time()
yR = Hy[:, rows]                         # (256, n, 2)
wR = np.abs(yR) + 0.1
quiet = (dist_next[:, rows] > 25)        # no change within next 25 rows
g = crossfit(0)
print(f"g done {time.time()-t0:.0f}s", flush=True)
res = dict(meta=dict(H=len(H), rows_per_seq=len(rows), quiet_share_w=float((wR.mean(-1) * quiet).sum() / wR.mean(-1).sum())))
groups = {"all": np.ones(256, bool), "coarse": Hc == 3, "fine3": Hc != 3}
# hard-label noise
for gname, gm in groups.items():
    r = {}
    for j in range(2):
        e = (yR[..., j] - g[..., j])[gm]; w = wR[..., j][gm]
        r[f"t{j}"] = {str(L): lrv(e, w, L) for L in Ls}
        qe = np.where(quiet[gm], e, 0.0)
        r[f"t{j}_quiet_share_L2000"] = lrv(qe, w, 2000) / max(lrv(e, w, 2000), 1e-12)
        r[f"t{j}_quiet_share_L1"] = lrv(qe, w, 1) / max(lrv(e, w, 1), 1e-12)
    res[f"hard_{gname}"] = r
print(json.dumps({k: v for k, v in res.items()}, indent=None)[:3000], flush=True)

for K in [10, 25, 50, 100]:
    mK = crossfit(K)
    out = {}
    # teacher quality on scored-like metric (all rows, |y| weights) for reference
    for gname, gm in groups.items():
        rr = {}
        wpk = np.mean([wp1(yR[gm][..., j].ravel(), mK[gm][..., j].ravel(), np.abs(yR[gm][..., j]).ravel()) for j in range(2)])
        wpg = np.mean([wp1(yR[gm][..., j].ravel(), g[gm][..., j].ravel(), np.abs(yR[gm][..., j]).ravel()) for j in range(2)])
        rr["wp_allrows_g"] = wpg; rr["wp_allrows_mK"] = wpk
        for alpha in [0.0, 0.2, 0.5]:
            ratios = {}; ratios_phi = {}
            for L in Ls:
                num = den = nump = denp = 0.0
                for j in range(2):
                    w = wR[..., j][gm]
                    eh = (yR[..., j] - g[..., j])[gm]
                    es = (alpha * (yR[..., j] - mK[..., j]) + (mK[..., j] - g[..., j]))[gm]
                    num += lrv(eh, w, L); den += lrv(es, w, L)
                    gg = g[..., j][gm]; phi = gg - (w * gg).sum() / w.sum()
                    nump += lrv(eh, w, L, phi); denp += lrv(es, w, L, phi)
                ratios[str(L)] = num / den; ratios_phi[str(L)] = nump / denp
            rr[f"snr_mult_alpha{alpha}"] = ratios
            rr[f"snr_mult_phi_alpha{alpha}"] = ratios_phi
        # where the removed noise sits: share of removed long-run variance on quiet rows (alpha=0)
        num_q = num_a = 0.0
        for j in range(2):
            w = wR[..., j][gm]
            rem = (yR[..., j] - mK[..., j])[gm]
            num_q += lrv(np.where(quiet[gm], rem, 0.0), w, 2000); num_a += lrv(rem, w, 2000)
        rr["removed_LRV2000_share_on_quiet_rows"] = num_q / num_a
        out[gname] = rr
    res[f"K{K}"] = out
    print("K", K, json.dumps(out), f"{time.time()-t0:.0f}s", flush=True)

json.dump(res, open(OUT / "n1_noise_budget.json", "w"), indent=1)
print("done", f"{time.time()-t0:.0f}s")
