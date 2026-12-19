"""DIAGNOSTIC (closed-form, cross-fitted): independent re-implementation of the labels report's K-row look-ahead proxy.
Differences from labels/a1: change rows from the a6 floor marker (observable input) instead of y; a different
fold split (3 seeds of class-stratified halves); scored with and without H outlier group 1652; ridge weights |y|+0.1.
Features at row t: 1, p_t, p_{t+d} (d in grid <= K), p at last row before next a6-marked change within K, no-change flag,
no-change*p_tau, rows-to-next-change/(K+1), n-changes in (t,t+K]. p = ckbest causal predictions (cached)."""
import numpy as np, random, json
import pyarrow.parquet as pq
from pathlib import Path
C = Path(r"D:\wnn_connectome_starterpack\next\cache"); OUT = Path(r"D:\wnn_connectome_starterpack\next\research\skeptic_labels")
T = 20000
H = sorted(random.Random(42).sample(range(1873), 256))
Hy = np.clip(np.asarray(np.load(C / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
Hm = np.asarray(np.load(C / "mask.npy", mmap_mode="r")[H]).astype(bool); Hm[:, :99] = False
Hp = np.asarray(np.load(C / "ckbest.npy", mmap_mode="r")[H], np.float32)
Hc = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")[H]
pf = pq.ParquetFile(r"D:\wnn_connectome_starterpack\datasets\valid.parquet")
mark = np.zeros((256, T), bool)
for k, g in enumerate(H):
    mark[k] = np.isclose(pf.read_row_group(g, columns=["a6"]).column("a6").to_numpy(), -5.19934, atol=1e-4)
mark[:, 0] = False
nxt = np.full((256, T), T, np.int64); cs = np.cumsum(mark, 1)
for i in range(256):
    idx = np.where(mark[i])[0]; pos = np.searchsorted(idx, np.arange(T), side="right")
    nxt[i] = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)], T)
rows = [np.where(Hm[i])[0] for i in range(256)]
seq = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)])
yy = np.concatenate([Hy[i][r] for i, r in enumerate(rows)]).astype(np.float64)
i1652 = H.index(1652)

def wp(y, p, sel):
    r = []
    for j in range(2):
        a, q = y[sel, j], np.clip(p[sel, j], -2, 2); w = np.abs(a); W = w.sum()
        ma, mq = (w * a).sum() / W, (w * q).sum() / W
        r.append((w * (a - ma) * (q - mq)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return float(np.mean(r))

# label-side stats at K=25 (independent): weighted autocorr and weight share with an a6-marked change in (t,t+K]
K = 25
ac = []
for j in range(2):
    y0 = Hy[:, :T - K, j][Hm[:, :T - K]]; yK = Hy[:, K:, j][Hm[:, :T - K]]; w = np.abs(y0)
    ac.append(np.cov(y0, yK, aweights=w)[0, 1] / np.sqrt(np.cov(y0, aweights=w) * np.cov(yK, aweights=w)))
within = np.concatenate([(nxt[i, r] - r) <= K for i, r in enumerate(rows)])
share = float(np.mean([(np.abs(yy[:, j]) * within).sum() / np.abs(yy[:, j]).sum() for j in range(2)]))
print("K=25 weighted autocorr", np.round(ac, 4), "weight share with change in (t,t+25]", round(share, 4), flush=True)

grid = [1, 2, 3, 5, 8, 12, 16, 25, 35, 50]
def feats(K):
    F = []
    for i, r in enumerate(rows):
        p = Hp[i]; f = [np.ones(len(r)), p[r, 0], p[r, 1]]
        if K > 0:
            for d in [d for d in grid if d <= K]:
                rr = np.minimum(r + d, T - 1); f += [p[rr, 0], p[rr, 1]]
            tau = np.minimum(r + K, nxt[i, r] - 1); nc = (nxt[i, r] > r + K).astype(np.float64)
            f += [p[tau, 0], p[tau, 1], nc, nc * p[tau, 0], nc * p[tau, 1], np.minimum(nxt[i, r] - r, K + 1) / (K + 1.0),
                  (cs[i, np.minimum(r + K, T - 1)] - cs[i, r]) / max(1.0, K / 10.0)]
        F.append(np.stack(f, 1))
    return np.concatenate(F)

out = {}
for K in [0, 25, 50]:
    X = feats(K); preds = []
    for s in range(3):
        rng = np.random.RandomState(100 + s); half = np.zeros(256, int)
        for c in range(4):
            ix = np.where(Hc == c)[0]; rng.shuffle(ix); half[ix[: len(ix) // 2]] = 1
        P = np.zeros_like(yy); hf = half[seq]; cl = Hc[seq]
        for c in range(4):
            for h in range(2):
                tr = (cl == c) & (hf != h); te = (cl == c) & (hf == h)
                for j in range(2):
                    w = np.abs(yy[tr, j]) + 0.1; Xt = X[tr]
                    A = (Xt * w[:, None]).T @ Xt; A += 1e-3 * np.trace(A) / A.shape[0] * np.eye(A.shape[0])
                    P[te, j] = X[te] @ np.linalg.solve(A, (Xt * w[:, None]).T @ yy[tr, j])
        preds.append(P)
    allsel = np.ones(len(seq), bool); no = seq != i1652; coarse = Hc[seq] == 3
    r = dict(wp=[wp(yy, P, allsel) for P in preds], wp_no1652=[wp(yy, P, no) for P in preds], wp_coarse=[wp(yy, P, coarse) for P in preds])
    out[K] = r
    print("K", K, {k: np.round(v, 4).tolist() for k, v in r.items()}, flush=True)
json.dump(dict(autocorr25=[float(a) for a in ac], share25=share, proxy=out), open(OUT / "s5_proxy_recheck.json", "w"), indent=1)
