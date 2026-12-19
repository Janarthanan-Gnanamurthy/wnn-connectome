"""DIAGNOSTIC (training-free): how much of y_t is resolved by information up to t+K rows?

Proxy look-ahead teacher = closed-form weighted ridge of y_t on CAUSAL predictions of ckbest at rows
t, t+d (d<=K) + target-segment structure inside (t, t+K] (target-change rows are observable: a6==floor
marks every change exactly; here located from y, equivalent per critic/data reports).
Cross-fitted on H (two halves by sequence, class-stratified), per class, per target.
Outputs WP(y, s_K) and the label-noise decomposition used for the distillation argument.
"""
import numpy as np, random, sys, json, time
from pathlib import Path

C = Path(r"D:\wnn_connectome_starterpack\next\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\labels")
T = 20000; WARM = 99
H = sorted(random.Random(42).sample(range(1873), 256))
Y = np.load(C / "y.npy", mmap_mode="r")
M = np.load(C / "mask.npy", mmap_mode="r")
P = np.load(C / "ckbest.npy", mmap_mode="r")
cls = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
Hy = np.clip(np.asarray(Y[H], np.float32), -2, 2)        # (256,T,2)
Hm = np.asarray(M[H]).astype(bool)
Hm[:, :WARM] = False
Hp = np.asarray(P[H], np.float32)
Hc = cls[H]
print("H scored rows", Hm.sum(), "class counts", np.bincount(Hc), flush=True)

# halves stratified by class
rng = np.random.RandomState(7)
half = np.zeros(256, int)
for c in range(4):
    ix = np.where(Hc == c)[0]; rng.shuffle(ix); half[ix[: len(ix) // 2]] = 1

def wp1(y, p, w):
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

def wp_official(y, p):
    return 0.5 * (wp1(y[:, 0], np.clip(p[:, 0], -2, 2), np.abs(y[:, 0])) + wp1(y[:, 1], np.clip(p[:, 1], -2, 2), np.abs(y[:, 1])))

# ---------- target-change structure (observable via a6 floor) ----------
chg = np.zeros((256, T), bool)
chg[:, 1:] = np.any(Hy[:, 1:] != Hy[:, :-1], axis=-1)
# next change index after t (exclusive): nxt[t] = smallest u>t with chg[u]
nxt = np.full((256, T), T, np.int32)
for i in range(256):
    idx = np.where(chg[i])[0]
    pos = np.searchsorted(idx, np.arange(T), side="right")
    nn = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)], T)
    nxt[i] = nn
dist_next = nxt - np.arange(T)[None, :]      # rows until next change (>=1)

# ---------- label-side statistics: weighted autocorr & P(change within K) ----------
Ks = [1, 2, 5, 10, 25, 50, 100, 200, 500]
stats = {}
for K in Ks:
    r = {}
    for j in range(2):
        y0 = Hy[:, :T - K, j]; yK = Hy[:, K:, j]; m = Hm[:, :T - K]; w = np.abs(y0)[m]
        r[f"acorr_t{j}"] = wp1(y0[m], yK[m], w)
    # weighted share (|y| on scored rows, both targets avg) where a change happens in (t, t+K]
    within = (dist_next <= K)
    ws = []
    for j in range(2):
        w = np.abs(Hy[..., j]) * Hm
        ws.append(float((w * within).sum() / w.sum()))
    r["wshare_change_within_K"] = float(np.mean(ws))
    # same, per class
    r["wshare_by_class"] = [float(np.mean([(np.abs(Hy[Hc == c][..., j]) * Hm[Hc == c] * within[Hc == c]).sum() /
                                          (np.abs(Hy[Hc == c][..., j]) * Hm[Hc == c]).sum() for j in range(2)])) for c in range(4)]
    stats[K] = r
    print("K", K, json.dumps(r), flush=True)

# ---------- proxy teacher ----------
lag_grid = [1, 2, 3, 5, 8, 12, 16, 25, 35, 50, 75, 100, 150, 200]
ar = np.arange(T)

def feats_for(i, K, rows):
    """features for sequence i at rows (scored rows), look-ahead K."""
    p = Hp[i]
    f = [np.ones(len(rows)), p[rows, 0], p[rows, 1]]
    if K > 0:
        for d in [d for d in lag_grid if d <= K]:
            rr = np.minimum(rows + d, T - 1)
            f += [p[rr, 0], p[rr, 1]]
        # segment-end causal prediction: last row of the current target segment within (t, t+K]
        tau = np.minimum(rows + K, nxt[i, rows] - 1)
        nochg = (nxt[i, rows] > rows + K).astype(np.float32)
        ncount = np.array([0])  # placeholder
        f += [p[tau, 0], p[tau, 1], nochg, nochg * p[tau, 0], nochg * p[tau, 1],
              np.minimum(dist_next[i, rows], K + 1) / (K + 1.0)]
        # number of changes in (t, t+K] (observable)
        cs = np.cumsum(chg[i]).astype(np.float32)
        f += [(cs[np.minimum(rows + K, T - 1)] - cs[rows]) / max(1.0, K / 10.0)]
    return np.stack(f, 1).astype(np.float64)

def fit_predict(K, lam=1e-3, weight="absy"):
    """per class, per target weighted ridge fitted on one half, applied on the other. returns pred (n,2) aligned to scored rows."""
    rows_all = [np.where(Hm[i])[0] for i in range(256)]
    Xs = [feats_for(i, K, rows_all[i]) for i in range(256)]
    pred = [np.zeros((len(rows_all[i]), 2)) for i in range(256)]
    for c in range(4):
        for h in range(2):
            tr = [i for i in range(256) if Hc[i] == c and half[i] != h]
            te = [i for i in range(256) if Hc[i] == c and half[i] == h]
            Xtr = np.concatenate([Xs[i] for i in tr]); Ytr = np.concatenate([Hy[i][rows_all[i]] for i in tr])
            for j in range(2):
                w = np.abs(Ytr[:, j]) + (0.0 if weight == "absy" else 0.1)
                A = (Xtr * w[:, None]).T @ Xtr; b = (Xtr * w[:, None]).T @ Ytr[:, j]
                A += lam * np.trace(A) / A.shape[0] * np.eye(A.shape[0]); A[0, 0] -= lam * np.trace(A) / A.shape[0]
                beta = np.linalg.solve(A, b)
                for i in te:
                    pred[i][:, j] = Xs[i] @ beta
    yy = np.concatenate([Hy[i][rows_all[i]] for i in range(256)])
    pp = np.concatenate(pred)
    sq = np.concatenate([np.full(len(rows_all[i]), i) for i in range(256)])
    return yy, pp, sq

res = {}
base = None
for K in [0, 1, 2, 5, 10, 25, 50, 100, 200]:
    t0 = time.time()
    yy, pp, sq = fit_predict(K)
    wp = wp_official(yy, pp)
    cc = Hc[sq]
    wpc = [wp_official(yy[cc == c], pp[cc == c]) for c in range(4)]
    if K == 0:
        base = pp.copy()
    # label-noise decomposition (|y|-weighted, per target, then averaged):
    #  N0 = Var_w(y - s0) (causal residual), R_K = Var_w(y - sK) (teacher residual), D_K = Var_w(sK - s0)
    dec = []
    for j in range(2):
        w = np.abs(yy[:, j]); W = w.sum()
        e0 = yy[:, j] - base[:, j]; eK = yy[:, j] - pp[:, j]; d = pp[:, j] - base[:, j]
        v = lambda z: float((w * (z - (w * z).sum() / W) ** 2).sum() / W)
        dec.append((v(e0), v(eK), v(d)))
    dec = np.array(dec).mean(0)
    # within / between sequence split of the teacher residual
    wb = []
    for j in range(2):
        w = np.abs(yy[:, j]); eK = yy[:, j] - pp[:, j]; e0 = yy[:, j] - base[:, j]
        out = []
        for e in (e0, eK):
            gm = np.bincount(sq, w * e, 256) / np.maximum(np.bincount(sq, w, 256), 1e-12)
            W = w.sum(); mu = (w * e).sum() / W
            between = float((np.bincount(sq, w, 256) * (gm - mu) ** 2).sum() / W)
            total = float((w * (e - mu) ** 2).sum() / W)
            out.append((between, total))
        wb.append(out)
    wb = np.array(wb).mean(0)
    res[K] = dict(wp=wp, wp_t0=wp1(yy[:, 0], np.clip(pp[:, 0], -2, 2), np.abs(yy[:, 0])),
                  wp_by_class=wpc, N0=dec[0], RK=dec[1], DK=dec[2],
                  frac_resolved=1 - dec[1] / dec[0], frac_noise_removed=dec[1] / dec[0],
                  resid_between_causal=wb[0][0], resid_total_causal=wb[0][1],
                  resid_between_teacher=wb[1][0], resid_total_teacher=wb[1][1])
    print("K", K, json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in res[K].items()}),
          f"{time.time()-t0:.0f}s", flush=True)

ck = wp_official(np.concatenate([Hy[i][Hm[i]] for i in range(256)]), np.concatenate([Hp[i][Hm[i]] for i in range(256)]))
print("ckbest raw H WP", ck)
json.dump(dict(stats=stats, proxy=res, ckbest_H=ck), open(OUT / "a1_lookahead_proxy.json", "w"), indent=1)
