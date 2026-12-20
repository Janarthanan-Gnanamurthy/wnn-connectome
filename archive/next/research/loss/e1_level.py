"""LOSS E1 (diagnostic, no training): is the between-sequence / slow level of ckbest's predictions mis-scaled?
Per-row causal decomposition p = slow + fast with slow = causal EMA(alpha) of p (and expanding mean).
Fit tiny weighted-LS readouts on R (scored rows, w=|clip y|), evaluate on H with exact moments + paired bootstrap.
Also: sequence-mean dispersion analysis (slope of true seq-mean on predicted seq-mean)."""
import sys, random, json
import numpy as np
sys.path.insert(0, r"D:\wnn_connectome_starterpack\next")
NEXT = r"D:\wnn_connectome_starterpack\next"
tag = sys.argv[1] if len(sys.argv) > 1 else "ckbest"
P = np.load(rf"{NEXT}\cache\{tag}.npy", mmap_mode="r")
Y = np.load(rf"{NEXT}\cache\y.npy", mmap_mode="r")
M = np.load(rf"{NEXT}\cache\mask.npy", mmap_mode="r")
N, T = M.shape
H = sorted(random.Random(42).sample(range(N), 256)); isH = np.zeros(N, bool); isH[H] = True
cls = np.load(rf"{NEXT}\folds\valid_unit_class.npy")
ALPHAS = [0.01, 0.002, 0.0005]


def ema(x, a):
    # causal EMA along axis 0 via lfilter-free recursion in chunks (vectorised with cumulative trick is unstable) -> use scipy
    from scipy.signal import lfilter
    zi = x[:1] * (1 - a)
    out, _ = lfilter([a], [1, -(1 - a)], x, axis=0, zi=np.repeat(zi[None], 1, 0)[0][None] if False else (x[0:1] * (1 - a)))
    return out


from scipy.signal import lfilter


def cema(x, a):
    zi = (1 - a) * x[0:1]  # start at x0
    y, _ = lfilter([a], [1.0, -(1 - a)], x, axis=0, zi=zi)
    return y


# feature vector per target t: [1, p_t, p_other, ema_a(p_t) for a in ALPHAS, expanding mean(p_t)]
D = 3 + len(ALPHAS) + 1
A = np.zeros((N, 2, D, D)); B = np.zeros((N, 2, D)); S = np.zeros((N, 2)); seqm = np.zeros((N, 2, 4))
for i in range(N):
    m = np.asarray(M[i]).astype(bool)
    p = np.asarray(P[i], np.float64); y = np.clip(np.asarray(Y[i], np.float64), -2, 2)
    cm = np.cumsum(p, 0) / np.arange(1, T + 1)[:, None]
    E = [cema(p, a) for a in ALPHAS]
    for t in range(2):
        V = np.column_stack([np.ones(T), p[:, t], p[:, 1 - t]] + [e[:, t] for e in E] + [cm[:, t]])[m]
        w = np.abs(y[m, t]); yy = y[m, t]
        A[i, t] = (V * w[:, None]).T @ V; B[i, t] = (V * w[:, None]).T @ yy; S[i, t] = (w * yy * yy).sum()
        seqm[i, t] = [w.sum(), (w * yy).sum(), (w * np.clip(p[m, t], -2, 2)).sum(), m.sum()]
    if i % 300 == 0:
        print(i, flush=True)
np.savez(rf"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research2\loss\e1_{tag}.npz", A=A, B=B, S=S, seqm=seqm)


def mom(i_idx, betas):
    """per-seq moments (n,2,6) for betas (2,D)"""
    out = np.zeros((len(i_idx), 2, 6))
    for t in range(2):
        a = A[i_idx, t]; b = B[i_idx, t]; be = betas[t]
        av = a @ be
        out[:, t] = np.column_stack([a[:, 0, 0], b[:, 0], av[:, 0], S[i_idx, t], av @ be, b @ be])
    return out


def wp(mo):
    W, Sy, Sp, Syy, Spp, Syp = [mo[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))
    return r.mean(-1), r


def boot(ma, mb, n=2000, seed=0):
    rng = np.random.default_rng(seed); k = len(ma)
    C = rng.multinomial(k, np.full(k, 1 / k), size=n).astype(float)
    d = wp((C @ ma.reshape(k, -1)).reshape(n, 2, 6))[0] - wp((C @ mb.reshape(k, -1)).reshape(n, 2, 6))[0]
    return wp(ma.sum(0))[0] - wp(mb.sum(0))[0], np.percentile(d, 2.5), np.percentile(d, 97.5)


R = np.where(~isH)[0]; Hh = np.array(H)
base = np.zeros((2, D)); base[:, 1] = 1.0
mb = mom(Hh, base)
print(f"{tag} H WP (moments) = {wp(mb.sum(0))[0]:.5f}  r={wp(mb.sum(0))[1]}")
res = {}
specs = {"affine_p": [0, 1], "p+other": [0, 1, 2]}
for k, a in enumerate(ALPHAS):
    specs[f"p+ema{a}"] = [0, 1, 3 + k]
specs["p+cummean"] = [0, 1, 3 + len(ALPHAS)]
specs["p+all_slow"] = [0, 1] + list(range(3, D))
specs["all"] = list(range(D))
for name, F in specs.items():
    betas = np.zeros((2, D)); coefs = []
    for t in range(2):
        G = A[R, t].sum(0)[np.ix_(F, F)]; g = B[R, t].sum(0)[F]
        betas[t, F] = np.linalg.solve(G + 1e-6 * np.eye(len(F)), g); coefs.append(np.round(betas[t, F], 3).tolist())
    ma = mom(Hh, betas); pt, lo, hi = boot(ma, mb)
    res[name] = dict(H=wp(ma.sum(0))[0], d=pt, lo=lo, hi=hi, coefs=coefs)
    print(f"{name:14s} H={wp(ma.sum(0))[0]:.5f} d={pt:+.5f} [{lo:+.5f},{hi:+.5f}] coefs t0={coefs[0]} t1={coefs[1]}")

# sequence-mean dispersion (scored rows, |y|-weighted): regress true weighted mean on predicted weighted mean
for t in range(2):
    W = seqm[:, t, 0]; my = seqm[:, t, 1] / W; mp = seqm[:, t, 2] / W
    for nm, idx in [("R", R), ("H", Hh)]:
        w = W[idx]; x = mp[idx]; yv = my[idx]
        xm = (w * x).sum() / w.sum(); ym = (w * yv).sum() / w.sum()
        slope = (w * (x - xm) * (yv - ym)).sum() / (w * (x - xm) ** 2).sum()
        r = (w * (x - xm) * (yv - ym)).sum() / np.sqrt((w * (x - xm) ** 2).sum() * (w * (yv - ym) ** 2).sum())
        print(f"t{t} {nm}: seq-mean slope(true~pred)={slope:.3f} corr={r:.3f} sd_pred={np.sqrt((w*(x-xm)**2).sum()/w.sum()):.3f} sd_true={np.sqrt((w*(yv-ym)**2).sum()/w.sum()):.3f}")
        for c in range(4):
            sel = idx[cls[idx] == c]
            if len(sel) < 10:
                continue
            w2 = W[sel]; x2 = mp[sel]; y2 = my[sel]
            xm2 = (w2 * x2).sum() / w2.sum(); ym2 = (w2 * y2).sum() / w2.sum()
            s2 = (w2 * (x2 - xm2) * (y2 - ym2)).sum() / (w2 * (x2 - xm2) ** 2).sum()
            print(f"     class{c}: slope={s2:.3f} meanpred={xm2:+.3f} meantrue={ym2:+.3f} n={len(sel)}")
json.dump(res, open(rf"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research2\loss\e1_{tag}.json", "w"), indent=1, default=float)
