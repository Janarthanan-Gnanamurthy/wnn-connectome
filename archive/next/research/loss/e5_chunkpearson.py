"""LOSS E5 (diagnostic): what does the training-time Pearson term see vs the metric? ckbest on H.
(i) global WP on scored rows (metric); (ii) global WP on all need_pred rows (|y| weights) = training distribution;
(iii) mean per-chunk WP over random 16-seq x 1000-row chunks on all rows (trainy corr term); (iv) same chunks, scored rows;
(v) between-chunk-mean share of weighted variance of y and p; (vi) share of |y| weight on scored rows per class."""
import numpy as np, random
NEXT = r"D:\wnn_connectome_starterpack\next"
H = sorted(random.Random(42).sample(range(1873), 256))
P = np.asarray(np.load(rf"{NEXT}\cache\ckbest.npy", mmap_mode="r")[H], np.float64)
Y = np.clip(np.asarray(np.load(rf"{NEXT}\cache\y.npy", mmap_mode="r")[H], np.float64), -2, 2)
M = np.asarray(np.load(rf"{NEXT}\cache\mask.npy", mmap_mode="r")[H]).astype(bool)
cls = np.load(rf"{NEXT}\folds\valid_unit_class.npy")[H]
need = np.zeros(20000, bool); need[99:] = True; A = np.broadcast_to(need, M.shape)
def wpr(y, p, w):
    W = w.sum(); ym = (w * y).sum() / W; pm = (w * p).sum() / W
    return (w * (y - ym) * (p - pm)).sum() / np.sqrt((w * (y - ym) ** 2).sum() * (w * (p - pm) ** 2).sum())
Pc = np.clip(P, -2, 2)
for nm, S in [("scored", M), ("all need_pred", A)]:
    print(nm, "global WP t0/t1:", [round(wpr(Y[..., t][S], Pc[..., t][S], np.abs(Y[..., t][S])), 4) for t in range(2)])
rng = np.random.default_rng(0)
for nm, S in [("all", A), ("scored", M)]:
    vals = []; btw = []
    for rep in range(4):
        perm = rng.permutation(256)
        for b in range(16):
            gi = perm[b * 16:(b + 1) * 16]
            for c0 in range(99, 20000, 1000):
                sl = slice(c0, min(20000, c0 + 1000))
                r = []
                for t in range(2):
                    s = S[gi, sl]; y = Y[gi, sl, t][s]; p = P[gi, sl, t][s]; w = np.abs(y)
                    if w.sum() > 0 and (w > 0).sum() > 5:
                        r.append(wpr(y, p, w))
                if len(r) == 2 and np.all(np.isfinite(r)):
                    vals.append(np.mean(r))
    print(f"mean per-chunk WP (16x1000, {nm} rows): {np.mean(vals):.4f}  (n chunks {len(vals)})")
# between-chunk (16 seq x 1000 rows) share of weighted variance on all rows, and between-sequence share
for t in range(2):
    w = np.abs(Y[..., t]) * A; y = Y[..., t]; p = P[..., t]
    W = w.sum(); ym = (w * y).sum() / W; pm = (w * p).sum() / W
    vy = (w * (y - ym) ** 2).sum(); vp = (w * (p - pm) ** 2).sum()
    sw = w.sum(1); sym = (w * y).sum(1) / sw; spm = (w * p).sum(1) / sw
    print(f"t{t}: between-seq share var(y) {(sw*(sym-ym)**2).sum()/vy:.3f}, var(p) {(sw*(spm-pm)**2).sum()/vp:.3f}; seq-mean corr {np.corrcoef(sym,spm)[0,1]:.3f}")
for c in range(4):
    s = cls == c
    a = [np.abs(Y[s][..., t])[M[s]].sum() / np.abs(Y[s][..., t])[A[s]].sum() for t in range(2)]
    print(f"class {c}: share of |y| weight on scored rows t0/t1 {a[0]:.3f}/{a[1]:.3f}; zero-target row share (scored) t0/t1 {(Y[s][...,0][M[s]]==0).mean():.3f}/{(Y[s][...,1][M[s]]==0).mean():.3f}")
