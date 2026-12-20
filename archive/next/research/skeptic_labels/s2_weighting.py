"""DIAGNOSTIC (training-free, binned conditional means, cross-fitted on H halves). skeptic_labels.
Replicates labels/a2b_weighting_bias.py and adds the case the labels report left out:
a teacher TRAINED WITH THE SAME WEIGHTED LOSS outputs m_f = E[(|y|+f) y | Z] / E[|y|+f | Z]  (not s = E[y|Z]).
Claim to test: with such a teacher, 'target = teacher, weights = |y|+f' and jy447's '0.2y + 0.8 teacher, weights |y|+0.2'
have exactly the hard-label population optimum (cost 0), so the -0.002..-0.008 'naive' costs are a strawman.
Also reruns every number with H outlier group 1652 removed.
"""
import numpy as np, random, json
from pathlib import Path

C = Path(r"D:\wnn_connectome_starterpack\next\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\skeptic_labels")
T = 20000; WARM = 99
H = sorted(random.Random(42).sample(range(1873), 256))
Hy = np.clip(np.asarray(np.load(C / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
Hm = np.asarray(np.load(C / "mask.npy", mmap_mode="r")[H]).astype(bool); Hm[:, :WARM] = False
Hp = np.asarray(np.load(C / "ckbest.npy", mmap_mode="r")[H], np.float32)
Hc = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")[H]
rng = np.random.RandomState(7); half = np.zeros(256, int)
for c in range(4):
    ix = np.where(Hc == c)[0]; rng.shuffle(ix); half[ix[: len(ix) // 2]] = 1

def wp1(y, p, w):
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    return float((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))

chg = np.zeros((256, T), bool); chg[:, 1:] = np.any(Hy[:, 1:] != Hy[:, :-1], axis=-1)
nxt = np.full((256, T), T, np.int64)
for i in range(256):
    idx = np.where(chg[i])[0]; pos = np.searchsorted(idx, np.arange(T), side="right")
    nxt[i] = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)], T)
i1652 = H.index(1652)
out = {}
NBX, NBZ = 40, 12
KEYS = ["hard", "hard_f02", "s_wy", "jy_mix_s", "m_wy", "m_naive", "jy_mix_m", "jy_pure_m", "teacher_s", "teacher_m", "plain"]
for K in [5, 25, 50]:
    rows = [np.where(Hm[i])[0] for i in range(256)]
    seq = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)])
    cl = Hc[seq]; hf = half[seq]
    res = {k: np.zeros((len(seq), 2)) for k in KEYS}
    yy = np.concatenate([Hy[i][r] for i, r in enumerate(rows)])
    for j in range(2):
        p0 = np.concatenate([Hp[i][r, j] for i, r in enumerate(rows)])
        pK = np.concatenate([Hp[i][np.minimum(r + K, nxt[i, r] - 1), j] for i, r in enumerate(rows)])
        nc = np.concatenate([(nxt[i, r] > r + K) for i, r in enumerate(rows)]).astype(int)
        y = yy[:, j]
        for c in range(4):
            for h in range(2):
                tr = (cl == c) & (hf != h); te = (cl == c) & (hf == h)
                qx = np.quantile(p0[tr], np.linspace(0, 1, NBX + 1)[1:-1]); qz = np.quantile(pK[tr], np.linspace(0, 1, NBZ + 1)[1:-1])
                bx = np.searchsorted(qx, p0); bz = np.searchsorted(qz, pK)
                z = (bx * NBZ + bz) * 2 + nc; NZ = NBX * NBZ * 2
                def tab(num, den, key, n):
                    a = np.bincount(key[tr], num[tr], n); b = np.bincount(key[tr], den[tr], n); return a / np.maximum(b, 1e-12), b
                one = np.ones_like(y); w1 = np.abs(y) + 0.1; w2 = np.abs(y) + 0.2
                s_t, cnt = tab(y, one, z, NZ); m1_t, _ = tab(w1 * y, w1, z, NZ); m2_t, _ = tab(w2 * y, w2, z, NZ)
                sx, _ = tab(y, one, bx, NBX); m1x, _ = tab(w1 * y, w1, bx, NBX); m2x, _ = tab(w2 * y, w2, bx, NBX)
                emp = cnt[z] < 5
                s = np.where(emp, sx[bx], s_t[z]); m1 = np.where(emp, m1x[bx], m1_t[z]); m2 = np.where(emp, m2x[bx], m2_t[z])
                def qX(wt, tg):
                    a = np.bincount(bx[tr], (wt * tg)[tr], NBX); b = np.bincount(bx[tr], wt[tr], NBX)
                    return (a / np.maximum(b, 1e-12))[bx[te]]
                res["hard"][te, j] = qX(w1, y)
                res["hard_f02"][te, j] = qX(w2, y)
                res["plain"][te, j] = qX(one, y)
                res["s_wy"][te, j] = qX(w1, s)                       # labels-report 'soft target s, weights |y|+.1'
                res["jy_mix_s"][te, j] = qX(w2, 0.2 * y + 0.8 * s)   # labels-report 'jy447 recipe' (unweighted teacher)
                res["m_wy"][te, j] = qX(w1, m1)                      # weighted-loss teacher, hard weights |y|+.1
                res["m_naive"][te, j] = qX(np.abs(m1) + 0.1, m1)     # weighted-loss teacher, weights |teacher|+.1
                res["jy_mix_m"][te, j] = qX(w2, 0.2 * y + 0.8 * m2)  # jy447 recipe with a teacher trained on |y|+.2 loss
                res["jy_pure_m"][te, j] = qX(w2, m2)                 # jy447 pure-label pretraining (distill 1.0)
                res["teacher_s"][te, j] = s[te]; res["teacher_m"][te, j] = m1[te]
    r = {}
    keep = seq != i1652
    for k, v in res.items():
        r[k] = 0.5 * sum(wp1(yy[:, j], v[:, j], np.abs(yy[:, j])) for j in range(2))
        r[k + "_no1652"] = 0.5 * sum(wp1(yy[keep, j], v[keep, j], np.abs(yy[keep, j])) for j in range(2))
        r[k + "_coarse"] = 0.5 * sum(wp1(yy[cl == 3, j], v[cl == 3, j], np.abs(yy[cl == 3, j])) for j in range(2))
    out[K] = r
    print("K", K, json.dumps({k: round(v, 4) for k, v in r.items()}), flush=True)
json.dump(out, open(OUT / "s2_weighting.json", "w"), indent=1)
