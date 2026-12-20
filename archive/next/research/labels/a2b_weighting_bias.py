"""DIAGNOSTIC (training-free, closed-form binned conditional means, cross-fitted on H halves).

Q1: population-limit cost of different soft-label loss weightings.
   coarse info X  = student's information  (quantile bin of ckbest p_t, per class & target)
   fine info   Z  = teacher's information  (X  x  bin of ckbest p at the segment end within K rows  x  change-in-K flag)
   s = E[y|Z]  (teacher soft label, fitted on the other half)
   Student population optimum q(X) for each loss:
     hard      : weights |y|+.1, target y                      -> E[(|y|+.1) y|X]/E[|y|+.1|X]
     RB        : weights W=E[|y|+.1|Z], target m=E[(|y|+.1)y|Z]/W  (Rao-Blackwellised; same optimum as hard)
     naive_s   : weights |s|+.1, target s
     jy_mix    : weights |y|+.2, target .2y+.8s               (jy447 fine-tune recipe)
     plain     : weights 1, target y (unweighted MSE)        -> E[y|X]
   All q(X) are scored with the official |y|-weighted Pearson on the held-out half.
Q2: sequence-level label noise vs between-sequence variance (can soft labels help the 18-20% part?).
"""
import numpy as np, random, json
from pathlib import Path

C = Path(r"D:\wnn_connectome_starterpack\next\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\labels")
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

out = {}
NBX, NBZ = 40, 12
for K in [5, 25, 50]:  # v2
    rows = [np.where(Hm[i])[0] for i in range(256)]
    seq = np.concatenate([np.full(len(r), i) for i, r in enumerate(rows)])
    cl = Hc[seq]; hf = half[seq]
    res = {k: np.zeros((len(seq), 2)) for k in ["hard", "RB", "naive_s", "jy_mix", "plain", "teacher_s", "hard_f02", "soft_wy", "mix05_wy", "mix05_RB"]}
    yy = np.concatenate([Hy[i][r] for i, r in enumerate(rows)])
    for j in range(2):
        p0 = np.concatenate([Hp[i][r, j] for i, r in enumerate(rows)])
        tau = [np.minimum(r + K, nxt[i, r] - 1) for i, r in enumerate(rows)]
        pK = np.concatenate([Hp[i][t, j] for i, t in enumerate(tau)])
        nc = np.concatenate([(nxt[i, r] > r + K) for i, r in enumerate(rows)]).astype(int)
        y = yy[:, j]
        for c in range(4):
            for h in range(2):
                tr = (cl == c) & (hf != h); te = (cl == c) & (hf == h)
                qx = np.quantile(p0[tr], np.linspace(0, 1, NBX + 1)[1:-1]); qz = np.quantile(pK[tr], np.linspace(0, 1, NBZ + 1)[1:-1])
                bx = np.searchsorted(qx, p0); bz = np.searchsorted(qz, pK)
                z = (bx * NBZ + bz) * 2 + nc; NZ = NBX * NBZ * 2
                def cm(num, den, idx, key, n):
                    a = np.bincount(key[idx], num[idx], n); b = np.bincount(key[idx], den[idx], n)
                    return a, b
                w1 = np.abs(y) + 0.1
                # teacher quantities on the TRAIN half (fine info Z)
                a, b = cm(y, np.ones_like(y), tr, z, NZ); s_tab = a / np.maximum(b, 1e-9)
                a2, b2 = cm(w1 * y, w1, tr, z, NZ); m_tab = a2 / np.maximum(b2, 1e-9); W_tab = b2 / np.maximum(b, 1e-9)
                # fill empty fine cells with coarse-cell means
                s = s_tab[z]; m = m_tab[z]; Wz = W_tab[z]
                emp = b[z] < 5
                ax, bxx = cm(y, np.ones_like(y), tr, bx, NBX); s[emp] = (ax / np.maximum(bxx, 1e-9))[bx[emp]]
                ax2, bx2 = cm(w1 * y, w1, tr, bx, NBX); m[emp] = (ax2 / np.maximum(bx2, 1e-9))[bx[emp]]; Wz[emp] = (bx2 / np.maximum(bxx, 1e-9))[bx[emp]]
                # student population optima q(X), estimated on the TRAIN half, applied to TEST half rows
                def qX(wt, tg):
                    a, b = cm(wt * tg, wt, tr, bx, NBX); return (a / np.maximum(b, 1e-9))[bx[te]]
                res["hard"][te, j] = qX(w1, y)
                res["RB"][te, j] = qX(Wz, m)
                res["naive_s"][te, j] = qX(np.abs(s) + 0.1, s)
                res["jy_mix"][te, j] = qX(np.abs(y) + 0.2, 0.2 * y + 0.8 * s)
                res["plain"][te, j] = qX(np.ones_like(y), y)
                res["hard_f02"][te, j] = qX(np.abs(y) + 0.2, y)
                res["soft_wy"][te, j] = qX(w1, s)
                res["mix05_wy"][te, j] = qX(w1, 0.5 * y + 0.5 * s)
                res["mix05_RB"][te, j] = qX(0.5 * w1 + 0.5 * Wz, (0.5 * w1 * y + 0.5 * Wz * m) / (0.5 * w1 + 0.5 * Wz))
                res["teacher_s"][te, j] = s[te]   # NB s for test rows fitted on train half: a cross-fitted binned teacher
    r = {}
    for k, v in res.items():
        r[k] = 0.5 * sum(wp1(yy[:, j], v[:, j], np.abs(yy[:, j])) for j in range(2))
        r[k + "_coarse"] = 0.5 * sum(wp1(yy[cl == 3, j], v[cl == 3, j], np.abs(yy[cl == 3, j])) for j in range(2))
    # mean |s| / mean |y| (weight shrinkage of naive soft weighting), per class
    r["abs_s_over_abs_y_by_class"] = [float(np.abs(res["teacher_s"][cl == c]).mean() / np.abs(yy[cl == c]).mean()) for c in range(4)]
    out[K] = r
    print("K", K, json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 3) for x in v]) for k, v in r.items()}), flush=True)

# ---- Q2: sequence-level label noise (all rows >= 99, |y| weights; and scored rows) ----
q2 = {}
for name, msk in [("all_rows", np.broadcast_to(np.arange(T)[None] >= WARM, (256, T))), ("scored", Hm)]:
    r = []
    for j in range(2):
        w = np.abs(Hy[..., j]) * msk; yw = Hy[..., j]
        W = w.sum(1); mu_s = (w * yw).sum(1) / np.maximum(W, 1e-9)
        mu = (W * mu_s).sum() / W.sum()
        between = (W * (mu_s - mu) ** 2).sum() / W.sum()
        total = (w * (yw - mu) ** 2).sum() / w.sum()
        # block noise: 20 blocks of 1000 rows; noise var of the seq mean ~ var_between_blocks(weighted)/n_eff_blocks
        wb = w[:, :20000].reshape(256, 20, 1000).sum(-1); yb = (w * yw)[:, :20000].reshape(256, 20, 1000).sum(-1) / np.maximum(wb, 1e-9)
        nv = []
        for i in range(256):
            ok = wb[i] > 0
            if ok.sum() < 3: continue
            ww = wb[i][ok]; m_ = (ww * yb[i][ok]).sum() / ww.sum()
            vb = (ww * (yb[i][ok] - m_) ** 2).sum() / ww.sum()
            neff = ww.sum() ** 2 / (ww ** 2).sum()
            nv.append((W[i], vb / neff))
        nv = np.array(nv); noise = (nv[:, 0] * nv[:, 1]).sum() / nv[:, 0].sum()
        r.append(dict(between_share=float(between / total), seqmean_noise_over_between=float(noise / between)))
    q2[name] = r
    print("Q2", name, r, flush=True)
json.dump(dict(weighting=out, seq_noise=q2), open(OUT / "a2b_weighting_bias.json", "w"), indent=1)
