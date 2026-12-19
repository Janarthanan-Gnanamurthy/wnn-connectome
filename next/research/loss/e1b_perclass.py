"""LOSS E1b: per-class version of E1 (affine + slow-level components of ckbest predictions), fit on R, score H."""
import numpy as np, random
Z = np.load("e1_ckbest.npz"); A, B, S = Z["A"], Z["B"], Z["S"]
cls = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
N = A.shape[0]; H = np.array(sorted(random.Random(42).sample(range(N), 256))); isH = np.zeros(N, bool); isH[H] = True; R = np.where(~isH)[0]
D = A.shape[-1]
def mom(idx, betas_c):
    out = np.zeros((len(idx), 2, 6))
    for t in range(2):
        Bt = betas_c[cls[idx], t]; a = A[idx, t]; b = B[idx, t]; av = np.einsum("nij,nj->ni", a, Bt)
        out[:, t] = np.column_stack([a[:, 0, 0], b[:, 0], av[:, 0], S[idx, t], (av * Bt).sum(1), (b * Bt).sum(1)])
    return out
def wp(mo):
    W, Sy, Sp, Syy, Spp, Syp = [mo[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W)); return r.mean(-1), r
rng = np.random.default_rng(0); C = rng.multinomial(256, np.full(256, 1 / 256), size=2000).astype(float)
keep = H != 1652
base = np.zeros((4, 2, D)); base[:, :, 1] = 1; mb = mom(H, base)
for name, F in {"pc_affine": [0, 1], "pc_p+other": [0, 1, 2], "pc_p+ema0.002": [0, 1, 4], "pc_p+cummean": [0, 1, 6], "pc_all": list(range(D))}.items():
    be = np.zeros((4, 2, D))
    for c in range(4):
        Rc = R[cls[R] == c]
        for t in range(2):
            G = A[Rc, t].sum(0)[np.ix_(F, F)]; g = B[Rc, t].sum(0)[F]
            be[c, t, F] = np.linalg.solve(G + 1e-6 * np.eye(len(F)), g)
    ma = mom(H, be)
    d = wp((C @ ma.reshape(256, -1)).reshape(-1, 2, 6))[0] - wp((C @ mb.reshape(256, -1)).reshape(-1, 2, 6))[0]
    d2 = wp(ma[keep].sum(0))[0] - wp(mb[keep].sum(0))[0]
    cw = [wp(ma[cls[H] == c].sum(0))[0] - wp(mb[cls[H] == c].sum(0))[0] for c in range(4)]
    print(f"{name:14s} d={wp(ma.sum(0))[0]-wp(mb.sum(0))[0]:+.5f} [{np.percentile(d,2.5):+.5f},{np.percentile(d,97.5):+.5f}] no1652 {d2:+.5f} within-class d={np.round(cw,4)} coefs_c3_t0={np.round(be[3,0,F],3)}")
