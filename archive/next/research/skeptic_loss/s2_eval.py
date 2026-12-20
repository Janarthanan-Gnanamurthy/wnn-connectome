"""SKEPTIC_LOSS S2 (diagnostic): affine readouts [1,p0,p1] fitted on R under different row weightings,
scored on H with the exact metric (|clip y| weights on scored rows).  Paired bootstrap over H seqs, +- group 1652.
Plus mechanism table: scored vs unscored rows, per class: weighted mean y, mean p, slope of y on p."""
import os, sys, random, numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
NX = r"D:\wnn_connectome_starterpack\next"
cls = np.load(os.path.join(NX, "folds", "valid_unit_class.npy")).astype(int)
NG = 1873
H = sorted(random.Random(42).sample(range(NG), 256)); isH = np.zeros(NG, bool); isH[H] = True
R = np.where(~isH)[0]
Hn = np.array(H); keep = Hn != 1652
rng = np.random.default_rng(0)
CB = rng.multinomial(256, np.full(256, 1 / 256), size=2000).astype(float)
CB2 = np.random.default_rng(1).multinomial(keep.sum(), np.full(keep.sum(), 1 / keep.sum()), size=2000).astype(float)


def wp_from(mo):  # mo (...,2,6) -> mean over targets
    W, Sy, Sp, Syy, Spp, Syp = [mo[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))
    return r.mean(-1)


def moments(M, betas):  # betas (NG,2,3) per seq -> (256,2,6)
    out = np.zeros((256, 2, 6))
    for t in range(2):
        A = M[Hn, t, 0, 0]  # scored, |y| weights
        b = betas[Hn, t]
        Ab = np.einsum("nij,nj->ni", A[:, :3, :3], b)
        out[:, t] = np.column_stack([A[:, 0, 0], A[:, 0, 3], Ab[:, 0], A[:, 3, 3], (Ab * b).sum(1), np.einsum("ni,ni->n", A[:, 3, :3], b)])
    return out


def boot(ma, mb):
    d = wp_from(ma.sum(0)) - wp_from(mb.sum(0))
    db = wp_from(np.einsum("bn,nij->bij", CB, ma)) - wp_from(np.einsum("bn,nij->bij", CB, mb))
    a2, b2 = ma[keep], mb[keep]
    d2 = wp_from(a2.sum(0)) - wp_from(b2.sum(0))
    db2 = wp_from(np.einsum("bn,nij->bij", CB2, a2)) - wp_from(np.einsum("bn,nij->bij", CB2, b2))
    return d, np.percentile(db, [2.5, 97.5]), d2, np.percentile(db2, [2.5, 97.5])


def gram(M, idx, scheme, floor):
    # returns G (2,4,4) summed over idx
    Ms = M[idx]
    def W(rt):
        return Ms[:, :, rt, 0] + floor * Ms[:, :, rt, 1]
    if scheme == "W1":
        G = W(0) + W(1)
    elif scheme == "W3":
        G = W(0) + 0.1 * W(1)
    elif scheme == "W2":
        G = W(0)
    elif scheme == "U":  # unscored only (control)
        G = W(1)
    return G.sum(0)


def solve(G):
    return np.stack([np.linalg.solve(G[t, :3, :3], G[t, :3, 3]) for t in range(2)])


for tag in sys.argv[1:]:
    M = np.load(os.path.join(OUT, f"s1_M_{tag}.npy"))
    orig = np.zeros((NG, 2, 3)); orig[:, 0, 1] = 1; orig[:, 1, 2] = 1
    mo0 = moments(M, orig)
    print(f"== {tag}: orig H WP {wp_from(mo0.sum(0)):.5f}  no1652 {wp_from(mo0[keep].sum(0)):.5f}")
    mos = {}
    for floor in [0.1, 0.0]:
        for mode in ["shared", "perclass"]:
            for sch in ["W1", "W3", "W2", "U"]:
                betas = np.zeros((NG, 2, 3))
                if mode == "shared":
                    betas[:] = solve(gram(M, R, sch, floor))[None]
                else:
                    for c in range(4):
                        betas[cls == c] = solve(gram(M, R[cls[R] == c], sch, floor))[None]
                mo = moments(M, betas); mos[(floor, mode, sch)] = mo
                d, ci, d2, ci2 = boot(mo, mo0)
                print(f"  floor{floor} {mode:8s} {sch}: H {wp_from(mo.sum(0)):.5f} vs orig {d:+.5f} [{ci[0]:+.4f},{ci[1]:+.4f}] no1652 {d2:+.5f} [{ci2[0]:+.4f},{ci2[1]:+.4f}]  coef_t0={np.round(betas[cls==3][0,0],3) if mode=='perclass' else np.round(betas[0,0],3)}")
    for floor in [0.1]:
        for mode in ["shared", "perclass"]:
            for a, b in [("W3", "W1"), ("W2", "W1"), ("U", "W1")]:
                d, ci, d2, ci2 = boot(mos[(floor, mode, a)], mos[(floor, mode, b)])
                print(f"  contrast floor{floor} {mode} {a}-{b}: {d:+.5f} [{ci[0]:+.4f},{ci[1]:+.4f}] no1652 {d2:+.5f} [{ci2[0]:+.4f},{ci2[1]:+.4f}]")
    # mechanism table
    print("  mechanism (|y|-weighted): split cls tgt | scored: mean_y mean_p slope corr | unscored: mean_y mean_p slope corr | scored share of |y| weight")
    for split, idx in [("R", R), ("H", Hn)]:
        for c in range(4):
            ic = idx[cls[idx] == c]
            for t in range(2):
                row = []
                for rt in range(2):
                    A = M[ic, t, rt, 0].sum(0)
                    W = A[0, 0]; my = A[0, 3] / W; mp = A[0, 1 + t] / W
                    vp = A[1 + t, 1 + t] / W - mp ** 2; vy = A[3, 3] / W - my ** 2; cv = A[1 + t, 3] / W - mp * my
                    row.append((my, mp, cv / vp, cv / np.sqrt(vp * vy), W))
                sh = row[0][4] / (row[0][4] + row[1][4])
                print(f"   {split} c{c} t{t} | S {row[0][0]:+.3f} {row[0][1]:+.3f} {row[0][2]:.3f} {row[0][3]:.3f} | U {row[1][0]:+.3f} {row[1][1]:+.3f} {row[1][2]:.3f} {row[1][3]:.3f} | share {sh:.3f}")
