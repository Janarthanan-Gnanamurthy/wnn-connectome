"""Are H-tuned soup / blend recipes worth their in-sample H gain? Cross-fit over random halves of H (CPU, saved predictions)."""
import itertools, json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.clip(np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
idx = np.flatnonzero(M.ravel()); sid = (idx // T).astype(np.int64)
ys = Y.reshape(-1, 2)[idx].astype(np.float64); w = np.abs(ys); del Y
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]; NFm = VC != 0
def load(rel):
    P = np.asarray(np.load(R / rel, mmap_mode="r")); assert P.shape == (256, T, 2), (rel, P.shape)
    return np.clip(P.reshape(-1, 2)[idx].astype(np.float64), -2, 2)
POOL = [("base_L3H320_ft_e2", "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy"),
        ("CROP8k_e3", "ftCROP8k_L3H320_H_20261110_022531/oof/ema_epoch03_pred.npy"),
        ("U1_e3", "ftU1_L3H320_H_20261110_021203/oof/ema_epoch03_pred.npy"),
        ("pretrain_e7", "DBT_L3H320_s42_20261108_004503/oof/ema_epoch07_pred.npy"),
        ("256_chunk2000_e5", "ftD256_H_chunk2000_20261027_163206/oof/ema_epoch05_pred.npy"),
        ("L4H256_ft_e2", "ftDBT_L4H256_H_20261108_013410/oof/ema_epoch02_pred.npy")]
P = [load(rel) for _, rel in POOL]; K = len(P)
# per-seq Gram: vector v = [1, y, p_1..p_K], weights w per target -> G[s, t, i, j] = sum w v_i v_j
G = np.zeros((256, 2, K + 2, K + 2))
for t in range(2):
    V = np.stack([np.ones(len(idx)), ys[:, t]] + [p[:, t] for p in P], 1)
    for i in range(K + 2):
        for j in range(i, K + 2):
            G[:, t, i, j] = G[:, t, j, i] = np.bincount(sid, w[:, t] * V[:, i] * V[:, j], 256)
def wp_from(Gs, a):
    """Gs (...,2,K+2,K+2) summed over sequences; a (K,) weights -> mean over targets of weighted Pearson."""
    W = Gs[..., 0, 0]; Sy = Gs[..., 0, 1]; Syy = Gs[..., 1, 1]
    Sp = Gs[..., 0, 2:] @ a; Syp = Gs[..., 1, 2:] @ a; Spp = np.einsum("i,...ij,j->...", a, Gs[..., 2:, 2:], a)
    return ((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))).mean(-1)
e = np.eye(K); base = e[0]
nf = np.flatnonzero(NFm); al = np.arange(256)
print("single models (H all / non-fine):")
for k, (n, _) in enumerate(POOL): print(f"  {n:20s} {wp_from(G.sum(0), e[k]):.5f} / {wp_from(G[nf].sum(0), e[k]):.5f}")
# the other tool's four candidates as saved predictions
print("\nthe four new candidates (their saved H predictions), delta vs base, IN-SAMPLE as selected:")
rng = np.random.default_rng(0)
def cand_moms(p):
    m = np.zeros((256, 2, 6))
    for t in range(2):
        for i, v in enumerate([np.ones(len(idx)), ys[:, t], ys[:, t] ** 2, p[:, t], p[:, t] ** 2, ys[:, t] * p[:, t]]):
            m[:, t, i] = np.bincount(sid, w[:, t] * v, 256)
    return m
def wp6(s):
    W, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))).mean(-1)
mb = cand_moms(P[0])
for tag, ep in (("SOUP_L3H320 (0.40 base+0.30 CROP8k e3+0.15 U1 e3+0.15 pretrain)", 1), ("SOUP_4x256", 2), ("ENS2 0.65 soup320 + 0.35 256chunk2000", 3), ("ENS2 0.55 soup320 + 0.45 soup4x256", 4)):
    try: mc = cand_moms(load(f"soup_20261111/oof/ema_epoch{ep:02d}_pred.npy"))
    except Exception as ex: print("  missing", tag, repr(ex)); continue
    out = []
    for nm, ix in (("all", al), ("NF", nf)):
        n = len(ix); C = rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
        d = wp6((C @ mc[ix].reshape(n, -1)).reshape(2000, 2, 6)) - wp6((C @ mb[ix].reshape(n, -1)).reshape(2000, 2, 6))
        out.append(f"{nm} {wp6(mc[ix].sum(0)) - wp6(mb[ix].sum(0)):+.4f} [{np.percentile(d, 2.5):+.4f},{np.percentile(d, 97.5):+.4f}]")
    print(f"  {tag:66s} " + " | ".join(out))
# cross-fit: pick the best simplex weights (step 0.1) on half A, score on half B
grid = np.array([c for c in itertools.product(range(11), repeat=K) if sum(c) == 10], float) / 10
print(f"\ncross-fit of H-tuned prediction blends over the same pool ({len(grid)} weight vectors, step 0.1), 300 random halves:")
for objname, ix_all in (("tuned on ALL-class H", al), ("tuned on NON-FINE H", nf)):
    ins, oos_all, oos_nf, picks = [], [], [], []
    full = np.array([wp_from(G[ix_all].sum(0), a) for a in grid]); a_full = grid[full.argmax()]
    for s in range(300):
        perm = rng.permutation(256); A, B = perm[:128], perm[128:]
        A_o = np.intersect1d(A, ix_all); 
        sc = np.array([wp_from(G[A_o].sum(0), a) for a in grid]); a = grid[sc.argmax()]; picks.append(a)
        ins.append(sc.max() - wp_from(G[A_o].sum(0), base))
        Bn = np.intersect1d(B, nf)
        oos_all.append(wp_from(G[B].sum(0), a) - wp_from(G[B].sum(0), base)); oos_nf.append(wp_from(G[Bn].sum(0), a) - wp_from(G[Bn].sum(0), base))
    picks = np.array(picks)
    print(f"  {objname}: full-H best weights {dict(zip([n for n, _ in POOL], a_full))} -> in-sample gain {full.max() - wp_from(G[ix_all].sum(0), base):+.4f}")
    print(f"     half-A in-sample gain mean {np.mean(ins):+.4f} | OUT-OF-SAMPLE on half B: all {np.mean(oos_all):+.4f} (sd {np.std(oos_all):.4f}, P>0 {np.mean(np.array(oos_all) > 0):.2f}) | non-fine {np.mean(oos_nf):+.4f} (sd {np.std(oos_nf):.4f}, P>0 {np.mean(np.array(oos_nf) > 0):.2f})")
    print(f"     mean picked weights: " + ", ".join(f"{n} {m:.2f}" for (n, _), m in zip(POOL, picks.mean(0))))
