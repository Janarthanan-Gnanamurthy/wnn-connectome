"""stats_skeptic: fine-tune SEED twins on H - prediction correlation and the gain of averaging the two seeds'
predictions (upper-bound proxy for a 2-seed weight soup). Raw H predictions, 41 MB per file, one pair at a time."""
import json, random, sys
from pathlib import Path
import numpy as np
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Yall = np.load(NEXT / "cache" / "y.npy", mmap_mode="r"); Mall = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
Y = np.clip(np.asarray(Yall[H], np.float32), -2, 2); M = np.asarray(Mall[H]).astype(bool); M[:, :99] = False
idx = np.flatnonzero(M.ravel()); sid = (idx // T).astype(np.int64)
ys = Y.reshape(-1, 2)[idx].astype(np.float64); w = np.abs(ys); del Y, Yall, Mall
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
NF = np.flatnonzero(VC != 0); ALL = np.arange(256)

def load(run, ep):
    f = R / run / "oof" / f"ema_epoch{ep:02d}_pred.npy"
    P = np.load(f, mmap_mode="r"); assert P.shape == (256, T, 2), P.shape
    gf = R / run / "oof" / "groups.npy"
    if gf.exists():
        g = [int(x) for x in np.load(gf)]; assert g == H, "group order"
    p = np.asarray(P).reshape(-1, 2)[idx].astype(np.float64); np.clip(p, -2, 2, out=p); return p

def moms(p):  # (256,2,6): W,Sy,Sp,Syy,Spp,Syp
    m = np.zeros((256, 2, 6))
    for k in range(2):
        for j, v in enumerate((w[:, k], w[:, k] * ys[:, k], w[:, k] * p[:, k], w[:, k] * ys[:, k] ** 2,
                               w[:, k] * p[:, k] ** 2, w[:, k] * ys[:, k] * p[:, k])):
            m[:, k, j] = np.bincount(sid, v, 256)
    return m
def wp(Ms):
    W, Sy, Sp, Syy, Spp, Syp = [Ms[..., j] for j in range(6)]
    return ((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))).mean(-1)
def wcorr(a, b, sel):
    out = []
    for k in range(2):
        ww = w[sel, k]; x = a[sel, k]; y = b[sel, k]
        mx, my = (ww * x).sum() / ww.sum(), (ww * y).sum() / ww.sum()
        out.append(((ww * (x - mx) * (y - my)).sum()) / np.sqrt((ww * (x - mx) ** 2).sum() * (ww * (y - my) ** 2).sum()))
    return float(np.mean(out))
rng = np.random.default_rng(0)
def boot(ma, mb, ix, B=3000):
    n = len(ix); C = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
    d = wp((C @ ma[ix].reshape(n, -1)).reshape(B, 2, 6)) - wp((C @ mb[ix].reshape(n, -1)).reshape(B, 2, 6))
    return float(wp(ma[ix].sum(0)) - wp(mb[ix].sum(0))), float(d.std()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

nfrow = np.isin(sid, NF)
PAIRS = [
 ("2x256 ftCTRL s42/s43", "pod_rsem2_20261028/ftCTRL_H_20261028_132551", "pod_rsem2_20261028/ftCTRL_H_s43_20261028_133756", (2, 3)),
 ("RSEM T6 s42/s43", "pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929", "pod_rsem2_20261028/ftRSEM_T6_H_s43_20261028_133756", (3,)),
 ("RSEM T6E s42/s43", "pod_rsem2_20261028/ftRSEM_T6E_H_20261028_132928", "pod_rsem2_20261028/ftRSEM_T6E_H_s43_20261028_133756", (3,)),
 ("3x320 pod/laptop (same seed)", "ftDBT_L3H320_H_20261108_012924", "ftCTRL6_L3H320_H_20261110_024646", (2,)),
 ("ADP 42/43 (pretrain+ft seeds)", "ftADP42_H_20261107_144626", "ftADP43_H_20261107_153708", (3,)),
]
for label, ra, rb, eps in PAIRS:
    for e in eps:
        try:
            a, b = load(ra, e), load(rb, e)
        except Exception as ex:
            print("FAIL", label, e, repr(ex)); continue
        c_all, c_nf = wcorr(a, b, slice(None)), wcorr(a, b, nfrow)
        ea, eb = a - ys, b - ys
        ce = wcorr(ea, eb, nfrow)
        ma, mb, mm = moms(a), moms(b), moms(0.5 * (a + b))
        mean_nf = 0.5 * (float(wp(ma[NF].sum(0))) + float(wp(mb[NF].sum(0))))
        mean_all = 0.5 * (float(wp(ma.sum(0))) + float(wp(mb.sum(0))))
        bl_nf, bl_all = float(wp(mm[NF].sum(0))), float(wp(mm.sum(0)))
        # bootstrap of blend - mean(members)
        n = len(NF); C = rng.multinomial(n, np.full(n, 1.0 / n), size=3000).astype(float)
        f = lambda m: wp((C @ m[NF].reshape(n, -1)).reshape(3000, 2, 6))
        d = f(mm) - 0.5 * (f(ma) + f(mb))
        pred_gain = mean_nf * (np.sqrt(2 / (1 + c_nf)) - 1)
        print("%-30s e%d | pred corr all %.5f NF %.5f | error corr NF %.4f | NF: A %.4f B %.4f blend %.4f | blend-mean NF %+.5f [%+.5f,%+.5f] (arith %+.5f) | all: blend-mean %+.5f" % (
            label, e, c_all, c_nf, ce, float(wp(ma[NF].sum(0))), float(wp(mb[NF].sum(0))), bl_nf,
            bl_nf - mean_nf, np.percentile(d, 2.5), np.percentile(d, 97.5), pred_gain, bl_all - mean_all))
        for K in (4, 5):
            print("     -> K=%d equal seeds, same pairwise corr: arithmetic gain NF %+.5f" % (K, mean_nf * (np.sqrt(K / (1 + (K - 1) * c_nf)) - 1)))
        del a, b
