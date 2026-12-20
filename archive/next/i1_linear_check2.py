"""i1 follow-up 2: sequence-bootstrap CI for the cross-fitted linear correction with x = i1 scaled mid move since i0's mid
last changed; transforms (raw / tanh / clip); move-only constraint (d t0 = -d t1); per-class breakdown."""
import io, random, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(__file__).resolve().parent; sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
R = NEXT / "runs"; OUT = R / "i1_probe_20261111"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
P = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)
cache = OUT / "x_feats.npz"
if cache.exists():
    z = np.load(cache); F, Pp, Yy, Sq, Cl = z["F"], z["P"], z["Y"], z["S"], z["C"]
else:
    fs, ps, ys, sq, cl = [], [], [], [], []
    rd = NL.SeqReader()
    for i, g in enumerate(H):
        X = np.asarray(rd.read("valid", int(g))[0], np.float64)
        mids = []
        for base in (0, 52):
            mid = (X[:, base] + X[:, base + 11]) / 2; dm = np.diff(mid, prepend=mid[0])
            s = pd.Series(np.abs(dm)).ewm(span=1024, adjust=False).mean().to_numpy() + 1e-6
            mids.append((dm, s))
        (dm0, s0), (dm1, s1) = mids
        last0 = np.maximum.accumulate(np.where(dm0 != 0, np.arange(T), 0))
        cum1 = np.cumsum(dm1 / s1); x_scaled = cum1 - cum1[last0]
        cr = np.cumsum(dm1); x_raw = cr - cr[last0]
        cum0 = np.cumsum(dm0 / s0)
        x_i0_tr = cum0 - np.r_[np.zeros(64), cum0[:-64]]          # i0 own 64-row scaled move (control feature)
        rows = np.flatnonzero(M[i])
        fs.append(np.stack([x_scaled, x_raw, x_i0_tr], 1)[rows]); ps.append(np.clip(P[i, rows], -2, 2))
        ys.append(np.clip(Y[i, rows], -2, 2)); sq.append(np.full(len(rows), i)); cl.append(np.full(len(rows), VC[i]))
    F, Pp, Yy, Sq, Cl = (np.concatenate(z) for z in (fs, ps, ys, sq, cl))
    np.savez(cache, F=F, P=Pp, Y=Yy, S=Sq, C=Cl)
W = np.abs(Yy); half = Sq % 2 == 0; Rr = Yy - Pp; NF = Cl != 0
NS = 256

def stats(q, sel):
    """per-sequence sufficient statistics for weighted corr, shape (256, 2 targets, 6)."""
    st = np.zeros((NS, 2, 6))
    for k in (0, 1):
        w, a, b = W[sel, k], q[sel, k], Yy[sel, k]
        s = Sq[sel]
        for c, v in enumerate((w, w * a, w * b, w * a * a, w * b * b, w * a * b)):
            st[:, k, c] = np.bincount(s, v, minlength=NS)
    return st

def wp_from(st, wts):
    t = np.einsum("s,skc->kc", wts, st) if wts.ndim == 1 else np.einsum("bs,skc->bkc", wts, st)
    sw, sa, sb, saa, sbb, sab = (t[..., c] for c in range(6))
    cov = sab - sa * sb / sw; va = saa - sa ** 2 / sw; vb = sbb - sb ** 2 / sw
    return (cov / np.sqrt(va * vb)).mean(-1)

rng = np.random.default_rng(0)
BW = rng.multinomial(NS, np.full(NS, 1 / NS), size=2000).astype(float)
one = np.ones(NS)
sel_all = np.ones(len(Yy), bool)
base_st = {"all": stats(Pp, sel_all), "NF": stats(Pp, NF)}
for c in range(4):
    base_st[c] = stats(Pp, Cl == c)

def crossfit(x, move_only=False):
    corr = np.zeros_like(Pp); co = []
    for tr, te in ((half, ~half), (~half, half)):
        if move_only:   # d t0 = -b x, d t1 = +b x  (fit on m residual)
            r = (Rr[tr, 0] - Rr[tr, 1]) / 2; w = (W[tr, 0] + W[tr, 1]) / 2 + 1e-3
            xm, rm = (w * x[tr]).sum() / w.sum(), (w * r).sum() / w.sum()
            b = (w * (x[tr] - xm) * (r - rm)).sum() / (w * (x[tr] - xm) ** 2).sum(); co.append(b)
            corr[te, 0] = b * (x[te] - xm); corr[te, 1] = -b * (x[te] - xm)
        else:
            for k in (0, 1):
                r = Rr[tr, k]; w = W[tr, k] + 1e-3
                xm, rm = (w * x[tr]).sum() / w.sum(), (w * r).sum() / w.sum()
                b = (w * (x[tr] - xm) * (r - rm)).sum() / (w * (x[tr] - xm) ** 2).sum(); co.append(b)
                corr[te, k] = b * (x[te] - xm)
    return corr, co

xs = F[:, 0]; xr = F[:, 1]; x0 = F[:, 2]
sd = np.sqrt(np.average(xs ** 2, weights=W.mean(1)))
variants = {"scaled": xs, "raw": xr, "tanh(x/1sd)": np.tanh(xs / sd), "tanh(x/3sd)": np.tanh(xs / (3 * sd)),
            "clip 3sd": np.clip(xs, -3 * sd, 3 * sd), "CONTROL i0 own 64-row move": x0}
print(f"H scored rows {len(Yy):,}; base all {wp_from(base_st['all'], one):.5f} NF {wp_from(base_st['NF'], one):.5f}; x sd {sd:.3f}")
for name, x in variants.items():
    for mo in (False, True):
        corr, co = crossfit(x, mo)
        for a in (0.5, 1.0):
            q = Pp + a * corr
            out = f"{name:28s} {'move-only' if mo else 'free     '} a={a:3.1f} coefs " + " ".join(f"{c:+.4f}" for c in co)
            for tag, sel in (("all", sel_all), ("NF", NF)):
                st = stats(q, sel); d = wp_from(st, BW) - wp_from(base_st[tag], BW)
                d0 = wp_from(st, one) - wp_from(base_st[tag], one)
                out += f" | {tag} {d0:+.5f} [{np.percentile(d, 2.5):+.5f},{np.percentile(d, 97.5):+.5f}] P>0 {np.mean(d > 0):.2f}"
            if name == "scaled" and a == 0.5:
                out += " | by class " + " ".join(f"{c}:{wp_from(stats(q, Cl == c), one) - wp_from(base_st[c], one):+.5f}" for c in range(4))
            print(out, flush=True)
