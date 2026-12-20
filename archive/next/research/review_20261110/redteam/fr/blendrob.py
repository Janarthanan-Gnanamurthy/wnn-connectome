"""final_round: prediction-space blends as proxies for weight soups, under scored / unscored / all-row masks."""
import json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.clip(np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool)
NP = np.ones((256, T), bool); NP[:, :99] = False; M &= NP
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
CH = np.array([bool(cat[g]["chained"]) for g in H])
W = np.abs(Y).astype(np.float64)
MASKS = {"scored": M, "unscored": NP & ~M, "allrows": NP}
def moms(P):
    out = {}; P = np.clip(P.astype(np.float64), -2, 2)
    for name, mk in MASKS.items():
        w = W * mk[:, :, None]; m = np.zeros((256, 2, 6))
        m[..., 0] = w.sum(1); m[..., 1] = (w * Y).sum(1); m[..., 2] = (w * Y * Y).sum(1)
        m[..., 3] = (w * P).sum(1); m[..., 4] = (w * P * P).sum(1); m[..., 5] = (w * Y * P).sum(1)
        out[name] = m
    return out
def wp_s(s):
    Wt, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy * Sp / Wt) / np.sqrt((Syy - Sy * Sy / Wt) * (Spp - Sp * Sp / Wt))).mean(-1)
def wp(m, sw): return float(wp_s((m * sw[:, None, None]).sum(0)))
rng = np.random.default_rng(0)
def boot(a, b, sw, nb=2000):
    ix = np.flatnonzero(sw > 0); n = len(ix)
    C = rng.multinomial(n, np.full(n, 1 / n), size=nb).astype(np.float64)
    d = wp_s((C @ a[ix].reshape(n, -1)).reshape(nb, 2, 6)) - wp_s((C @ b[ix].reshape(n, -1)).reshape(nb, 2, 6))
    return np.percentile(d, 2.5), np.percentile(d, 97.5)
E = "oof/ema_epoch%02d_pred.npy"
def ld(rel, ep): return np.asarray(np.load(R / rel / (E % ep), mmap_mode="r")).astype(np.float32)
pod = "ftDBT_L3H320_H_20261108_012924"; tw = "ftCTRL6_L3H320_H_20261110_024646"; u1 = "ftU1_L3H320_H_20261110_021203"
base = ld(pod, 2); mb = moms(base)
ALL = np.ones(256); UN = (~CH).astype(float); NF = (VC != 0).astype(float)
def show(tag, P):
    m = moms(P); s = f"{tag:44s}"
    for mk in MASKS:
        lo, hi = boot(m[mk], mb[mk], ALL)
        s += f" | {mk}: all {wp(m[mk], ALL)-wp(mb[mk], ALL):+.5f} [{lo:+.4f},{hi:+.4f}] NF {wp(m[mk], NF)-wp(mb[mk], NF):+.5f} unch {wp(m[mk], UN)-wp(mb[mk], UN):+.5f}"
    print(s)
print("delta vs LB-best (pod ft e2, u=0.1); H 256 seqs; 95% CI = bootstrap over sequences")
U2 = ld(u1, 2); T2 = ld(tw, 2)
show("U1 e2 (u=1.0)", U2)
for a in (0.25, 0.5, 0.75):
    show(f"pred-avg {1-a:.2f}*twin_u0.1_e2 + {a:.2f}*U1_e2", (1 - a) * T2 + a * U2)
show("pred-avg 0.5*pod_e2 + 0.5*U1_e2", 0.5 * base + 0.5 * U2)
U1e1 = ld(u1, 1); U3 = ld(u1, 3)
show("pred-avg U1 e1+e2+e3", (U1e1 + U2 + U3) / 3); del U1e1, U3
P1 = ld(pod, 1); P3 = ld(pod, 3)
show("pred-avg pod e1+e2+e3 (epoch-soup proxy)", (P1 + base + P3) / 3)
show("pred-avg pod e2+e3", (base + P3) / 2)
show("pred-avg pod e1+e2", (base + P1) / 2); del P1, P3
pre = ld("DBT_L3H320_s42_20261108_004503", 7)
show("pred-avg 0.5*pre7 + 0.5*pod_e2 (WiSE proxy)", 0.5 * pre + 0.5 * base)
show("pred-avg 0.25*pre7 + 0.75*pod_e2", 0.25 * pre + 0.75 * base)
