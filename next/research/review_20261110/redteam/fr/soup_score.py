"""final_round: score the CPU weight soup (u=0.1 e2 + u=1.0 e2, 50/50) on all 256 H sequences under three masks."""
import json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"; OUT = Path(__file__).resolve().parent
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
def boot(a, b, sw, nb=4000):
    ix = np.flatnonzero(sw > 0); n = len(ix)
    C = rng.multinomial(n, np.full(n, 1 / n), size=nb).astype(np.float64)
    d = wp_s((C @ a[ix].reshape(n, -1)).reshape(nb, 2, 6)) - wp_s((C @ b[ix].reshape(n, -1)).reshape(nb, 2, 6))
    return np.percentile(d, 2.5), np.percentile(d, 97.5), float((d > 0).mean())
E = "oof/ema_epoch%02d_pred.npy"
def ld(rel, ep): return np.asarray(np.load(R / rel / (E % ep), mmap_mode="r")).astype(np.float32)
S = np.zeros((256, T, 2), np.float32); got = np.zeros(256, bool)
for st in (0, 64, 128, 192):
    z = np.load(OUT / f"soupcpu_soup_{st}_64.npz"); assert list(z["groups"]) == [H[p] for p in z["pos"]]
    S[z["pos"]] = z["P"]; got[z["pos"]] = True
assert got.all()
tw = ld("ftCTRL6_L3H320_H_20261110_024646", 2); u1 = ld("ftU1_L3H320_H_20261110_021203", 2); pod = ld("ftDBT_L3H320_H_20261108_012924", 2)
za = np.load(OUT / "soupcpu_a_0_8.npz")
print("sanity: CPU inference of parent A (twin u=0.1 e2) vs its saved GPU predictions, 8 seqs: max|diff| %.2e rms %.2e" % (
    np.abs(za["P"] - tw[za["pos"]]).max(), np.sqrt(((za["P"] - tw[za["pos"]]) ** 2).mean())))
pa = 0.5 * tw + 0.5 * u1
rms = lambda a, b: float(np.sqrt(((a[:, 99:] - b[:, 99:]) ** 2).mean()))
print("rms diff rows>=99: parents A vs B %.5f | weight soup vs prediction average %.5f | soup vs A %.5f | soup vs B %.5f" % (rms(tw, u1), rms(S, pa), rms(S, tw), rms(S, u1)))
def cr(a, b): return float(np.corrcoef(a[:, 99:].ravel(), b[:, 99:].ravel())[0, 1])
print("pred corr: soup~predavg %.6f  A~B %.6f" % (cr(S, pa), cr(tw, u1)))
ALL = np.ones(256); UN = (~CH).astype(float); NF = (VC != 0).astype(float); CO = (VC == 3).astype(float)
mb = moms(pod); mt = moms(tw)
print("\nabsolute WP on H (256):")
for tag, P in [("LB-best pod e2 (u=0.1)", pod), ("twin e2 (u=0.1) = parent A", tw), ("U1 e2 (u=1.0) = parent B", u1), ("prediction average A,B", pa), ("WEIGHT SOUP A,B (CPU fp32)", S)]:
    m = moms(P)
    print(f"{tag:30s} " + " | ".join(f"{mk}: all {wp(m[mk], ALL):.5f} NF {wp(m[mk], NF):.5f} coarse {wp(m[mk], CO):.5f} unch {wp(m[mk], UN):.5f}" for mk in MASKS))
print("\ndelta vs LB-best pod e2, and vs the laptop twin (same machine as the parents); 95% CI bootstrap over seqs, P(>0):")
for tag, P in [("U1 e2 (u=1.0)", u1), ("prediction average A,B", pa), ("WEIGHT SOUP A,B", S)]:
    m = moms(P)
    for ref, mr in (("pod", mb), ("twin", mt)):
        s = f"{tag:24s} vs {ref:4s}"
        for mk in MASKS:
            lo, hi, p = boot(m[mk], mr[mk], ALL)
            s += f" | {mk}: {wp(m[mk], ALL)-wp(mr[mk], ALL):+.5f} [{lo:+.4f},{hi:+.4f}] P{p:.2f} NF {wp(m[mk], NF)-wp(mr[mk], NF):+.5f} co {wp(m[mk], CO)-wp(mr[mk], CO):+.5f} unch {wp(m[mk], UN)-wp(mr[mk], UN):+.5f}"
        print(s)
# per-class deltas of the soup on scored rows, and robust stats
m = moms(S)
for mk in MASKS:
    full = wp(m[mk], ALL) - wp(mb[mk], ALL)
    inf = np.array([full - (wp(m[mk], (np.arange(256) != i).astype(float)) - wp(mb[mk], (np.arange(256) != i).astype(float))) for i in range(256)])
    k = np.ones(256); k[np.argsort(-inf)[:3]] = 0
    print(f"soup vs pod, {mk}: drop-best-3 {wp(m[mk], k)-wp(mb[mk], k):+.5f}; share of seqs with positive influence {100*(inf>0).mean():.0f}%; per class " +
          " ".join(f"c{c} {wp(m[mk], (VC==c).astype(float))-wp(mb[mk], (VC==c).astype(float)):+.5f}" for c in range(4)))
