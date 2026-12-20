"""final_round: robustness of candidate zips under a changed scoring mask / class mix / chain status.
CPU only, read-only on the repo. Saved H predictions (256 x 20000 x 2)."""
import json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.clip(np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool)
NP = np.ones((256, T), bool); NP[:, :99] = False
M &= NP
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
CH = np.array([bool(cat[g]["chained"]) for g in H])
W = np.abs(Y).astype(np.float64)           # (256,T,2)
print("H seqs", len(H), "scored share of need rows %.4f" % (M.sum() / NP.sum()),
      "| weight share of scored rows %.4f" % (W[M].sum() / W[NP].sum()))
print("class counts", np.bincount(VC, minlength=4), "chained", CH.sum())
MASKS = {"scored": M, "unscored": NP & ~M, "allrows": NP}
def moms(P):
    out = {}
    P = np.clip(P.astype(np.float64), -2, 2)
    for name, mk in MASKS.items():
        w = W * mk[:, :, None]
        m = np.zeros((256, 2, 6))
        m[..., 0] = w.sum(1); m[..., 1] = (w * Y).sum(1); m[..., 2] = (w * Y * Y).sum(1)
        m[..., 3] = (w * P).sum(1); m[..., 4] = (w * P * P).sum(1); m[..., 5] = (w * Y * P).sum(1)
        out[name] = m
    return out
def wp_s(s):
    Wt, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy * Sp / Wt) / np.sqrt((Syy - Sy * Sy / Wt) * (Spp - Sp * Sp / Wt))).mean(-1)
def wp(m, sw=None):
    if sw is None: sw = np.ones(256)
    return float(wp_s((m * sw[:, None, None]).sum(0)))
rng = np.random.default_rng(0)
def boot(a, b, sw=None, nb=2000):
    if sw is None: sw = np.ones(256)
    ix = np.flatnonzero(sw > 0); n = len(ix)
    C = rng.multinomial(n, np.full(n, 1 / n), size=nb).astype(np.float64) * sw[ix][None, :]
    d = wp_s((C @ a[ix].reshape(n, -1)).reshape(nb, 2, 6)) - wp_s((C @ b[ix].reshape(n, -1)).reshape(nb, 2, 6))
    return d.std(), np.percentile(d, 2.5), np.percentile(d, 97.5)
E = "oof/ema_epoch%02d_pred.npy"
MODELS = [("pre7_3x320 (LB .66195)", "DBT_L3H320_s42_20261108_004503", 7),
          ("ft_e1_pod", "ftDBT_L3H320_H_20261108_012924", 1),
          ("ft_e2_pod (LB .66505)", "ftDBT_L3H320_H_20261108_012924", 2),
          ("ft_e3_pod", "ftDBT_L3H320_H_20261108_012924", 3),
          ("ft_e4_pod", "ftDBT_L3H320_H_20261108_012924", 4),
          ("twin_u0.1_e1", "ftCTRL6_L3H320_H_20261110_024646", 1),
          ("twin_u0.1_e2", "ftCTRL6_L3H320_H_20261110_024646", 2),
          ("twin_u0.1_e3", "ftCTRL6_L3H320_H_20261110_024646", 3),
          ("U1_u1.0_e1", "ftU1_L3H320_H_20261110_021203", 1),
          ("U1_u1.0_e2", "ftU1_L3H320_H_20261110_021203", 2),
          ("U1_u1.0_e3", "ftU1_L3H320_H_20261110_021203", 3),
          ("L4H256_big2_e2 (LB .66439)", "ftDBT_L4H256_H_20261108_013410", 2),
          ("L3H256_e2 (LB .66366)", "ftD256L3_H_20261027_220529", 2),
          ("L2H256_e3 (LB .66235)", "ftD256_H_20261027_040359", 3),
          ("TXC0_2x128_e3 (LB .66066)", "ftTX_C0_H_20261109_232346", 3),
          ("D1_2x128_e6 (LB .65980)", "ftD1_H_hard_20261027_015623", 6)]
MM = {}
for tag, rel, ep in MODELS:
    try:
        P = np.asarray(np.load(R / rel / (E % ep), mmap_mode="r"))
        assert P.shape == (256, T, 2), P.shape
        MM[tag] = moms(P); del P
    except Exception as e:
        print("LOAD FAIL", tag, repr(e)[:120])
np.save("moms_tags.npy", np.array(list(MM.keys())))
np.savez_compressed("moms.npz", **{f"{t}|{k}": v for t, d in MM.items() for k, v in d.items()}, VC=VC, CH=CH)
# sequence weights for subsets / mixes
share_H = np.bincount(VC, minlength=4) / 256.0
def mix(target):
    t = np.array(target, float) / sum(target)
    return (t / share_H)[VC]
SUB = {"all256": np.ones(256), "nonfine": (VC != 0).astype(float), "coarse": (VC == 3).astype(float),
       "unchained": (~CH).astype(float), "chained": CH.astype(float),
       "mix_valid": mix([21.2, 18.5, 23.0, 37.2]), "mix_LBest(jy)": mix([15, 14, 30, 41]), "mix_train": mix([12.3, 11.9, 32.9, 43.0])}
base = "ft_e2_pod (LB .66505)"
for mk in MASKS:
    print(f"\n=== mask = {mk}: WP per subset; then delta vs {base} ===")
    print(f"{'model':28s} " + " ".join(f"{s:>13s}" for s in SUB))
    for tag in MM:
        print(f"{tag:28s} " + " ".join(f"{wp(MM[tag][mk], sw):13.5f}" for sw in SUB.values()))
    print("--- delta vs base, with bootstrap SD (seq resampling) on all256 and unchained")
    for tag in MM:
        if tag == base: continue
        ds = [wp(MM[tag][mk], sw) - wp(MM[base][mk], sw) for sw in SUB.values()]
        sd_all, lo, hi = boot(MM[tag][mk], MM[base][mk])
        sd_u, lou, hiu = boot(MM[tag][mk], MM[base][mk], SUB["unchained"])
        print(f"{tag:28s} " + " ".join(f"{d:+13.5f}" for d in ds) + f" | all sd {sd_all:.5f} CI[{lo:+.4f},{hi:+.4f}] unch sd {sd_u:.5f} CI[{lou:+.4f},{hiu:+.4f}]")
