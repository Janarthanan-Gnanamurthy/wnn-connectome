"""LOSS E2c (diagnostic): fit closed-form readouts on R under each training weighting (from e2b_grams.npz) and score
on H with the exact metric moments (headrefit A files, slots 0/2, v[:193]=[1,h,zd]). Paired bootstrap over H seqs,
with and without the outlier sequence 1652."""
import os, sys, json, random
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
FEAT = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\headrefit\feat"
tag = "ckbest"
D = 193
Z = np.load(os.path.join(OUT, "e2b_grams.npz"))
G, g = Z["G"], Z["g"]; SCH = list(Z["SCH"]); PISCH = list(Z["PISCH"]); NS = len(SCH)
NG = 1873
H = sorted(random.Random(42).sample(range(NG), 256))
cls = np.load(os.path.join(FEAT, f"{tag}_valid_cls.npy")).astype(int)
Amm = np.load(os.path.join(FEAT, f"{tag}_valid_A.npy"), mmap_mode="r")
bAll = np.load(os.path.join(FEAT, f"{tag}_valid_b.npy")); syy = np.load(os.path.join(FEAT, f"{tag}_valid_syy.npy"))
cache = os.path.join(OUT, "H_A193.npy")
if os.path.exists(cache):
    AH = np.load(cache)
else:
    AH = np.stack([np.asarray(Amm[h][[0, 2]])[:, :D, :D] for h in H]); np.save(cache, AH)
bH = bAll[H][:, [0, 2], :D]; yH = syy[H][:, [0, 2]]; cH = cls[H]
beta_orig = np.load(os.path.join(FEAT, f"{tag}_valid_beta_orig.npy"))[:, :D]  # (2,D) zp part is 0 for head_direct


def ridge(Gm, gv, lam):
    W = Gm[0, 0]; mu = Gm[0, 1:] / W
    var = np.maximum(np.diag(Gm)[1:] / W - mu ** 2, 1e-10)
    P = np.zeros(D); P[1:] = lam * W * var
    return np.linalg.solve(Gm + np.diag(P), gv)


def moments(betas_c):
    """betas_c (4,2,D) -> per-seq moments (256,2,6)"""
    out = np.zeros((len(H), 2, 6))
    for t in range(2):
        Bt = betas_c[cH, t]  # (n,D)
        Av = np.einsum("nij,nj->ni", AH[:, t], Bt)
        out[:, t] = np.column_stack([AH[:, t, 0, 0], bH[:, t, 0], Av[:, 0], yH[:, t], (Av * Bt).sum(1), (bH[:, t] * Bt).sum(1)])
    return out


def wp(mo):
    W, Sy, Sp, Syy, Spp, Syp = [mo[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))
    return r.mean(-1), r


rng = np.random.default_rng(0)
Cb = rng.multinomial(len(H), np.full(len(H), 1 / len(H)), size=2000).astype(float)
keep = np.array([h != 1652 for h in H])
rng2 = np.random.default_rng(1)
Cb2 = rng2.multinomial(keep.sum(), np.full(keep.sum(), 1 / keep.sum()), size=2000).astype(float)


def boot(ma, mb):
    n = len(ma)
    d = wp((Cb @ ma.reshape(n, -1)).reshape(-1, 2, 6))[0] - wp((Cb @ mb.reshape(n, -1)).reshape(-1, 2, 6))[0]
    a2, b2 = ma[keep], mb[keep]; n2 = len(a2)
    d2 = wp((Cb2 @ a2.reshape(n2, -1)).reshape(-1, 2, 6))[0] - wp((Cb2 @ b2.reshape(n2, -1)).reshape(-1, 2, 6))[0]
    return dict(d=wp(ma.sum(0))[0] - wp(mb.sum(0))[0], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                d_no1652=wp(a2.sum(0))[0] - wp(b2.sum(0))[0], lo2=np.percentile(d2, 2.5), hi2=np.percentile(d2, 97.5))


def classwise(mo):
    return [wp(mo[cH == c].sum(0))[0] for c in range(4)]


m_orig = moments(np.tile(beta_orig[None], (4, 1, 1)))
print("orig head H WP %.5f  per-class %s" % (wp(m_orig.sum(0))[0], np.round(classwise(m_orig), 4)))

MIX = {"W1_all": {"s": 1.0, "u": 1.0}, "W3_s+0.1u": {"s": 1.0, "u": 0.1}, "W2_scored": {"s": 1.0, "u": 0.0}}
res = {}
fits = {}
for lam in [1e-3, 1e-1, 1.0]:
    for mode in ["shared", "perclass"]:
        for nm in SCH:
            k = SCH.index(nm)
            for mx, cf in MIX.items():
                Gs = cf["s"] * G[:, :, 2 * k] + cf["u"] * G[:, :, 2 * k + 1]
                gs = cf["s"] * g[:, :, 2 * k] + cf["u"] * g[:, :, 2 * k + 1]
                fits[(lam, mode, nm, mx)] = (Gs, gs)
        for nm in PISCH:
            k = PISCH.index(nm)
            fits[(lam, mode, nm, "PI_all")] = (G[:, :, 2 * NS + k], g[:, :, 2 * NS + k])
        # PI + scored-boost hybrid not possible without split; skip
mos = {}
for key, (Gs, gs) in fits.items():
    lam, mode, nm, mx = key
    betas = np.zeros((4, 2, D))
    for t in range(2):
        if mode == "shared":
            b = ridge(Gs[:, t].sum(0), gs[:, t].sum(0), lam); betas[:, t] = b
        else:
            for c in range(4):
                betas[c, t] = ridge(Gs[c, t], gs[c, t], lam)
    mo = moments(betas); mos[key] = mo
    bb = boot(mo, m_orig)
    res["|".join(map(str, key))] = dict(H=wp(mo.sum(0))[0], cw=classwise(mo), **bb)
    print("%-6g %-8s %-6s %-10s H=%.5f d=%+.5f [%+.4f,%+.4f] no1652 d=%+.5f [%+.4f,%+.4f] cls=%s" % (
        lam, mode, nm, mx, wp(mo.sum(0))[0], bb["d"], bb["lo"], bb["hi"], bb["d_no1652"], bb["lo2"], bb["hi2"],
        np.round(classwise(mo), 4)), flush=True)

print("\n=== paired contrasts (A - B) ===")
contr = []
for lam in [1e-3, 1e-1, 1.0]:
    for mode in ["shared", "perclass"]:
        for mx in MIX:
            for nm in SCH:
                if nm != "abs01":
                    contr.append(((lam, mode, nm, mx), (lam, mode, "abs01", mx)))
        for nm in PISCH:
            contr.append(((lam, mode, nm, "PI_all"), (lam, mode, nm, "W1_all")))
            contr.append(((lam, mode, nm, "W2_scored"), (lam, mode, nm, "PI_all")))
cres = {}
for a, b in contr:
    bb = boot(mos[a], mos[b])
    cres["|".join(map(str, a)) + " - " + "|".join(map(str, b))] = bb
    print("%s  -  %s : d=%+.5f [%+.4f,%+.4f] no1652 d=%+.5f [%+.4f,%+.4f]" % (a, b[2:], bb["d"], bb["lo"], bb["hi"], bb["d_no1652"], bb["lo2"], bb["hi2"]))
json.dump(dict(res=res, contrasts=cres), open(os.path.join(OUT, "e2c_results.json"), "w"), indent=1, default=float)
