"""DIAGNOSTIC (inference-free, cached predictions only). skeptic_labels.
Re-computes 'in-sample optimism' = (R - H)_model - (R - H)_baseline with a sequence bootstrap,
checks the influence of H outlier group 1652, and recomputes spread-matched causal ensembles on H correctly.
"""
import numpy as np, random, json
from pathlib import Path

C = Path(r"D:\wnn_connectome_starterpack\next\cache")
E = Path(r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\errors\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\skeptic_labels")
H = sorted(random.Random(42).sample(range(1873), 256)); Hs = set(H)
R = [g for g in range(1873) if g not in Hs]
Y = np.load(C / "y.npy", mmap_mode="r"); M = np.load(C / "mask.npy", mmap_mode="r")
cls = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
models = {"ckbest": C / "ckbest.npy", "epoch5": C / "epoch5.npy", "cklatest": E / "cklatest.npy",
          "baseline": E / "baseline.npy", "mdn": E / "mdn.npy", "auxfast": E / "auxfast.npy",
          "holdjump": E / "holdjump.npy", "mdnfast": E / "mdnfast.npy", "latched": E / "latched.npy"}
mm = {k: np.load(v, mmap_mode="r") for k, v in models.items()}
mom = {k: np.zeros((1873, 2, 6)) for k in models}
for g in range(1873):
    m = np.asarray(M[g]).astype(bool); m[:99] = False
    y = np.clip(np.asarray(Y[g], np.float32)[m], -2, 2).astype(np.float64); w = np.abs(y)
    for k in models:
        p = np.clip(np.asarray(mm[k][g], np.float32)[m], -2, 2).astype(np.float64)
        mom[k][g] = np.stack([w.sum(0), (w * y).sum(0), (w * p).sum(0), (w * y * y).sum(0), (w * p * p).sum(0), (w * y * p).sum(0)], 1)
np.savez(OUT / "s1_moments.npz", **mom)

def wp(Ms):
    s = Ms.sum(0); r = []
    for j in range(2):
        W, Sy, Sp, Syy, Spp, Syp = s[j]
        r.append((Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W)))
    return float(np.mean(r))

Ha = np.array(H); Ra = np.array(R)
H_no = Ha[Ha != 1652]
rng = np.random.RandomState(0); B = 2000
res = {}
for k in models:
    res[k] = dict(H=wp(mom[k][Ha]), R=wp(mom[k][Ra]), H_no1652=wp(mom[k][H_no]))
print(json.dumps(res, indent=0))

def optim(k, hset, rset):
    return (wp(mom[k][rset]) - wp(mom[k][hset])) - (wp(mom["baseline"][rset]) - wp(mom["baseline"][hset]))

out = {}
bs_idx = [(rng.choice(Ha, len(Ha)), rng.choice(Ra, len(Ra))) for _ in range(B)]
bs_idx_no = [(rng.choice(H_no, len(H_no)), rng.choice(Ra, len(Ra))) for _ in range(B)]
for k in [m for m in models if m != "baseline"]:
    pt = optim(k, Ha, Ra); pt_no = optim(k, H_no, Ra)
    bs = np.array([optim(k, h, r) for h, r in bs_idx[:600]])
    # coarse class only
    Hc3 = Ha[cls[Ha] == 3]; Rc3 = Ra[cls[Ra] == 3]
    pt3 = optim(k, Hc3, Rc3)
    out[k] = dict(opt=pt, se=float(bs.std()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                  opt_no1652=pt_no, opt_coarse=pt3, H_minus_baseline=res[k]["H"] - res["baseline"]["H"])
    print(k, json.dumps({a: (round(b, 4) if isinstance(b, float) else [round(x, 4) for x in b]) for a, b in out[k].items()}), flush=True)

# class-composition-matched optimism: reweight per-class moments so R has H's class weight shares (affine-free check)
# (simple version: per-class optimism averaged with H weight shares)
for k in ["ckbest", "epoch5", "cklatest", "mdn", "latched"]:
    oc = []; ws = []
    for c in range(4):
        hc = Ha[cls[Ha] == c]; rc = Ra[cls[Ra] == c]
        oc.append(optim(k, hc, rc)); ws.append(mom["baseline"][hc][:, :, 0].sum())
    ws = np.array(ws) / sum(ws)
    out[k]["opt_by_class"] = [float(x) for x in oc]; out[k]["opt_classavg"] = float((np.array(oc) * ws).sum())
    print(k, "per-class optimism", np.round(oc, 4), "H-weight-avg", round(out[k]["opt_classavg"], 4))

# --- causal ensembles on H, done correctly (no clip artefact) ---
Hy = np.clip(np.asarray(Y[H], np.float32), -2, 2); Hm = np.asarray(M[H]).astype(bool); Hm[:, :99] = False
P = {"ckbest": np.asarray(mm["ckbest"][H], np.float32)[Hm], "epoch5": np.asarray(mm["epoch5"][H], np.float32)[Hm]}
for name, p in [("m1", r"D:\wnn_connectome_starterpack\next\runs\m1_h192_s2_20261026_135613\oof\ema_epoch05_pred.npy"),
                ("m2", r"D:\wnn_connectome_starterpack\next\runs\m2_ms128_s11_20261026_150811\oof\ema_epoch04_pred.npy")]:
    g = np.load(Path(p).parent / "groups.npy"); assert list(g) == H
    P[name] = np.asarray(np.load(p, mmap_mode="r"), np.float32)[Hm]
yy = Hy[Hm]; sq = np.broadcast_to(np.arange(256)[:, None], Hm.shape)[Hm]
keep = sq != H.index(1652)
def wpp(p, sel=None):
    r = []
    for j in range(2):
        y = yy[:, j] if sel is None else yy[sel, j]; q = np.clip(p[:, j] if sel is None else p[sel, j], -2, 2); w = np.abs(y)
        W = w.sum(); my = (w * y).sum() / W; mq = (w * q).sum() / W
        r.append((w * (y - my) * (q - mq)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return float(np.mean(r))
sd = {k: P[k].std(0) for k in P}; sbar = np.mean([sd[k] for k in P], 0)
ens = {}
for combo in [("ckbest",), ("epoch5",), ("m1",), ("m2",), ("ckbest", "m1"), ("epoch5", "m1"), ("ckbest", "epoch5", "m1"), ("ckbest", "epoch5", "m1", "m2"), ("epoch5", "m1", "m2")]:
    raw = sum(P[k] for k in combo) / len(combo)
    std = sum(P[k] / sd[k] for k in combo) / len(combo) * sbar
    ens["+".join(combo)] = dict(raw=wpp(raw), spread=wpp(std), raw_no1652=wpp(raw, keep))
    print("ens", "+".join(combo), {a: round(b, 5) for a, b in ens["+".join(combo)].items()}, flush=True)
json.dump(dict(scores=res, optimism=out, ens=ens), open(OUT / "s1_optimism.json", "w"), indent=1, default=float)
