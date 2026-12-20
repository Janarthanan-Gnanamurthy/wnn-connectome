"""DIAGNOSTIC: (1) per-class in-sample optimism (R vs H, baseline-adjusted) -> how much of the error is
label-noise-driven variance, and how much an in-sample (non-cross-fitted) teacher label would be contaminated;
(2) causal-ensemble teacher headroom on H (members m1, m2, epoch5, ckbest)."""
import numpy as np, random, json
from pathlib import Path
C = Path(r"D:\wnn_connectome_starterpack\next\cache")
E = Path(r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\errors\cache")
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\labels")
H = sorted(random.Random(42).sample(range(1873), 256)); Hs = set(H)
R = [g for g in range(1873) if g not in Hs]
cls = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
Y = np.load(C / "y.npy", mmap_mode="r"); M = np.load(C / "mask.npy", mmap_mode="r")

def moments(pred_mm, groups):
    """per-seq weighted moments for official WP (pooled): sums of w, wy, wp, wyy, wpp, wyp per target."""
    out = np.zeros((len(groups), 2, 6))
    for k, g in enumerate(groups):
        m = np.asarray(M[g]).astype(bool); m[:99] = False
        y = np.clip(np.asarray(Y[g])[m], -2, 2); p = np.clip(np.asarray(pred_mm[g], np.float32)[m], -2, 2)
        w = np.abs(y)
        out[k] = np.stack([w.sum(0), (w*y).sum(0), (w*p).sum(0), (w*y*y).sum(0), (w*p*p).sum(0), (w*y*p).sum(0)], 1)
    return out

def wp(Ms):
    s = Ms.sum(0); r = []
    for j in range(2):
        W, Sy, Sp, Syy, Spp, Syp = s[j]
        cov = Syp - Sy*Sp/W; vy = Syy - Sy*Sy/W; vp = Spp - Sp*Sp/W
        r.append(cov/np.sqrt(vy*vp))
    return float(np.mean(r))

res = {}
mods = {"ckbest": np.load(C / "ckbest.npy", mmap_mode="r"), "epoch5": np.load(C / "epoch5.npy", mmap_mode="r"),
        "baseline": np.load(E / "baseline.npy", mmap_mode="r"), "cklatest": np.load(E / "cklatest.npy", mmap_mode="r")}
mom = {k: (moments(v, H), moments(v, R)) for k, v in mods.items()}
for k, (mh, mr) in mom.items():
    res[k] = dict(H=wp(mh), R=wp(mr), by_class={c: (wp(mh[cls[H] == c]), wp(mr[cls[R] == c])) for c in range(4)})
    print(k, json.dumps(res[k]), flush=True)
for k in ["ckbest", "epoch5", "cklatest"]:
    adj = (res[k]["R"] - res[k]["H"]) - (res["baseline"]["R"] - res["baseline"]["H"])
    adjc = {c: (res[k]["by_class"][c][1] - res[k]["by_class"][c][0]) - (res["baseline"]["by_class"][c][1] - res["baseline"]["by_class"][c][0]) for c in range(4)}
    print("optimism (R-H minus baseline R-H)", k, round(adj, 4), {c: round(v, 4) for c, v in adjc.items()})
    res[k]["optimism"] = adj; res[k]["optimism_by_class"] = adjc

# (2) ensembles on H
Hy = np.clip(np.asarray(Y[H], np.float32), -2, 2); Hm = np.asarray(M[H]).astype(bool); Hm[:, :99] = False
preds = {"ckbest": np.asarray(mods["ckbest"][H], np.float32), "epoch5": np.asarray(mods["epoch5"][H], np.float32)}
for name, p in [("m1", r"D:\wnn_connectome_starterpack\next\runs\m1_h192_s2_20261026_135613\oof"),
                ("m2", r"D:\wnn_connectome_starterpack\next\runs\m2_ms128_s11_20261026_150811\oof")]:
    g = np.load(Path(p) / "groups.npy"); f = sorted(Path(p).glob("ema_epoch0*_pred.npy"))[-1]
    a = np.load(f, mmap_mode="r"); assert list(g) == H, (name, g[:5])
    preds[name] = np.asarray(a, np.float32); print(name, f.name, a.shape)
yy = Hy[Hm]
def wpp(p):
    return float(np.mean([np.corrcoef if False else
        (lambda y, q, w: ((w*(y-(w*y).sum()/w.sum()))*(q-(w*q).sum()/w.sum())).sum() /
         np.sqrt((w*(y-(w*y).sum()/w.sum())**2).sum()*(w*(q-(w*q).sum()/w.sum())**2).sum()))(yy[:, j], np.clip(p[:, j], -2, 2), np.abs(yy[:, j])) for j in range(2)]))
P = {k: v[Hm] for k, v in preds.items()}
for k, v in P.items():
    res.setdefault("ens", {})[k] = wpp(v)
ks = list(P)
corr = {f"{a}-{b}": float(np.mean([np.corrcoef(P[a][:, j], P[b][:, j])[0, 1] for j in range(2)])) for i, a in enumerate(ks) for b in ks[i+1:]}
sd = {k: P[k].std(0) for k in ks}
avg = sum(P[k] / sd[k] for k in ks) / len(ks)
res["ens"]["avg4"] = wpp(avg); res["ens"]["avg_m1_ckbest"] = wpp(P["m1"]/sd["m1"] + P["ckbest"]/sd["ckbest"])
res["ens"]["avg_m1_m2_ckbest"] = wpp(P["m1"]/sd["m1"] + P["ckbest"]/sd["ckbest"] + P["m2"]/sd["m2"])
res["ens"]["corr"] = corr
print(json.dumps(res["ens"], indent=0))
json.dump(res, open(OUT / "a3_memo_ens.json", "w"), indent=1, default=float)
