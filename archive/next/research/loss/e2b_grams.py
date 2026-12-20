"""LOSS E2b (diagnostic, closed-form): weighted Gram statistics of frozen ckbest features v=[1,h,zd] (193)
on R rows of the headrefit row store under several TRAINING weightings, per class & target.
Row types: scored (s) / unscored (u, x1/rate to restore population) / propensity-weighted all rows (pi).
Schemes g(y) (y clipped +-2): abs=|y| (metric), abs01=|y|+0.1 (current trainy), one=1, sq=y^2, tick=|y|/unit_c, cap1=min(|y|,1)."""
import os, sys, json, random, time
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
FEAT = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\headrefit\feat"
tag = "ckbest"
UNITS = np.array([0.12543, 0.24133, 0.46854, 0.65687])
n_rows = json.load(open(os.path.join(FEAT, f"{tag}_valid_meta.json")))["n_rows"]
meta = np.load(os.path.join(FEAT, f"{tag}_valid_rows_meta.npy"), mmap_mode="r")
Hm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_h.npy"), mmap_mode="r")
Zm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_zd.npy"), mmap_mode="r")
pi_all = np.load(os.path.join(OUT, "pi_rows.npy"))
NG = 1873
H = sorted(random.Random(42).sample(range(NG), 256)); isH = np.zeros(NG, bool); isH[H] = True
SCH = ["abs", "abs01", "one", "sq", "tick", "cap1"]
PISCH = ["abs", "abs01", "one"]
D = 193
NS = len(SCH)
# slots: [scheme x {s,u}] + [pisch x pi]
NSLOT = 2 * NS + len(PISCH)
G = np.zeros((4, 2, NSLOT, D, D)); g = np.zeros((4, 2, NSLOT, D)); cnt = np.zeros((4, 2, NSLOT))
CH = 200000
t0 = time.time()
for s in range(0, n_rows, CH):
    e = min(n_rows, s + CH)
    mt = np.asarray(meta[s:e])
    keep = ~isH[mt["g"].astype(int)]
    if not keep.any():
        continue
    mt = mt[keep]
    X = np.empty((len(mt), D), np.float64); X[:, 0] = 1.0
    X[:, 1:129] = np.asarray(Hm[s:e])[keep]; X[:, 129:] = np.asarray(Zm[s:e])[keep]
    y = np.clip(mt["y"].astype(np.float64), -2, 2); sc = mt["scored"].astype(bool); inv = 1.0 / mt["rate"].astype(np.float64)
    c_ = mt["cls"].astype(int); pi = pi_all[s:e][keep].astype(np.float64)
    for c in range(4):
        rc = c_ == c
        if not rc.any():
            continue
        Xc = X[rc]
        for t in range(2):
            yc = y[rc, t]; a = np.abs(yc)
            gw = {"abs": a, "abs01": a + 0.1, "one": np.ones_like(a), "sq": a * a, "tick": a / UNITS[c], "cap1": np.minimum(a, 1.0)}
            for k, nm in enumerate(SCH):
                for rt, rm in enumerate([sc[rc], ~sc[rc]]):
                    if not rm.any():
                        continue
                    w = gw[nm][rm] * inv[rc][rm]
                    sl = 2 * k + rt
                    Xr = Xc[rm]
                    Xw = Xr * w[:, None]
                    G[c, t, sl] += Xw.T @ Xr; g[c, t, sl] += Xw.T @ yc[rm]; cnt[c, t, sl] += w.sum()
            for k, nm in enumerate(PISCH):
                w = gw[nm] * pi[rc] * inv[rc]
                sl = 2 * NS + k
                Xw = Xc * w[:, None]
                G[c, t, sl] += Xw.T @ Xc; g[c, t, sl] += Xw.T @ yc; cnt[c, t, sl] += w.sum()
    print(s, len(mt), round(time.time() - t0, 1), flush=True)
np.savez(os.path.join(OUT, "e2b_grams.npz"), G=G, g=g, cnt=cnt, SCH=np.array(SCH), PISCH=np.array(PISCH))
print("done", time.time() - t0)
