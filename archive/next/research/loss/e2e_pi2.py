"""LOSS E2e (diagnostic): stronger causal mask propensity = logistic probe on [frozen ckbest h(128), zd(64), 27 hand
features] (IRLS on R rows). Then |y|*pi2 all-row readout Grams (abs scheme) and H evaluation vs W1/PI/W2."""
import os, sys, json, random, time
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
FEAT = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\headrefit\feat"
tag = "ckbest"
n_rows = json.load(open(os.path.join(FEAT, f"{tag}_valid_meta.json")))["n_rows"]
meta = np.load(os.path.join(FEAT, f"{tag}_valid_rows_meta.npy"), mmap_mode="r")
Hm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_h.npy"), mmap_mode="r")
Zm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_zd.npy"), mmap_mode="r")
NG = 1873
H = sorted(random.Random(42).sample(range(NG), 256)); isH = np.zeros(NG, bool); isH[H] = True
gg = np.asarray(meta["g"][:n_rows]).astype(int); sc = np.asarray(meta["scored"][:n_rows]).astype(bool)
rate = np.asarray(meta["rate"][:n_rows]).astype(np.float64)
# reconstruct hand features (same as e2a) is costly; reuse e2a's linear score as one extra feature instead
pi1 = np.load(os.path.join(OUT, "pi_rows.npy")).astype(np.float64)
lg1 = np.log(pi1 / (1 - pi1))
rng = np.random.default_rng(1)
tr = np.where(~isH[gg])[0]; tr = np.sort(tr[rng.random(len(tr)) < 0.05])
def design(ix):
    X = np.empty((len(ix), 194), np.float64)
    X[:, :128] = Hm[ix]; X[:, 128:192] = Zm[ix]; X[:, 192] = lg1[ix]; X[:, 193] = 1
    return X
X = design(tr); yv = sc[tr].astype(float); sw = 1 / rate[tr]
mu = X[:, :193].mean(0); sd = X[:, :193].std(0) + 1e-6
X[:, :193] = (X[:, :193] - mu) / sd
w = np.zeros(194); w[192] = sd[192]; w[193] = mu[192]  # start at e2a model
t0 = time.time()
for it in range(25):
    p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    gr = X.T @ (sw * (yv - p)) - 1.0 * np.r_[w[:193], 0]
    Hs = (X * (sw * p * (1 - p))[:, None]).T @ X + np.diag(np.r_[np.ones(193), 0])
    st = np.linalg.solve(Hs, gr); w += st
    if np.abs(st).max() < 1e-5:
        break
print("irls", it, round(time.time() - t0, 1), flush=True)
del X
pi2 = np.zeros(n_rows)
for s in range(0, n_rows, 400000):
    ix = np.arange(s, min(n_rows, s + 400000)); Xc = design(ix); Xc[:, :193] = (Xc[:, :193] - mu) / sd
    pi2[ix] = 1 / (1 + np.exp(-np.clip(Xc @ w, -30, 30)))


def auc(s, y, swt):
    o = np.argsort(s); y = y[o]; swt = swt[o]
    c1 = np.cumsum(swt * y); W1 = c1[-1]; W0 = (swt * (1 - y)).sum()
    return float(((swt * (1 - y)) * (W1 - c1)).sum() / (W1 * W0))


hx = np.where(isH[gg])[0]
print("H AUC pi1 %.4f  pi2 %.4f" % (auc(pi1[hx], sc[hx].astype(float), 1 / rate[hx]), auc(pi2[hx], sc[hx].astype(float), 1 / rate[hx])), flush=True)
np.save(os.path.join(OUT, "pi2_rows.npy"), pi2.astype(np.float32))
# Grams for |y|*pi2 (all rows) and |y|*pi2^2-normalised variant (sharper)
D = 193
G = np.zeros((4, 2, 2, D, D)); g = np.zeros((4, 2, 2, D)); cnt = np.zeros((4, 2, 2))
cl = np.asarray(meta["cls"][:n_rows]).astype(int)
for s in range(0, n_rows, 200000):
    e = min(n_rows, s + 200000)
    keep = ~isH[gg[s:e]]
    if not keep.any():
        continue
    ix = np.arange(s, e)[keep]
    Xc = np.empty((len(ix), D)); Xc[:, 0] = 1; Xc[:, 1:129] = Hm[s:e][keep]; Xc[:, 129:] = Zm[s:e][keep]
    y = np.clip(np.asarray(meta["y"][s:e])[keep].astype(np.float64), -2, 2); inv = 1 / rate[ix]; p2 = pi2[ix]
    for c in range(4):
        rc = cl[ix] == c
        if not rc.any():
            continue
        for t in range(2):
            a = np.abs(y[rc, t])
            for k, mult in enumerate([p2[rc], p2[rc] ** 2]):
                wv = a * mult * inv[rc]
                Xw = Xc[rc] * wv[:, None]
                G[c, t, k] += Xw.T @ Xc[rc]; g[c, t, k] += Xw.T @ y[rc, t]; cnt[c, t, k] += wv.sum()
np.savez(os.path.join(OUT, "e2e_grams.npz"), G=G, g=g, cnt=cnt)
print("grams done", round(time.time() - t0, 1), flush=True)
