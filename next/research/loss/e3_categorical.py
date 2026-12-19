"""LOSS E3 (diagnostic probe, no NN training): does a categorical (joint tick-state softmax) readout with the
metric-optimal plug-in  p_t = sum_k pi_k E[|y|y|k] / sum_k pi_k E[|y| | k]  beat the weighted-LS readout on the SAME
frozen ckbest features [1,h,zd] and the SAME rows? Coarse class (0.657) only, fit on R scored rows (W2), score on H.
Softmax regression fitted by L-BFGS on a fixed subsample (a logistic probe, diagnostic only)."""
import os, sys, json, random, time
import numpy as np
from scipy.optimize import minimize
OUT = os.path.dirname(os.path.abspath(__file__))
FEAT = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\headrefit\feat"
tag = "ckbest"; CLS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
UNITS = np.array([0.12543, 0.24133, 0.46854, 0.65687]); u = UNITS[CLS]
n_rows = json.load(open(os.path.join(FEAT, f"{tag}_valid_meta.json")))["n_rows"]
meta = np.load(os.path.join(FEAT, f"{tag}_valid_rows_meta.npy"), mmap_mode="r")
Hm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_h.npy"), mmap_mode="r")
Zm = np.load(os.path.join(FEAT, f"{tag}_valid_rows_zd.npy"), mmap_mode="r")
NG = 1873
H = sorted(random.Random(42).sample(range(NG), 256)); isH = np.zeros(NG, bool); isH[H] = True
gg = np.asarray(meta["g"][:n_rows]).astype(int); sc = np.asarray(meta["scored"][:n_rows]).astype(bool)
cl = np.asarray(meta["cls"][:n_rows]).astype(int)
sel_tr = np.where(sc & (cl == CLS) & ~isH[gg])[0]
sel_te = np.where(sc & (cl == CLS) & isH[gg])[0]
rng = np.random.default_rng(0)
NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
if len(sel_tr) > NTR:
    sel_tr = np.sort(rng.choice(sel_tr, NTR, replace=False))
print("train rows", len(sel_tr), "test rows", len(sel_te), flush=True)


def load(ix):
    X = np.empty((len(ix), 193), np.float32); X[:, 0] = 1
    X[:, 1:129] = Hm[ix]; X[:, 129:] = Zm[ix]
    return X


t0 = time.time()
Xtr = load(sel_tr); Xte = load(sel_te)
mt_tr = np.asarray(meta[sel_tr]); mt_te = np.asarray(meta[sel_te])
print("loaded", round(time.time() - t0, 1), flush=True)
mu = Xtr[:, 1:].mean(0); sd = Xtr[:, 1:].std(0) + 1e-6
Xtr[:, 1:] = (Xtr[:, 1:] - mu) / sd; Xte[:, 1:] = (Xte[:, 1:] - mu) / sd
ytr = np.clip(mt_tr["y"].astype(np.float64), -2, 2); yte = np.clip(mt_te["y"].astype(np.float64), -2, 2)
ktr = np.round(ytr / u).astype(int); kte = np.round(yte / u).astype(int)
pairs, counts = np.unique(ktr, axis=0, return_counts=True)
o = np.argsort(-counts); K = 16
top = [tuple(p) for p in pairs[o[:K - 1]]]
lut = {p: i for i, p in enumerate(top)}


def cat(k):
    return np.array([lut.get(tuple(r), K - 1) for r in k])


ctr = cat(ktr); cte = cat(kte)
print("top states (k0,k1):share", [(top[i], round(counts[o[i]] / counts.sum(), 4)) for i in range(K - 1)], "other", round(1 - counts[o[:K - 1]].sum() / counts.sum(), 4))
a_k = np.zeros((K, 2)); b_k = np.zeros((K, 2)); m_k = np.zeros((K, 2))
for k in range(K):
    s = ctr == k
    a_k[k] = (np.abs(ytr[s]) * ytr[s]).mean(0); b_k[k] = np.abs(ytr[s]).mean(0); m_k[k] = ytr[s].mean(0)
Y1 = np.zeros((len(ctr), K), np.float32); Y1[np.arange(len(ctr)), ctr] = 1
Dm = Xtr.shape[1]
L2 = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-4


def f(wflat):
    W = wflat.reshape(Dm, K).astype(np.float32)
    Z = Xtr @ W; Z -= Z.max(1, keepdims=True)
    E = np.exp(Z); S = E.sum(1, keepdims=True); P = E / S
    ll = -(np.log(P[np.arange(len(ctr)), ctr] + 1e-12)).mean()
    G = Xtr.T @ (P - Y1) / len(ctr)
    reg = 0.5 * L2 * (W[1:] ** 2).sum()
    G[1:] += L2 * W[1:]
    return float(ll + reg), G.astype(np.float64).ravel()


r = minimize(f, np.zeros(Dm * K), jac=True, method="L-BFGS-B", options=dict(maxiter=300))
print("lbfgs", r.nit, r.fun, round(time.time() - t0, 1), flush=True)
W = r.x.reshape(Dm, K).astype(np.float32)


def probs(X):
    Z = X @ W; Z -= Z.max(1, keepdims=True); E = np.exp(Z); return E / E.sum(1, keepdims=True)


Pte = probs(Xte).astype(np.float64); Ptr = probs(Xtr).astype(np.float64)
plug_Q = (Pte @ a_k) / (Pte @ b_k)          # metric-optimal plug-in E_Q[y|x]
plug_E = Pte @ m_k                           # plain conditional mean
# weighted-LS readout on the same rows (W2 = |y| on scored rows), standardized ridge, same features
pred_ls = np.zeros_like(yte); pred_ls_tr = np.zeros_like(ytr)
for t in range(2):
    w = np.abs(ytr[:, t])
    Gm = np.zeros((Dm, Dm)); gv = np.zeros(Dm)
    for s0 in range(0, len(ytr), 100000):
        Xc = Xtr[s0:s0 + 100000].astype(np.float64); wc = w[s0:s0 + 100000]
        Gm += (Xc * wc[:, None]).T @ Xc; gv += (Xc * wc[:, None]).T @ ytr[s0:s0 + 100000, t]
    Pn = np.full(Dm, 1e-3 * w.sum()); Pn[0] = 0
    beta = np.linalg.solve(Gm + np.diag(Pn), gv); pred_ls[:, t] = Xte @ beta; pred_ls_tr[:, t] = Xtr @ beta
# stacked: wLS on [1, log-probs] (K-1) + plug-ins
pred_st = np.zeros_like(yte)
for t in range(2):
    Ftr = np.column_stack([np.ones(len(ytr)), np.log(Ptr[:, :-1] + 1e-9), (Ptr @ a_k[:, t]) / (Ptr @ b_k[:, t]), pred_ls_tr[:, t]])
    Fte = np.column_stack([np.ones(len(yte)), np.log(Pte[:, :-1] + 1e-9), plug_Q[:, t], pred_ls[:, t]])
    w = np.abs(ytr[:, t])
    beta = np.linalg.solve((Ftr * w[:, None]).T @ Ftr + 1e-6 * np.eye(Ftr.shape[1]), (Ftr * w[:, None]).T @ ytr[:, t])
    pred_st[:, t] = Fte @ beta
orig = mt_te["pred"].astype(np.float64)


def wpr(y, p, groups=None):
    out = []
    for t in range(2):
        w = np.abs(y[:, t]); pp = np.clip(p[:, t], -2, 2)
        ym = (w * y[:, t]).sum() / w.sum(); pm = (w * pp).sum() / w.sum()
        out.append((w * (y[:, t] - ym) * (pp - pm)).sum() / np.sqrt((w * (y[:, t] - ym) ** 2).sum() * (w * (pp - pm) ** 2).sum()))
    return np.mean(out), out


gte = mt_te["g"].astype(int)


def seqmom(p):
    ug = np.unique(gte); M = np.zeros((len(ug), 2, 6))
    for i, gi in enumerate(ug):
        s = gte == gi
        for t in range(2):
            y = yte[s, t]; w = np.abs(y); pp = np.clip(p[s, t], -2, 2)
            M[i, t] = [w.sum(), (w * y).sum(), (w * pp).sum(), (w * y * y).sum(), (w * pp * pp).sum(), (w * y * pp).sum()]
    return M


def wpm(M):
    W, Sy, Sp, Syy, Spp, Syp = [M[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W)); return r.mean(-1)


Mo = seqmom(orig); rngb = np.random.default_rng(0); n = len(Mo)
Cb = rngb.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)
res = {}
floor_preds = []
for fl in [0.1, 0.2, 0.5]:
    af = np.zeros((K, 2)); bf = np.zeros((K, 2))
    for k in range(K):
        s_ = ctr == k
        af[k] = ((np.abs(ytr[s_]) + fl) * ytr[s_]).mean(0); bf[k] = (np.abs(ytr[s_]) + fl).mean(0)
    floor_preds.append(("cat_plugin_floor%g" % fl, (Pte @ af) / (Pte @ bf)))
for nm, p in [("orig_head", orig), ("wLS_W2", pred_ls), ("cat_plugin_Q", plug_Q), ("cat_plugin_E", plug_E), ("stacked", pred_st)] + floor_preds:
    Mp = seqmom(p)
    d = wpm((Cb @ Mp.reshape(n, -1)).reshape(-1, 2, 6)) - wpm((Cb @ Mo.reshape(n, -1)).reshape(-1, 2, 6))
    v, per = wpr(yte, p)
    res[nm] = dict(wp=v, t0=per[0], t1=per[1], d_vs_orig=v - wpr(yte, orig)[0], lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5))
    print("class%d H %-13s WP=%.5f (t0 %.4f t1 %.4f) d_vs_orig=%+.5f [%+.4f,%+.4f]" % (CLS, nm, v, per[0], per[1], res[nm]["d_vs_orig"], res[nm]["lo"], res[nm]["hi"]), flush=True)
# direction AUC (sign of t0-t1 among rows where it is nonzero), weighted by |t0|+|t1|
dlt = yte[:, 0] - yte[:, 1]; nz = np.abs(dlt) > 1e-6
def wauc(s, lab, w):
    o_ = np.argsort(s); lab = lab[o_]; w = w[o_]
    c1 = np.cumsum(w * lab); W1 = c1[-1]; W0 = (w * (1 - lab)).sum()
    return float(((w * (1 - lab)) * (W1 - c1)).sum() / (W1 * W0))
for nm, p in [("orig_head", orig), ("wLS_W2", pred_ls), ("cat_plugin_Q", plug_Q)]:
    print("  direction AUC %-13s %.4f" % (nm, wauc((p[:, 0] - p[:, 1])[nz], (dlt[nz] > 0).astype(float), np.abs(dlt[nz]))))
json.dump(res, open(os.path.join(OUT, f"e3_cls{CLS}.json"), "w"), indent=1, default=float)
