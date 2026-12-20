"""LOSS E2a (diagnostic): causal mask-propensity model pi(x)=P(is_scored | causal features) for every row of the
headrefit row store (valid, scored rows + 10% unscored sample). Logistic IRLS fitted on R rows only (sample-corrected),
AUC reported on H rows. Output: pi_rows.npy aligned with feat/<tag>_valid_rows_meta.npy.
Also writes per-sequence full-row propensity sums (for the 'what fraction of train-like rows look scored' check)."""
import os, sys, json, random, time
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, r"D:\wnn_connectome_starterpack")
from utils import FEATURE_COLUMNS  # noqa
OUT = os.path.dirname(os.path.abspath(__file__))
FEAT = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\headrefit\feat"
tag = "ckbest"
meta = np.load(os.path.join(FEAT, f"{tag}_valid_rows_meta.npy"), mmap_mode="r")
n_rows = json.load(open(os.path.join(FEAT, f"{tag}_valid_meta.json")))["n_rows"]
g_all = np.asarray(meta["g"][:n_rows]).astype(np.int64)
st_all = np.asarray(meta["step"][:n_rows]).astype(np.int64)
cls_all = np.asarray(meta["cls"][:n_rows]).astype(np.int64)
pf = pq.ParquetFile(r"D:\wnn_connectome_starterpack\datasets\valid.parquet")
NG = pf.num_row_groups
cols_idx = list(range(0, 22)) + [48] + list(range(52, 74)) + list(range(104, 112))
cols = [FEATURE_COLUMNS[j] for j in cols_idx]
T = 20000
order = np.argsort(g_all, kind="stable")
bounds = np.searchsorted(g_all[order], np.arange(NG + 1))
NF = 27
F_rows = np.zeros((n_rows, NF), np.float32)


def feats(x, U):
    p0 = x[:, 0:22]; tv = x[:, 22]; p1 = x[:, 23:45]; a = x[:, 45:53]
    upd = np.r_[True, (p0[1:] != p0[:-1]).any(1)]
    P1 = np.r_[False, (p1[1:] != p1[:-1]).any(1)]
    vals, cnt = np.unique(tv[:99], return_counts=True); dv0 = vals[cnt.argmax()]
    T0 = tv != dv0
    f = []
    c = np.cumsum(upd)
    for W in [10, 100, 1000]:
        f.append((c - np.r_[np.zeros(W), c[:-W]]) / W)
    ct = np.cumsum(T0); f.append((ct - np.r_[np.zeros(100), ct[:-100]]) / 100)
    cp = np.cumsum(P1); f.append((cp - np.r_[np.zeros(100), cp[:-100]]) / 100)
    f.append(c / (np.arange(T) + 1))
    J = a[:, 6] < -5.19
    idx = np.arange(T)
    last = np.maximum.accumulate(np.where(J | (idx == 0), idx, 0)); tsl = np.log1p(idx - last)
    a3 = a[:, 3].astype(np.float64)
    a3cm = np.cumsum(a3) / (idx + 1)
    from scipy.signal import lfilter
    a3e = lfilter([0.01], [1, -0.99], a3, zi=[0.99 * a3[0]])[0]
    F = np.column_stack(f + [tsl, J, T0, P1, a[:, 5] < -5.19, a[:, 7] < -5.19, a, a3 - a3cm, a3 - a3e, a3e] +
                        [np.full(T, U == k) for k in range(4)])
    return F  # 6 + 6 + 8 + 3 + 4 = 27


t0 = time.time()
for gi in range(NG):
    rows = order[bounds[gi]:bounds[gi + 1]]
    if len(rows) == 0:
        continue
    t = pf.read_row_group(gi, columns=cols)
    x = np.column_stack([t[c].to_numpy() for c in cols]).astype(np.float32)
    F = feats(x, cls_all[rows[0]])
    F_rows[rows] = F[st_all[rows]]
    if gi % 200 == 0:
        print(gi, round(time.time() - t0, 1), flush=True)

H = sorted(random.Random(42).sample(range(NG), 256)); isH = np.zeros(NG, bool); isH[H] = True
scored = np.asarray(meta["scored"][:n_rows]).astype(bool); rate = np.asarray(meta["rate"][:n_rows]).astype(np.float64)
rowH = isH[g_all]
mu = F_rows[~rowH].astype(np.float64).mean(0); sd = F_rows[~rowH].astype(np.float64).std(0) + 1e-9
sd[-4:] = 1; mu[-4:] = 0


def design(ix):
    Z = (F_rows[ix].astype(np.float64) - mu) / sd
    return np.hstack([Z, np.ones((len(ix), 1))])


# fit on a 1/4 subsample of R rows; sample weights 1/rate restore population; IRLS
rng = np.random.default_rng(0)
trix = np.where(~rowH)[0]; trix = trix[rng.random(len(trix)) < 0.25]
X = design(trix); yv = scored[trix].astype(float); sw = 1.0 / rate[trix]
w = np.zeros(X.shape[1])
for it in range(30):
    p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
    g = X.T @ (sw * (yv - p)) - 1e-2 * w
    Hs = (X * (sw * p * (1 - p))[:, None]).T @ X + 1e-2 * np.eye(len(w))
    step = np.linalg.solve(Hs, g); w += step
    if np.abs(step).max() < 1e-6:
        break
del X
pi = np.zeros(n_rows, np.float32)
for s in range(0, n_rows, 500000):
    ix = np.arange(s, min(n_rows, s + 500000))
    pi[ix] = 1 / (1 + np.exp(-np.clip(design(ix) @ w, -30, 30)))


def auc(s, y, sw):
    o = np.argsort(s); y = y[o]; sw = sw[o]
    cw1 = np.cumsum(sw * y); W1 = cw1[-1]; W0 = (sw * (1 - y)).sum()
    return float(((sw * (1 - y)) * (W1 - cw1)).sum() / (W1 * W0))


hx = np.where(rowH)[0]
print("H-row AUC (population-weighted) %.4f" % auc(pi[hx], scored[hx].astype(float), 1 / rate[hx]))
print("R-row AUC %.4f" % auc(pi[trix], scored[trix].astype(float), 1 / rate[trix]))
# calibration on H
q = np.quantile(pi[hx], [0, .2, .4, .6, .8, 1])
for a, b in zip(q[:-1], q[1:]):
    sel = hx[(pi[hx] >= a) & (pi[hx] <= b)]
    print("  pi [%.3f,%.3f] actual %.4f" % (a, b, (scored[sel] / rate[sel]).sum() / (1 / rate[sel]).sum()))
np.save(os.path.join(OUT, "pi_rows.npy"), pi)
np.save(os.path.join(OUT, "pi_coef.npy"), np.r_[w, mu, sd])
print("done", round(time.time() - t0, 1))
