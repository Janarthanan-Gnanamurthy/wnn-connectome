"""LOSS E4 (diagnostic linear probe, no NN training): is there causal SEQUENCE-LEVEL / slow information in the raw
inputs that ckbest does not use?  Fit y_t ~ [1, p0, p1, class one-hot, slow causal summaries of x] (|y| weights,
scored rows, per target) on R; score H.  Slow summaries at row t: EMA_0.001(x), EMA_0.0002(x) minus EMA_0.01(x)
(so they are slow-vs-medium contrasts), expanding mean of |dx|>0 (update rates), expanding mean of x.
Gain over [1,p0,p1,cls] = level/slow info a loss or aux target could teach (upper-boundish for a linear readout)."""
import os, sys, json, random, time
import numpy as np, pyarrow.parquet as pq
from scipy.signal import lfilter
sys.path.insert(0, r"D:\wnn_connectome_starterpack")
from utils import FEATURE_COLUMNS  # noqa
OUT = os.path.dirname(os.path.abspath(__file__))
NEXT = r"D:\wnn_connectome_starterpack\next"
P = np.load(rf"{NEXT}\cache\ckbest.npy", mmap_mode="r"); Y = np.load(rf"{NEXT}\cache\y.npy", mmap_mode="r")
M = np.load(rf"{NEXT}\cache\mask.npy", mmap_mode="r")
cls = np.load(rf"{NEXT}\folds\valid_unit_class.npy")
pf = pq.ParquetFile(r"D:\wnn_connectome_starterpack\datasets\valid.parquet")
N, T = M.shape
H = sorted(random.Random(42).sample(range(N), 256))


def cema(x, a):
    return lfilter([a], [1.0, -(1 - a)], x, axis=0, zi=(1 - a) * x[0:1])[0]


def slow_feats(x):
    e1 = cema(x, 0.01); e2 = cema(x, 0.001); e3 = cema(x, 0.0002)
    cm = np.cumsum(x, 0) / np.arange(1, T + 1)[:, None]
    ch = np.vstack([np.zeros((1, x.shape[1])), (x[1:] != x[:-1])]).astype(np.float64)
    cr = np.cumsum(ch, 0) / np.arange(1, T + 1)[:, None]
    grp_rate = np.column_stack([cr[:, 0:22].mean(1), cr[:, 22:44].mean(1), cr[:, 44:52].mean(1), cr[:, 52:74].mean(1), cr[:, 74:96].mean(1), cr[:, 96:104].mean(1)])
    return np.column_stack([e2 - e1, e3 - e1, cm - e1, grp_rate, cema(np.abs(x[:, 104:112] - e1[:, 104:112]), 0.001)])


NB = 3 + 4  # [1, p0, p1, onehot4]
t0 = time.time()
Dm = None
for i in range(N):
    t = pf.read_row_group(i, columns=list(FEATURE_COLUMNS))
    x = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64)
    m = np.asarray(M[i]).astype(bool)
    S = slow_feats(x)[m]
    p = np.asarray(P[i], np.float64)[m]; y = np.clip(np.asarray(Y[i], np.float64)[m], -2, 2)
    oh = np.zeros((m.sum(), 4)); oh[:, cls[i]] = 1
    V = np.column_stack([np.ones(m.sum()), p, oh, S])
    if Dm is None:
        Dm = V.shape[1]
        A = np.zeros((N, 2, Dm, Dm), np.float64) if False else None
        GR = np.zeros((5, 2, Dm, Dm)); gR = np.zeros((5, 2, Dm)); sR = np.zeros((5, 2))  # R split into 5 folds for lambda CV
        AH = np.zeros((256, 2, Dm, Dm)); bH = np.zeros((256, 2, Dm)); sH = np.zeros((256, 2))
        Rfold = {}
        rr = np.random.default_rng(0); HS = set(H); Rl = [j for j in range(N) if j not in HS]; rr.shuffle(Rl)
        for k, j in enumerate(Rl):
            Rfold[j] = k % 5
        # per-R-seq moments needed for CV evaluation: store compact per-fold grams only (eval by fold-level moments)
    for tt in range(2):
        w = np.abs(y[:, tt])
        Gm = (V * w[:, None]).T @ V; gv = (V * w[:, None]).T @ y[:, tt]
        if i in Rfold:
            GR[Rfold[i], tt] += Gm; gR[Rfold[i], tt] += gv; sR[Rfold[i], tt] += (w * y[:, tt] ** 2).sum()
        else:
            h = H.index(i); AH[h, tt] = Gm; bH[h, tt] = gv; sH[h, tt] = (w * y[:, tt] ** 2).sum()
    if i % 200 == 0:
        print(i, round(time.time() - t0, 1), flush=True)
np.savez(os.path.join(OUT, "e4_grams.npz"), GR=GR, gR=gR, sR=sR, AH=AH, bH=bH, sH=sH)
print("done grams", time.time() - t0, "Dm", Dm)
