"""SKEPTIC_LOSS S1 (diagnostic, no training): per-sequence weighted moment matrices of z=[1,p0,p1,y_t]
from the cached prediction files (all 1873 valid seqs), split by scored/unscored rows and by weight type
(|clip y| and 1).  Independent of the loss researcher's row store / Gram files."""
import sys, os, numpy as np, time
NX = r"D:\wnn_connectome_starterpack\next"
OUT = os.path.dirname(os.path.abspath(__file__))
tag = sys.argv[1]
Y = np.load(os.path.join(NX, "cache", "y.npy"), mmap_mode="r")
MK = np.load(os.path.join(NX, "cache", "mask.npy"), mmap_mode="r")
P = np.load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(NX, "cache", f"{tag}.npy"), mmap_mode="r")
NG = Y.shape[0]
M = np.zeros((NG, 2, 2, 2, 4, 4))  # g, target, rowtype(0 scored,1 unscored), wtype(0 |y|, 1 one)
t0 = time.time()
for g in range(NG):
    y = np.clip(np.asarray(Y[g, 99:], np.float64), -2, 2)
    p = np.asarray(P[g, 99:], np.float64)
    s = np.asarray(MK[g, 99:])
    for t in range(2):
        Z = np.column_stack([np.ones(len(y)), p[:, 0], p[:, 1], y[:, t]])
        a = np.abs(y[:, t])
        for rt, rm in enumerate([s, ~s]):
            Zr = Z[rm]
            M[g, t, rt, 0] = (Zr * a[rm][:, None]).T @ Zr
            M[g, t, rt, 1] = Zr.T @ Zr
    if g % 300 == 0:
        print(g, round(time.time() - t0, 1), flush=True)
np.save(os.path.join(OUT, f"s1_M_{tag}.npy"), M)
print("done", time.time() - t0)
