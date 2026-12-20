"""Code vectors and a turbulent stretch row by row."""
import sys, io
from collections import Counter
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
np.set_printoptions(linewidth=250, precision=2, suppress=True)
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
U = NL.UNITS[3]; reader = NL.SeqReader()
MASK = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
g = 5
X, Y, _ = reader.read("valid", g); X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float64); sc = np.asarray(MASK[g]).astype(bool)
P = np.round(X[:, 0:22], 4); keys = [P[i].tobytes() for i in range(len(P))]
cnt = Counter(keys); ids = {k: i for i, (k, _) in enumerate(cnt.most_common())}
print("code vectors (22 i0 price columns), seq 5:")
for k, c in cnt.most_common():
    print(f" c{ids[k]} n={c:5d}:", np.frombuffer(k, np.float32))
mk = np.abs(X[:, NL.A6_COL_RAW] - np.float32(NL.MARKER_VALUE)) < np.float32(NL.MARKER_TOL)
lv = np.round(Y / U).astype(int)
print("\ncolumn groups guess: print raw cols 0..43 (prices 0:22, volumes 22:44) and a-block 104:112 for rows 1340..1420")
print("row mk code  t0 t1 S sc | a-block(104..111) | vol cols 22..43")
for r in range(1338, 1412):
    print(f"{r} {'M' if mk[r] else ' '} c{ids[keys[r]]} {lv[r,0]:3d} {lv[r,1]:3d} S{-(lv[r,0]+lv[r,1])} {'*' if sc[r] else ' '} |", X[r, 104:112], "|", X[r, 22:44])
