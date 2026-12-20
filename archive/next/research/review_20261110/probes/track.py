"""Can the true spread S = -(t0+t1) (ticks) be TRACKED causally from the i0 price codes on coarse sequences?
Collect holds over N coarse valid sequences, then:
 1. transition table (S_prev_true, code) -> S_next: is it deterministic?
 2. causal trackers evaluated on held-out sequences, on scored rows.
CPU only, read-only."""
import sys, io, pickle, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
N = int(sys.argv[1]) if len(sys.argv) > 1 else 80
CLS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
vc = NL.valid_classes(); U = NL.UNITS[CLS]
seqs = np.flatnonzero(vc == CLS)[:N]
reader = NL.SeqReader(); MASK = np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")
t0 = time.time(); holds = []  # per seq: dict of arrays
gcodes = Counter()
for g in seqs:
    X, Y, _ = reader.read("valid", int(g)); X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float64)
    sc = np.asarray(MASK[g]).astype(bool); sc[:NL.WARMUP] = False
    P = np.round(X[:, 0:22], 3)
    mk = np.abs(X[:, NL.A6_COL_RAW] - np.float32(NL.MARKER_VALUE)) < np.float32(NL.MARKER_TOL)
    starts = np.flatnonzero(mk)
    if len(starts) < 5: continue
    lv = np.round(Y / U).astype(int)
    ev5 = np.abs(X[:, 109] + 5.19934) < 1e-3; ev7 = np.abs(X[:, 111] + 5.19934) < 1e-3
    rec = dict(g=int(g), start=starts[:-1], end=starts[1:],
               code=[P[i].tobytes() for i in starts[:-1]],
               pers=[P[e - 1].tobytes() if e - s > 1 else b"" for s, e in zip(starts[:-1], starts[1:])],
               e5=ev5[starts[:-1]], e7=ev7[starts[:-1]],
               t0=lv[starts[:-1], 0], t1=lv[starts[:-1], 1],
               nsc=np.array([int(sc[s:e].sum()) for s, e in zip(starts[:-1], starts[1:])]),
               wsc=np.array([float((np.abs(np.clip(Y[s:e], -2, 2)).sum(1) * sc[s:e]).sum()) for s, e in zip(starts[:-1], starts[1:])]))
    rec["S"] = -(rec["t0"] + rec["t1"])
    holds.append(rec); gcodes.update(rec["code"])
print(f"class {CLS}: {len(holds)} seqs, {sum(len(r['S']) for r in holds)} holds, read {time.time()-t0:.0f}s; distinct marker codes {len(gcodes)}")
cid = {k: i for i, (k, _) in enumerate(gcodes.most_common())}
tot = sum(gcodes.values()); print("marker code shares:", [f"K{cid[k]}:{c/tot:.3f}" for k, c in gcodes.most_common(10)])
pc = Counter(p for r in holds for p in r["pers"] if p); pid = {k: i for i, (k, _) in enumerate(pc.most_common())}
print("persistent (last-row) states:", [f"P{pid[k]}:{c/sum(pc.values()):.3f}" for k, c in pc.most_common(6)])
pickle.dump(dict(holds=holds, cid=cid, pid=pid), open(Path(__file__).parent / f"holds_c{CLS}.pkl", "wb"))
# 1. transition table
T = defaultdict(Counter); Tw = defaultdict(Counter)
for r in holds:
    S = r["S"]
    for k in range(1, len(S)):
        key = (int(S[k - 1]), cid[r["code"][k]])
        T[key][int(S[k])] += 1; Tw[key][int(S[k])] += r["nsc"][k]
n = sum(sum(c.values()) for c in T.values()); pur = sum(c.most_common(1)[0][1] for c in T.values()) / n
nw = sum(sum(c.values()) for c in Tw.values()); purw = sum(Tw[k][T[k].most_common(1)[0][0]] for k in T) / nw
print(f"\n1. S_next given (S_prev TRUE, code): purity {pur:.4f} over holds; {purw:.4f} weighted by scored rows  [{len(T)} keys]")
print("   biggest keys:  (S_prev, code) -> {S_next: holds}  | scored-row counts")
for key, c in sorted(T.items(), key=lambda kv: -sum(kv[1].values()))[:26]:
    print(f"   S{key[0]} K{key[1]:<2d} -> {dict(c.most_common(4))}  | scored {dict(Tw[key].most_common(4))}")
# S given code alone / code + persistent
for nm, keyf in (("code alone", lambda r, k: cid[r["code"][k]]), ("code + persistent state", lambda r, k: (cid[r["code"][k]], pid.get(r["pers"][k], -1)))):
    D = defaultdict(Counter); Dw = defaultdict(Counter)
    for r in holds:
        for k in range(len(r["S"])):
            D[keyf(r, k)][int(r["S"][k])] += 1; Dw[keyf(r, k)][int(r["S"][k])] += r["nsc"][k]
    n = sum(sum(c.values()) for c in D.values()); nw = sum(sum(c.values()) for c in Dw.values())
    print(f"   S given {nm}: purity {sum(c.most_common(1)[0][1] for c in D.values())/n:.4f} holds; {sum(Dw[k][D[k].most_common(1)[0][0]] for k in D)/nw:.4f} scored rows")
allS = Counter(); 
for r in holds:
    for s, w in zip(r["S"], r["nsc"]): allS[int(s)] += w
print("   scored-row distribution of S:", {k: round(v / sum(allS.values()), 3) for k, v in sorted(allS.items())})
