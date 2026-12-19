"""Volume-shift matching: at a quote move of s ticks the i0 volume ladder should shift by s levels.
Do the ambiguous events (widening 1->3 vs 1->2; 'narrowing' that leaves the spread at 2 vs ->1) differ in HOW the
22 i0 volume columns map from row t-1 to row t?  CPU, read-only, 80 coarse valid sequences (lead's holds_c3.pkl)."""
import sys, io, pickle, time
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
SP = Path(r"C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/a1a52c62-22af-4dbb-9e72-79c288834909/scratchpad")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
D = pickle.load(open(SP / "spread" / "holds_c3.pkl", "rb")); holds, cid = D["holds"], D["cid"]
NSEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 80
reader = NL.SeqReader()
TASKS = {"W1 widening K1 from S=1: ->3 vs ->2": (1, (1,), 3, 2), "W2 widening K2 from S=1: ->3 vs ->2": (1, (2,), 3, 2),
         "N0 narrowing K0 from S=2: stays 2 vs ->1": (2, (0,), 2, 1), "N3 narrowing K3 from S=2: stays 2 vs ->1": (2, (3,), 2, 1)}
acc = {t: dict(x=[], xp=[], y=[], g=[], w=[], xn=[]) for t in TASKS}
t0 = time.time()
for r in holds[:NSEQ]:
    X = np.asarray(reader.read("valid", r["g"])[0], np.float32)
    S = np.clip(r["S"], 0, 5); codes = np.array([cid[c] for c in r["code"]])
    for t, (sp, cs, pos, neg) in TASKS.items():
        k = np.flatnonzero((S[:-1] == sp) & np.isin(codes[1:], cs) & np.isin(S[1:], (pos, neg))) + 1
        if not len(k): continue
        s = r["start"][k]
        if neg in (1, 2) and len(k) > 4000:      # subsample the common class
            keep = (S[k] == pos) | (np.random.default_rng(r["g"]).random(len(k)) < 0.25); k = k[keep]; s = s[keep]
        a = acc[t]; a["x"].append(X[s]); a["xp"].append(X[s - 1]); a["xn"].append(X[np.minimum(s + 1, len(X) - 1)])
        a["y"].append((S[k] == pos).astype(int)); a["g"].append(np.full(len(k), r["g"])); a["w"].append(r["nsc"][k].astype(float))
print(f"read {NSEQ} seqs in {time.time()-t0:.0f}s")
names = NL.FEATURE_COLUMNS
def rankcorr(a, b):
    ra = np.argsort(np.argsort(a)); rb = np.argsort(np.argsort(b)); return np.corrcoef(ra, rb)[0, 1]
for t, a in acc.items():
    x = np.concatenate(a["x"]); xp = np.concatenate(a["xp"]); y = np.concatenate(a["y"]); w = np.concatenate(a["w"]); xn = np.concatenate(a["xn"])
    P, N = y == 1, y == 0
    print(f"\n=== {t}: events {len(y)} (pos {P.sum()}, neg {N.sum()}); scored rows that follow: pos {w[P].sum():.0f} neg {w[N].sum():.0f}")
    ch = np.abs(x - xp) > 1e-6
    d = ch[P].mean(0) - ch[N].mean(0); o = np.argsort(-np.abs(d))[:12]
    print("   P(column changed at the event row) pos vs neg, biggest gaps:", [f"{names[j]}:{ch[P,j].mean():.2f}/{ch[N,j].mean():.2f}" for j in o])
    nch = ch[:, 22:44].sum(1); print(f"   number of i0 volume columns changed: pos mean {nch[P].mean():.2f} neg {nch[N].mean():.2f}; share with >=11 changed pos {np.mean(nch[P]>=11):.3f} neg {np.mean(nch[N]>=11):.3f}")
    # shift map among i0 volume columns (22..43): for each destination j, best source i by rank correlation, on NEG events (the normal move)
    V, Vp = x[:, 22:44], xp[:, 22:44]
    def best_map(sel):
        out = []
        for j in range(22):
            cs = [rankcorr(Vp[sel, i], V[sel, j]) if np.std(Vp[sel, i]) > 0 and np.std(V[sel, j]) > 0 else 0 for i in range(22)]
            i = int(np.argmax(cs)); out.append((i, cs[i], cs[j]))
        return out
    idxN = np.flatnonzero(N); idxN = idxN[:20000]
    mN = best_map(idxN); mP = best_map(np.flatnonzero(P)) if P.sum() >= 80 else None
    print("   NEG events: dest v_j <- best source v_i (rank corr; corr with own previous value):")
    print("     ", [f"v{j}<-v{i}({c:.2f};{c0:.2f})" for j, (i, c, c0) in enumerate(mN)])
    if mP:
        print("   POS events:")
        print("     ", [f"v{j}<-v{i}({c:.2f};{c0:.2f})" for j, (i, c, c0) in enumerate(mP)])
        diff = [j for j in range(22) if mN[j][0] != mP[j][0] and max(mN[j][1], mP[j][1]) > 0.8]
        print("   destinations whose best source differs with a strong match:", [f"v{j}: neg v{mN[j][0]} ({mN[j][1]:.2f}) / pos v{mP[j][0]} ({mP[j][1]:.2f})" for j in diff])
    np.savez_compressed(SP / "p2" / "ml" / f"shift_{t[:2]}.npz", x=x, xp=xp, xn=xn, y=y, w=w, g=np.concatenate(a["g"]))
