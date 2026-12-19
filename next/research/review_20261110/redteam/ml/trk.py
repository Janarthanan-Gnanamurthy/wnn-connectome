"""Free-running causal spread tracker (HMM forward filter over the i0 quote-move codes) on coarse valid sequences.
Question: the lead showed that the ORACLE transition (true previous spread + code) is deterministic for 88 % of scored rows.
What does a FREE-RUNNING filter reach, and is its belief worth anything on top of the model's predictions?
Inputs: lead's holds_c3.pkl (80 coarse valid seqs), next/cache y/mask, all-valid scored predictions of the LB-best pretrain.
CPU only, read-only."""
import sys, io, pickle, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
SP = Path(r"C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/a1a52c62-22af-4dbb-9e72-79c288834909/scratchpad")
NEXT = Path(r"D:\wnn_connectome_starterpack\next")
U = 0.65687
D = pickle.load(open(SP / "spread" / "holds_c3.pkl", "rb")); holds, cid, pid = D["holds"], D["cid"], D["pid"]
print(f"{len(holds)} coarse seqs, {sum(len(r['S']) for r in holds)} holds; distinct codes {len(cid)}, persistent states {len(pid)}")
NS = 6
def clipS(s): return np.clip(s, 0, NS - 1)
KC = 40
for r in holds:
    r["c"] = np.array([min(cid[c], KC) for c in r["code"]])
    r["p"] = np.array([min(pid.get(p, 30), 30) for p in r["pers"]])
    r["s"] = clipS(r["S"])
# 0. descriptive: transition table weighted by scored rows
T = defaultdict(Counter); Tw = defaultdict(Counter)
for r in holds:
    for k in range(1, len(r["s"])):
        key = (int(r["s"][k - 1]), int(r["c"][k])); T[key][int(r["s"][k])] += 1; Tw[key][int(r["s"][k])] += int(r["nsc"][k])
print("\n0. (S_prev true, code) -> S_next: holds | scored rows   (top keys by scored rows)")
for key, c in sorted(Tw.items(), key=lambda kv: -sum(kv[1].values()))[:22]:
    print(f"   S{key[0]} K{key[1]:<2d} -> holds {dict(T[key].most_common(4))} | scored {dict(c.most_common(4))}")
allw = Counter()
for r in holds:
    for s, w in zip(r["s"], r["nsc"]): allw[int(s)] += int(w)
tot = sum(allw.values()); print("   scored-row distribution of S:", {k: round(v / tot, 4) for k, v in sorted(allw.items())})

def auc(y, p, w):
    y = np.asarray(y); p = np.asarray(p, float); w = np.asarray(w, float)
    o = np.argsort(p, kind="mergesort"); y, p, w = y[o], p[o], w[o]
    wp, wn = w * (y == 1), w * (y == 0); cn = np.cumsum(wn)
    uniq, first = np.unique(p, return_index=True); last = np.r_[first[1:], len(p)] - 1
    below = np.r_[0.0, cn[last[:-1]]]; inside = cn[last] - below; grp = np.searchsorted(uniq, p)
    return float((wp * (below[grp] + 0.5 * inside[grp])).sum() / (wp.sum() * wn.sum()))

def run(keyname, keyf, nkey):
    """2-fold cross-fit over sequences; returns per-seq list of belief arrays (n_holds, NS)"""
    out = [None] * len(holds)
    for f in (0, 1):
        tr = [r for i, r in enumerate(holds) if i % 2 != f]
        J = np.full((NS, nkey, NS), 1e-6); N0 = np.full(NS, 1e-3); M = np.full((nkey, NS), 1e-3)
        for r in tr:
            kk = keyf(r); s = r["s"]
            np.add.at(J, (s[:-1], kk[1:], s[1:]), 1.0); np.add.at(M, (kk, s), 1.0); N0[s[0]] += 1
        Pj = J / J.sum((1, 2), keepdims=True)          # P(code, s' | s)
        Pm = M / M.sum(1, keepdims=True)               # P(s | code) fallback
        for i, r in enumerate(holds):
            if i % 2 != f: continue
            kk = keyf(r); B = np.zeros((len(kk), NS)); b = Pm[kk[0]].copy()
            B[0] = b
            for k in range(1, len(kk)):
                nb = b @ Pj[:, kk[k], :]
                tot = nb.sum()
                b = nb / tot if tot > 1e-12 else Pm[kk[k]].copy()
                B[k] = b
            out[i] = B
    # metrics on scored rows
    S = np.concatenate([r["s"] for r in holds]); W = np.concatenate([r["nsc"] for r in holds]).astype(float)
    B = np.concatenate(out); am = B.argmax(1)
    acc = ((am == S) * W).sum() / W.sum(); base = max(allw.values()) / tot
    sel = (S >= 1) & (S <= 2) & (W > 0)
    a12 = auc((S[sel] == 2).astype(int), B[sel, 2] / (B[sel, 1] + B[sel, 2] + 1e-12), W[sel])
    sel2 = W > 0
    a2p = auc((S[sel2] >= 2).astype(int), B[sel2, 2:].sum(1), W[sel2])
    # unscored-row weighting for contrast: weight = hold length - nsc
    L = np.concatenate([r["end"] - r["start"] for r in holds]).astype(float) - W
    accu = ((am == S) * L).sum() / L.sum(); a2u = auc((S >= 2).astype(int), B[:, 2:].sum(1), L)
    conf = np.zeros((3, 3))
    for t, p_, w in zip(np.clip(S, 1, 3), np.clip(am, 1, 3), W): conf[t - 1, p_ - 1] += w
    print(f"\n{keyname}: scored-row accuracy {acc:.4f} (base rate {base:.4f}) | AUC S=2 vs S=1 {a12:.4f} | AUC S>=2 {a2p:.4f} || unscored rows: acc {accu:.4f} AUC {a2u:.4f}")
    print("   scored-row confusion (rows true S=1,2,3+; cols predicted 1,2,3+), shares:", np.round(conf / conf.sum(), 4).tolist())
    return out

b_code = run("A. filter on the marker-row code", lambda r: r["c"], KC + 1)
b_cp = run("B. filter on (marker code, persistent state)", lambda r: r["c"] * 31 + r["p"], (KC + 1) * 31)
b_cpe = run("C. filter on (code, persistent state, a5/a7 flags)", lambda r: (r["c"] * 31 + r["p"]) * 4 + r["e5"].astype(int) * 2 + r["e7"].astype(int), (KC + 1) * 31 * 4)
# oracle-prev reference
S = np.concatenate([r["s"][1:] for r in holds]); Sp = np.concatenate([r["s"][:-1] for r in holds]); C = np.concatenate([r["c"][1:] for r in holds]); W = np.concatenate([r["nsc"][1:] for r in holds]).astype(float)
best = {k: c.most_common(1)[0][0] for k, c in T.items()}
pred = np.array([best[(int(a), int(b))] for a, b in zip(Sp, C)])
print(f"\nOracle reference (true previous spread + code, in-sample majority): scored-row accuracy {((pred == S) * W).sum() / W.sum():.4f}")
pickle.dump(dict(b_code=b_code, b_cp=b_cp, b_cpe=b_cpe), open(SP / "p2" / "ml" / "trk_beliefs.pkl", "wb"))
