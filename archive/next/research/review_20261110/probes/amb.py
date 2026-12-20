"""Are the AMBIGUOUS spread transitions resolvable from the feature rows at the event? (LightGBM, seq-grouped CV, CPU)"""
import sys, io, pickle, time
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(r"D:\wnn_connectome_starterpack\next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
import lightgbm as lgb
def roc_auc_score(y, p, sample_weight=None):
    y = np.asarray(y); p = np.asarray(p); w = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
    o = np.argsort(p, kind="mergesort"); y, p, w = y[o], p[o], w[o]
    # weighted rank-sum with tie handling via grouping
    wp, wn = w * (y == 1), w * (y == 0)
    cn = np.cumsum(wn); uniq, first = np.unique(p, return_index=True); last = np.r_[first[1:], len(p)] - 1
    below = np.r_[0.0, cn[last[:-1]]]; inside = cn[last] - below
    grp = np.searchsorted(uniq, p)
    return float((wp * (below[grp] + 0.5 * inside[grp])).sum() / (wp.sum() * wn.sum()))
D = pickle.load(open(Path(__file__).parent / "holds_c3.pkl", "rb")); holds, cid = D["holds"], D["cid"]
reader = NL.SeqReader()
TASKS = {"T1 narrowing code from S=2: stays 2 (vs ->1)": (2, (0, 3), 2, 1),
         "T2 widening code from S=1: ->3 (vs ->2)": (1, (1, 2), 3, 2),
         "T3 widening code from S=2: ->3 (vs stays 2)": (2, (1, 2), 3, 2),
         "T4 rare code K4/K5 from S=1: ->2 (vs stays 1)": (1, (4, 5), 2, 1)}
rows = {t: [] for t in TASKS}
t0 = time.time()
for r in holds:
    X = np.asarray(reader.read("valid", r["g"])[0], np.float32)
    S = r["S"]; codes = np.array([cid[c] for c in r["code"]])
    for t, (sp, cs, pos, neg) in TASKS.items():
        k = np.flatnonzero((S[:-1] == sp) & np.isin(codes[1:], cs) & np.isin(S[1:], (pos, neg))) + 1
        if not len(k): continue
        s = r["start"][k]
        prevlen = (r["end"][k - 1] - r["start"][k - 1]).astype(np.float32)
        feats = np.concatenate([X[s], X[s - 1], X[s] - X[s - 1], X[s - 2], prevlen[:, None]], 1)
        rows[t].append((feats, (S[k] == pos).astype(int), np.full(len(k), r["g"]), r["nsc"][k].astype(float), (r["end"][k] - r["start"][k]).astype(float)))
print(f"collected in {time.time()-t0:.0f}s")
for t, parts in rows.items():
    F = np.concatenate([p[0] for p in parts]); y = np.concatenate([p[1] for p in parts]); g = np.concatenate([p[2] for p in parts])
    w = np.concatenate([p[3] for p in parts]); ln = np.concatenate([p[4] for p in parts])
    ug = np.unique(g); rng = np.random.default_rng(0); rng.shuffle(ug); fold = {gg: i % 4 for i, gg in enumerate(ug)}; f = np.array([fold[x] for x in g])
    pred = np.zeros(len(y))
    for i in range(4):
        tr, te = f != i, f == i
        m = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=31, bagging_fraction=0.8, bagging_freq=1, feature_fraction=0.5, verbose=-1, num_threads=4), lgb.Dataset(F[tr], y[tr]), 300)
        pred[te] = m.predict(F[te])
    sel = w > 0
    acc = ((pred > 0.5) == y).mean(); accw = (((pred > 0.5) == y) * w).sum() / w.sum()
    imp = m.feature_importance('gain'); top = np.argsort(-imp)[:8]
    def nm(j):
        if j == 448: return "prevlen"
        return ["x", "xprev", "dx", "xprev2"][j // 112] + str(j % 112)
    print(f"\n{t}: n={len(y)} pos={y.mean():.4f} | pos share by scored rows {(y*w).sum()/w.sum():.3f} | mean hold len pos {ln[y==1].mean():.1f} neg {ln[y==0].mean():.1f}")
    print(f"   CV AUC {roc_auc_score(y, pred):.4f} | AUC weighted by scored rows {roc_auc_score(y[sel], pred[sel], sample_weight=w[sel]):.4f} | acc {acc:.4f} (base {max(y.mean(),1-y.mean()):.4f}) | scored-weighted acc {accw:.4f} (base {max((y*w).sum(),((1-y)*w).sum())/w.sum():.4f})")
    print("   top features:", [nm(j) for j in top])
