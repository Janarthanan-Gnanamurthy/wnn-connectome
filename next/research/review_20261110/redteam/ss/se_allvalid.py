"""stats_skeptic: paired-bootstrap SE of model deltas on all 1,873 valid sequences (pretrain moments),
iid-sequence vs chain-cluster bootstrap, H-subset vs all-valid scaling, 5-fold structure. CPU, tiny."""
import json, glob, os, random
import numpy as np
R = r"D:\wnn_connectome_starterpack\next"
AV = os.path.join(R, "runs", "allvalid_20261110")
F = json.load(open(os.path.join(R, "folds", "folds_K5_chain2026.json")))
cls = np.array(F["unit_class"]); fold = np.array(F["fold"]); n = F["n"]
print("method:", F["method"])
# union-find chains
par = list(range(n))
def find(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
for a, b in F["links"]:
    ra, rb = find(a), find(b)
    if ra != rb: par[ra] = rb
root = np.array([find(i) for i in range(n)])
_, cid = np.unique(root, return_inverse=True)
nc = cid.max() + 1
sz = np.bincount(cid)
print("sequences", n, "clusters", nc, "singletons", int((sz == 1).sum()), "max cluster", int(sz.max()),
      "seqs in clusters>1", int(sz[sz > 1].sum()), "mean size of multi", round(float(sz[sz > 1].mean()), 2))
print("fold sizes", np.bincount(fold), "class share", np.round(np.bincount(cls) / n, 3))
# chains split across folds?
split = sum(len(set(fold[cid == c])) > 1 for c in range(nc))
print("clusters split across folds:", split)
H = sorted(random.Random(42).sample(range(1873), 256)); H = np.array(H)

tags = sorted(os.path.basename(p)[:-12] for p in glob.glob(os.path.join(AV, "*_moments.npy")))
M = {t: np.load(os.path.join(AV, t + "_moments.npy")) for t in tags}

def wp(Ms):
    W, Sy, Sp, Syy, Spp, Syp = [Ms[..., j] for j in range(6)]
    r = (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))
    return r.mean(-1)

rng = np.random.default_rng(1)
B = 2000
def counts_iid(idx):
    m = len(idx)
    return rng.multinomial(m, np.full(m, 1.0 / m), size=B).astype(float)
def counts_cluster(idx):
    c = cid[idx]; u, inv = np.unique(c, return_inverse=True)
    k = len(u)
    Cc = rng.multinomial(k, np.full(k, 1.0 / k), size=B).astype(float)
    return Cc[:, inv]
def se(a, b, idx, C):
    A = (C @ M[a][idx].reshape(len(idx), -1)).reshape(B, 2, 6)
    Bm = (C @ M[b][idx].reshape(len(idx), -1)).reshape(B, 2, 6)
    d = wp(A) - wp(Bm)
    full = float(wp(M[a][idx].sum(0)) - wp(M[b][idx].sum(0)))
    return full, float(d.std()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

ALL = np.arange(n); NF = np.flatnonzero(cls != 0)
HNF = H[cls[H] != 0]
ref = "L3H320_big2"
C_all_i, C_all_c = counts_iid(ALL), counts_cluster(ALL)
C_nf_i, C_nf_c = counts_iid(NF), counts_cluster(NF)
C_h_i, C_hnf_i = counts_iid(H), counts_iid(HNF)
print("\nweight shares: NF weight share all-valid",
      round(float(M[ref][NF][:, :, 0].sum() / M[ref][:, :, 0].sum()), 3), " n NF", len(NF), " n HNF", len(HNF))
print("\n%-22s | ALL d  se_iid se_clu | NF d   se_iid se_clu | H-all se  H-NF se | ratio NF H/all" % "tag vs " + ref)
rows = []
for t in tags:
    if t == ref: continue
    a = se(t, ref, ALL, C_all_i); ac = se(t, ref, ALL, C_all_c)
    b = se(t, ref, NF, C_nf_i); bc = se(t, ref, NF, C_nf_c)
    h = se(t, ref, H, C_h_i); hn = se(t, ref, HNF, C_hnf_i)
    rows.append((t, a[1], ac[1], b[1], bc[1], h[1], hn[1]))
    print("%-22s | %+.4f %.5f %.5f | %+.4f %.5f %.5f | %.5f %.5f | %.2f" % (
        t, a[0], a[1], ac[1], b[0], b[1], bc[1], h[1], hn[1], hn[1] / b[1]))
r = np.array([x[1:] for x in rows])
print("\nmedians: ALL se_iid %.5f se_clu %.5f | NF se_iid %.5f se_clu %.5f | H all %.5f | H NF %.5f" % tuple(np.median(r, 0)))
big = [i for i, x in enumerate(rows) if x[0] in ("HS2_twospeed", "L3H352_lab_b128", "L4H256_big2", "L3H320_TD97", "L3H384_resscale1", "HS1_twospeed", "L3H320_TDMIX")]
print("big-model cluster (7 tags): ALL se_iid %.5f se_clu %.5f | NF se_iid %.5f se_clu %.5f | H all %.5f | H NF %.5f" % tuple(np.median(r[big], 0)))
print("cluster/iid inflation: ALL %.2f NF %.2f ; sqrt(n) check: H-NF/all-NF median ratio %.2f (sqrt(%d/%d)=%.2f), H-all/all ratio %.2f (sqrt(1873/256)=%.2f)" % (
    np.median(r[:, 1] / r[:, 0]), np.median(r[:, 3] / r[:, 2]), np.median(r[:, 5] / r[:, 2]), len(NF), len(HNF),
    np.sqrt(len(NF) / len(HNF)), np.median(r[:, 4] / r[:, 0]), np.sqrt(1873 / 256)))
# absolute score SE (single model) for reference
C = C_all_i
A = (C @ M[ref].reshape(n, -1)).reshape(B, 2, 6)
print("absolute WP of ref on all-valid: %.4f  bootstrap sd %.4f ; NF %.4f" % (float(wp(M[ref].sum(0))), float(wp(A).std()), float(wp(M[ref][NF].sum(0)))))
# per-fold spread of a delta (how different folds are): TD97 vs ref and HS2 vs ref by fold
for t in ("HS2_twospeed", "L3H320_TD97", "L4H256_big2"):
    ds = []
    for k in range(5):
        ix = np.flatnonzero((fold == k) & (cls != 0))
        ds.append(float(wp(M[t][ix].sum(0)) - wp(M[ref][ix].sum(0))))
    print("per-fold NF delta", t, " ".join("%+.4f" % d for d in ds), " sd %.4f" % np.std(ds, ddof=1))
# pooled-over-folds vs mean-of-folds for absolute NF
print("fold NF abs (ref):", " ".join("%.4f" % float(wp(M[ref][np.flatnonzero((fold == k) & (cls != 0))].sum(0))) for k in range(5)))
