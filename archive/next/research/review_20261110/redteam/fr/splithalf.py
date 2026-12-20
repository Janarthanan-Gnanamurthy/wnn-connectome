"""final_round: an empirical public -> private analogue from our own files.
20 leak-free pretrain models scored on all 1,873 valid sequences (per-sequence moments on scored rows).
Split the sequences at random into two halves A / B ('public' / 'private'), 400 times:
 - how much does a model-vs-reference delta move between two independent samples?
 - does the ranking on A predict the ranking on B inside the cluster of near-equal big models?
CPU only, tiny files (20 x 180 KB)."""
import sys, io, json, glob, os
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
D = "D:/wnn_connectome_starterpack/next/runs/allvalid_20261110/"
files = sorted(glob.glob(D + "*_moments.npy"))
tags = [os.path.basename(f)[:-len("_moments.npy")] for f in files]
M = np.stack([np.load(f) for f in files]).astype(np.float64)       # (models, 1873, ...)
print("models", len(tags), "moments shape", M.shape)
M = M.reshape(len(tags), 1873, 2, -1)
print("per-seq moment layout (2 targets x k):", M.shape[2:])
def wp_s(s):
    Wt, Sy, Syy, Sp, Spp, Syp = [s[..., i] for i in range(6)]
    return ((Syp - Sy * Sp / Wt) / np.sqrt((Syy - Sy * Sy / Wt) * (Spp - Sp * Sp / Wt))).mean(-1)
full = wp_s(M.sum(1))
ref = tags.index("L3H320_big2")
order = np.argsort(-full)
print("\nfull all-valid WP (scored rows):")
for i in order: print(f"  {tags[i]:22s} {full[i]:.5f}  d vs ref {full[i]-full[ref]:+.5f}")
rng = np.random.default_rng(0); NS = 400
dA = np.empty((NS, len(tags))); dB = np.empty((NS, len(tags))); aA = np.empty((NS, len(tags))); aB = np.empty((NS, len(tags)))
for k in range(NS):
    p = rng.permutation(1873); A = p[:936]; B = p[936:]
    a = wp_s(M[:, A].sum(1)); b = wp_s(M[:, B].sum(1))
    aA[k], aB[k] = a, b; dA[k], dB[k] = a - a[ref], b - b[ref]
print("\nlevel of ONE model between two random halves (936 seqs each): sd of (A - B) = %.5f  -> common-mode shift, same for every model" % np.std(aA[:, ref] - aB[:, ref]))
print("\nmodel-vs-reference delta: sd of (delta_A - delta_B) over splits; per-sample noise sd at 936 seqs = that / sqrt(2); at 1,970 seqs = x sqrt(936/1970)")
print(f"{'model':22s} {'d full':>9s} {'sd(dA-dB)':>10s} {'sd @936':>9s} {'sd @1970':>9s}  P(sign flips between halves)")
big = []
for i in order:
    if i == ref: continue
    s = np.std(dA[:, i] - dB[:, i]); flip = np.mean(np.sign(dA[:, i]) != np.sign(dB[:, i]))
    print(f"{tags[i]:22s} {full[i]-full[ref]:+9.5f} {s:10.5f} {s/np.sqrt(2):9.5f} {s/np.sqrt(2)*np.sqrt(936/1970):9.5f}  {flip:.2f}")
# cluster of near-equal big models (within 0.001 of the reference on the full set)
cl = [i for i in range(len(tags)) if abs(full[i] - full[ref]) <= 0.0010]
print("\ncluster within 0.001 of the reference:", [tags[i] for i in cl])
from itertools import combinations
def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return np.corrcoef(rx, ry)[0, 1]
sp = [spearman(aA[k, cl], aB[k, cl]) for k in range(NS)]
top = [int(np.argmax(aA[k, cl]) == np.argmax(aB[k, cl])) for k in range(NS)]
regret = [aB[k, cl].max() - aB[k, cl][np.argmax(aA[k, cl])] for k in range(NS)]
gainpick = [aB[k, cl][np.argmax(aA[k, cl])] - aB[k, cl].mean() for k in range(NS)]
print("inside the cluster: Spearman(rank on A, rank on B) mean %.2f (sd %.2f); P(best on A is best on B) %.2f (chance %.2f)" % (np.mean(sp), np.std(sp), np.mean(top), 1 / len(cl)))
print("  'private' score of the 'public' winner minus the cluster mean on 'private': %+.5f ; regret vs the true 'private' best: %.5f" % (np.mean(gainpick), np.mean(regret)))
# best-of-3 by 'public' vs best-of-1
b3 = [aB[k, cl][np.argsort(-aA[k, cl])[:3]].max() - aB[k, cl][np.argmax(aA[k, cl])] for k in range(NS)]
print("  best-of-3 (top 3 on A, max on B) minus best-of-1: %+.5f" % np.mean(b3))
allm = list(range(len(tags)))
sp2 = [spearman(aA[k], aB[k]) for k in range(NS)]
print("all 20 models (spread 0.0034): Spearman(A, B) mean %.2f" % np.mean(sp2))
