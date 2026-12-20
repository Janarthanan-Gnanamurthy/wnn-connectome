"""Where did G3 (shared head + per-class corrections, seed 42) fail? (CPU)
1 who makes / breaks the gain (vs D1), and are they G2's sequences
2 is G3 - D1 per sequence different from seed noise (D2 - D1)? spread, shift, sign test
3 anti-correlated sequence-targets: per-sequence score < 0 for the model -> count, weight, teacher's score there"""
import json
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

R = NEXT / "runs"
H = list(NL.heldout_groups())
vc = NL.valid_classes()[H]
CN = ["fine", "0.241", "0.469", "coarse"]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
src = {"D1": (R / "ftD1_H_hard_20261027_015623", 6), "D2": (R / "ftD2_H_20261027_035214", 6),
       "G2": (sorted(R.glob("ftGRP_pre_H_2*"))[-1], 6), "G3": (sorted(R.glob("ftADP42_H_2*"))[-1], 6),
       "LB": T.LBBEST["src"][0], "LA50": (T.RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy")}
P = {k: np.asarray(T.load_src(*v, H), np.float32) for k, v in src.items()}
Ms = {k: NL.seq_moments(Y, v, M) for k, v in P.items()}
n = len(H)


def loo(a, b):
    tot = NL.wp_from_moments(Ms[a].sum(0))[0] - NL.wp_from_moments(Ms[b].sum(0))[0]
    return np.array([tot - (NL.wp_from_moments(Ms[a].sum(0) - Ms[a][i])[0] - NL.wp_from_moments(Ms[b].sum(0) - Ms[b][i])[0])
                     for i in range(n)])


def per_seq(k):
    """per-sequence, per-target weighted Pearson (n, 2)"""
    return NL.wp_from_moments(Ms[k])[1]


L3, L2, Ln = loo("G3", "D1"), loo("G2", "D1"), loo("D2", "D1")
print("1) sequences that make / break G3's gain over D1 (leave-one-out contribution)")
for lab, order in (("most helped", np.argsort(-L3)[:5]), ("most hurt", np.argsort(L3)[:5])):
    print(f"   {lab}:")
    for i in order:
        s3, s1 = per_seq("G3")[i], per_seq("D1")[i]
        print(f"      seq {H[i]:5d} {CN[vc[i]]:6s} {'chained' if cat[H[i]]['chained'] else 'unchained':9s} contribution {L3[i]:+.5f} "
              f"(G2 {L2[i]:+.5f}, seed noise D2 {Ln[i]:+.5f}) | t0 {s1[0]:+.3f}->{s3[0]:+.3f}  t1 {s1[1]:+.3f}->{s3[1]:+.3f}")
top3 = set(np.argsort(-L3)[:3]); top3g2 = set(np.argsort(-L2)[:3])
print(f"   overlap of the top-3 with G2's top-3: {len(top3 & top3g2)} of 3; corr of per-sequence contributions G3 vs G2 "
      f"{np.corrcoef(L3, L2)[0, 1]:+.2f}, G3 vs seed noise {np.corrcoef(L3, Ln)[0, 1]:+.2f}")

print("\n2) per-sequence score change vs D1 (mean of t0/t1), by class: G3 and seed noise (D2)")
d3 = per_seq("G3").mean(1) - per_seq("D1").mean(1)
dn = per_seq("D2").mean(1) - per_seq("D1").mean(1)
for c in range(4):
    s = vc == c
    print(f"   {CN[c]:6s} ({s.sum():3d}) G3: median {np.median(d3[s]):+.4f}, mean {d3[s].mean():+.4f}, sd {d3[s].std():.4f}, "
          f"improved {100 * (d3[s] > 0).mean():3.0f}% | seed noise: median {np.median(dn[s]):+.4f}, sd {dn[s].std():.4f}, "
          f"improved {100 * (dn[s] > 0).mean():3.0f}%")
print(f"   all    G3: median {np.median(d3):+.4f}, improved {100 * (d3 > 0).mean():.0f}% | seed noise: median {np.median(dn):+.4f}, "
      f"improved {100 * (dn > 0).mean():.0f}%")

print("\n3) anti-correlated sequence-targets (per-sequence score < 0 for LB-best)")
sl, st = per_seq("LB"), per_seq("LA50")
W = Ms["LB"][..., 0]                                    # |y| weight per (seq, target)
neg = sl < 0
print(f"   {neg.sum()} of {neg.size} sequence-targets ({100 * W[neg].sum() / W.sum():.1f}% of the metric weight); by class: "
      + ", ".join(f"{CN[c]} {int(neg[vc == c].sum())}" for c in range(4)))
print(f"   on them: LB-best mean score {sl[neg].mean():+.3f}; the 50-row teacher {st[neg].mean():+.3f} "
      f"(teacher also < 0 on {100 * (st[neg] < 0).mean():.0f}%)")
for lab, k in (("D1", "D1"), ("D2", "D2"), ("G3", "G3")):
    print(f"   {lab}: also negative on {100 * (per_seq(k)[neg] < 0).mean():.0f}% of them")
vals = sorted(((sl[i, k], H[i], k, CN[vc[i]], st[i, k], W[i, k] / W.sum()) for i in range(n) for k in (0, 1) if neg[i, k]))[:8]
for v, g, k, cn, t, w in vals:
    print(f"      seq {g:5d} t{k} {cn:6s} LB-best {v:+.3f}  teacher {t:+.3f}  weight {100 * w:.2f}%")
