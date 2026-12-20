"""Step 1a check: are the new causal labels (mean of the three big pretrains) a stronger teacher than the old ones
(mean of four 2x128 hard-label teachers, Oct 26)?
A. Out of sample (H, 256 valid seqs none of them trained on): each teacher and each mean, |y|-weighted Pearson.
   This is the honest teacher-strength number.
B. In sample (random train sequences; every teacher trained on them): the label files themselves vs the true train targets,
   alone and as the student's actual pretrain target (0.5 causal + 0.5 look-ahead LA25), by tick class; plus how
   similar old and new labels are. Bigger models memorise more, so B flatters the new labels; read it next to A.
usage: python label_compare.py [--n 600]"""
import argparse
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=600); ap.add_argument("--new-tag", default="trainBig"); a = ap.parse_args()
R = NEXT / "runs"; LB = NEXT / "labels"
CN = ["fine", "u.241", "u.469", "coarse"]


def wp(Ms, idx=None):
    return NL.wp_from_moments((Ms if idx is None else Ms[idx]).sum(0))[0]


# ---- A. H (out of sample)
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
old = [("T0 s42", R / "T0_trainonly_s42_20261026_193451", 5), ("T0 s43", R / "T0_trainonly_s43_20261026_225336", 5),
       ("Tms s11", R / "Tms_trainonly_s11_20261026_231736", 5), ("Traw s12", R / "Traw_trainonly_s12_20261026_234932", 5)]
new = [("3x256 e7", R / "D256L3_s42_20261027_200905", 7), ("3x256 e12", R / "D256L3e12_s42_20261107_212814", 12),
       ("4x256 e7", R / "D256L4_s42_20261107_212944", 7)]
print("A. H, 256 held-out valid seqs (out of sample for every teacher)")
means = {}
for gname, grp in (("old: four 2x128 hard-label teachers", old), ("new: three big distilled pretrains", new)):
    print(f"   {gname}")
    Ps = []
    for nm, run, ep in grp:
        P = np.asarray(T.load_src(run, ep, H), np.float32); Ps.append(P)
        print(f"      {nm:10s} {wp(NL.seq_moments(Y, P, M)):.5f}")
    Pm = np.mean(Ps, 0); Mm = NL.seq_moments(Y, Pm, M); means[gname[:3]] = Mm
    per = " ".join(f"{cn} {wp(Mm, np.flatnonzero(vc == c)):.4f}" for c, cn in enumerate(CN))
    print(f"      {'MEAN':10s} {wp(Mm):.5f} | {per}")
d = wp(means["new"]) - wp(means["old"])
print(f"   new mean - old mean: {d:+.5f} | " + " ".join(
    f"{cn} {wp(means['new'], np.flatnonzero(vc == c)) - wp(means['old'], np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN)))

# ---- B. train sample (in sample)
done_new = np.load(LB / f"{a.new_tag}_done.npy").astype(bool)
tc = np.load(NEXT / "folds" / "train_unit_class.npy")
rng = np.random.default_rng(0)
gs = np.sort(rng.choice(np.flatnonzero(done_new), size=min(a.n, int(done_new.sum())), replace=False))
Cold = np.load(LB / "trainC_causal_mean.npy", mmap_mode="r")
Cnew = np.load(LB / f"{a.new_tag}_causal_mean.npy", mmap_mode="r")
LA = np.load(LB / "trainLA_LAe2e_la.npy", mmap_mode="r")
reader = NL.SeqReader()
names = ["old causal", "new causal", "LA25", "old target 0.5C+0.5LA", "new target 0.5C+0.5LA"]
mom = {k: np.zeros((len(gs), 2, 6)) for k in names}
cs = np.zeros(6); n_rows = 0
for i, g in enumerate(gs):
    _, y, _ = reader.read("train", int(g))
    m = np.zeros((1, y.shape[0]), bool); m[0, NL.WARMUP:] = True
    m &= np.isfinite(y).all(-1)[None]
    co, cn_, la = (np.asarray(x[g], np.float32) for x in (Cold, Cnew, LA))
    for k, p in zip(names, (co, cn_, la, 0.5 * co + 0.5 * la, 0.5 * cn_ + 0.5 * la)):
        mom[k][i] = NL.seq_moments(y[None], p[None], m)[0]
    mm = m[0]
    x1, x2 = co[mm].ravel().astype(np.float64), cn_[mm].ravel().astype(np.float64)
    cs += [x1.sum(), x2.sum(), (x1 * x1).sum(), (x2 * x2).sum(), (x1 * x2).sum(), x1.size]
    if (i + 1) % 100 == 0:
        print(f"   ... {i + 1}/{len(gs)} train seqs", flush=True)
cl = tc[gs]
print(f"\nB. {len(gs)} random train seqs (in sample: every teacher trained on them), labels vs the true targets")
for k in names:
    per = " ".join(f"{cn} {wp(mom[k], np.flatnonzero(cl == c)):.4f}" for c, cn in enumerate(CN))
    print(f"   {k:24s} {wp(mom[k]):.5f} | {per}")
s1, s2, q1, q2, x12, n = cs
r = (x12 / n - s1 / n * s2 / n) / np.sqrt((q1 / n - (s1 / n) ** 2) * (q2 / n - (s2 / n) ** 2))
print(f"   corr(old causal, new causal) on all post-warm-up rows: {r:.4f}; rms old {np.sqrt(q1 / n):.3f} new {np.sqrt(q2 / n):.3f}")
