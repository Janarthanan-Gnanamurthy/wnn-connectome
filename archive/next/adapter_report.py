"""G3 (shared head + per-class corrections) vs matched D1-recipe controls, two seeds, robust statistics (H).
Pre-registered pass: mean pooled gain >= +0.003 AND mean drop-best-3 > 0 AND mean share of sequences helped > 50%."""
import sys
from pathlib import Path
import numpy as np
NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import json  # noqa: E402
R = NEXT / "runs"
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
unch = np.array([not cat[g]["chained"] for g in H])
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None
def mom(run, ep=6):
    return None if run is None else NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M)
def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]
def robust(A, B, sel):
    idx = np.flatnonzero(sel)
    tot = wp(A, idx) - wp(B, idx)
    loo = np.array([tot - (NL.wp_from_moments(A[idx].sum(0) - A[i])[0] - NL.wp_from_moments(B[idx].sum(0) - B[i])[0]) for i in idx])
    o = np.argsort(-loo)
    k1 = np.ones(len(idx), bool); k1[o[:3]] = False
    k2 = np.ones(len(idx), bool); k2[o[-3:]] = False
    return dict(gain=tot, drop_best3=wp(A, idx[k1]) - wp(B, idx[k1]), drop_worst3=wp(A, idx[k2]) - wp(B, idx[k2]),
                helped=float((loo > 0).mean()))
pairs = [("seed 42", latest("ftADP42_H"), R / "ftD1_H_hard_20261027_015623"), ("seed 43", latest("ftADP43_H"), (latest("ftC43_H") or R / "ftD2_H_20261027_035214"))]
allsel = np.ones(len(H), bool)
rows = []
for nm, a, b in pairs:
    if a is None or b is None:
        print(f"{nm}: missing ({a}, {b})"); continue
    A, B = mom(a), mom(b)
    r = robust(A, B, allsel); rows.append(r)
    per = " | ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}"
                     for c, cn in enumerate(["fine", "u.241", "u.469", "coarse"]))
    print(f"{nm}: G3 {wp(A, np.flatnonzero(allsel)):.4f} vs control {wp(B, np.flatnonzero(allsel)):.4f} | gain {r['gain']:+.4f}, "
          f"drop best 3 {r['drop_best3']:+.4f}, drop worst 3 {r['drop_worst3']:+.4f}, seqs helped {100 * r['helped']:.0f}%")
    print(f"   by class: {per} | unchained H {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}")
if len(rows) == 2:
    mg = np.mean([r["gain"] for r in rows]); md = np.mean([r["drop_best3"] for r in rows]); mh = np.mean([r["helped"] for r in rows])
    ok = mg >= 0.003 and md > 0 and mh > 0.5
    print(f"\nmean over seeds: gain {mg:+.4f}, drop best 3 {md:+.4f}, seqs helped {100 * mh:.0f}% -> {'PASS' if ok else 'FAIL'} "
          f"(needs gain >= +0.003, drop best 3 > 0, helped > 50%)")
c42, c43 = mom(R / "ftD1_H_hard_20261027_015623"), mom((latest("ftC43_H") or R / "ftD2_H_20261027_035214"))
if c43 is not None:
    r = robust(c43, c42, allsel)
    print(f"seed noise (control s43 vs s42): gain {r['gain']:+.4f}, drop best 3 {r['drop_best3']:+.4f}, helped {100 * r['helped']:.0f}%")
