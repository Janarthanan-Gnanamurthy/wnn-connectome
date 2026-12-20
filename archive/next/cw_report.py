"""Class-weighted fine-tune report (cw_chain.sh, 2026-11-09). Yardstick = NON-FINE H: WP over the H sequences of the
u.241 + u.469 + coarse tick classes (its sign matched the LB on all 6 comparisons; total H was wrong for TD97 and HS2).
Each run (LB-best 3x320 pretrain e7 -> ft_valid on R, lr 1e-4, 6-epoch cosine schedule, stopped after e3) is compared
  (a) with the LAPTOP CONTROL at the same epoch (same hardware, class weights 1,1,1,1) -> the class-weighting effect
  (b) with the LB-best itself (pod ft e2, 0.66505 on the LB)                         -> what an upload would change
Upload rule: non-fine H vs the LB-best > +0.0005 and vs control > +0.0005 at the chosen epoch, total H not worse
than -0.001."""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

R = NEXT / "runs"
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
CN = ["fine", "u.241", "u.469", "coarse"]
ALL, NF = np.arange(len(H)), np.flatnonzero(vc != 0)


def latest(p):
    c = sorted(R.glob(p + "_2*")); return c[-1] if c else None


def mom(run, ep):
    f = run / "oof" / f"ema_epoch{ep:02d}_pred.npy"
    return NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M) if f.exists() else None


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def row(A, B):
    per = " ".join(f"{wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c in range(4))
    loo = np.array([wp(A, NF) - wp(B, NF) - (NL.wp_from_moments(A[NF].sum(0) - A[i])[0] -
                                             NL.wp_from_moments(B[NF].sum(0) - B[i])[0]) for i in NF])
    k = np.ones(len(NF), bool); k[np.argsort(-loo)[:3]] = False
    return (f"total {wp(A, ALL) - wp(B, ALL):+.4f} | NON-FINE {wp(A, NF) - wp(B, NF):+.4f} "
            f"(drop best 3 {wp(A, NF[k]) - wp(B, NF[k]):+.4f}, helped {100 * (loo > 0).mean():.0f}%) | {per}")


LB = mom(latest("ftDBT_L3H320_H"), 2)
print(f"LB-best (pod ft e2): total H {wp(LB, ALL):.5f}, non-fine H {wp(LB, NF):.5f}  "
      "(per-class columns: fine u.241 u.469 coarse)")
runs = {t: latest(f"ftCW_{t}_H") for t in ("CTRL", "CWA", "CWB", "CWC")}
for t, r in runs.items():
    if r is None:
        continue
    print(f"\n== {t}: {(r / 'log.txt').read_text(encoding='utf-8').split('class-weighted fine-tune: ')[-1].splitlines()[0] if t != 'CTRL' else 'class weights 1,1,1,1 (laptop control)'}")
    for e in (1, 2, 3):
        A = mom(r, e)
        if A is None:
            continue
        print(f"   e{e} H {wp(A, ALL):.5f} non-fine {wp(A, NF):.5f}")
        print(f"      vs LB-best  : {row(A, LB)}")
        C = mom(runs["CTRL"], e) if runs["CTRL"] is not None and t != "CTRL" else None
        if C is not None:
            print(f"      vs control: {row(A, C)}")
