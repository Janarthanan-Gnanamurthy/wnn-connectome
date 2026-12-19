"""Overnight fine-tune report (night_chain.sh, 2026-11-10). Yardstick = NON-FINE H (WP over the u.241 + u.469 + coarse
H sequences; sign matched the LB 8/8). Runs (LB-best 3x320 pretrain e7 -> ft_valid on R, lr 1e-4, 6-epoch cosine):
  ftU1_L3H320_H      u = 1.0 (uniform row weight on valid), stopped after e3
  ftCROP8k_L3H320_H  random crop starts U{0..8000} per batch, 6 epochs
  ftCTRL6_L3H320_H   plain recipe, 6 epochs, same hardware (laptop control)
compared per epoch with (a) the POD LB-best ft (ftDBT_L3H320_H, e2 = LB 0.66505) and (b) the laptop control.
Robust stats as in cw_report.py: drop-best-3 sequences, share of sequences helped (leave-one-out)."""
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
ALL, NF = np.arange(len(H)), np.flatnonzero(vc != 0)
RUNS = [("POD", "ftDBT_L3H320_H", "pod ft (5090), e2 = LB 0.66505"),
        ("CTRL6", "ftCTRL6_L3H320_H", "laptop control, 6 epochs"),
        ("CTRL3", "ftCW_CTRL_H", "laptop control (Nov 9), stopped after e3"),
        ("U1", "ftU1_L3H320_H", "u = 1.0, stopped after e3"),
        ("CROP8k", "ftCROP8k_L3H320_H", "random crop starts U{0..8000}, 6 epochs")]


def latest(p):
    c = sorted(R.glob(p + "_2*")); return c[-1] if c else None


def mom(run, ep):
    if run is None:
        return None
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


runs = {t: latest(p) for t, p, _ in RUNS}
moms = {t: {e: mom(runs[t], e) for e in range(1, 7)} for t in runs}
print("per-class columns: fine u.241 u.469 coarse; reference epochs are matched (same epoch of the compared run)\n")
for t, p, note in RUNS:
    r = runs[t]
    print(f"== {t}: {note}  [{r.name if r else 'MISSING'}]")
    for e in range(1, 7):
        A = moms[t][e]
        if A is None:
            continue
        line = f"   e{e} H {wp(A, ALL):.5f}  non-fine {wp(A, NF):.5f}  coarse {wp(A, np.flatnonzero(vc == 3)):.5f}"
        print(line)
        for ref in ("POD", "CTRL6"):
            if ref == t:
                continue
            B = moms[ref][e]
            if B is not None:
                print(f"      vs {ref:5s} e{e}: {row(A, B)}")
    print()
# best-epoch summary vs the LB-best's own epoch 2 (the upload question)
LB = moms["POD"][2]
if LB is not None:
    print("== vs the LB-best (pod ft e2) at the candidate's BEST non-fine epoch")
    for t in ("CTRL6", "U1", "CROP8k"):
        c = [(wp(A, NF), e) for e, A in moms[t].items() if A is not None]
        if not c:
            continue
        _, e = max(c)
        print(f"   {t:7s} best e{e}: {row(moms[t][e], LB)}")
