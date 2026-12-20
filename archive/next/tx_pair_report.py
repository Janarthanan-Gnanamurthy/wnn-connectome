"""Paired comparison of one arm against a control on held-out H, per epoch: total, NON-FINE (the LB-sign yardstick),
per tick class, paired bootstrap over sequences, drop-best-3, share of sequences helped.
usage: python tx_pair_report.py <control run prefix> <arm run prefix> [label]
  e.g. python tx_pair_report.py TX_C0_h128_s42 TX_W1_h128_s42 "look-ahead label only"""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

R = NEXT / "runs"
ctl_p, arm_p = sys.argv[1], sys.argv[2]; label = sys.argv[3] if len(sys.argv) > 3 else arm_p
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
NF = np.flatnonzero(vc != 0); ALL = np.arange(len(H))


def latest(p):
    c = sorted(R.glob(p + "_2*")); return c[-1] if c else None


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


ctl, arm = latest(ctl_p), latest(arm_p)
print(f"{label}: {arm_p} vs control {ctl_p} on held-out H")
for ep in range(1, 10):
    fa, fc = (arm / "oof" / f"ema_epoch{ep:02d}_pred.npy"), (ctl / "oof" / f"ema_epoch{ep:02d}_pred.npy")
    if not (fa.exists() and fc.exists()):
        continue
    B = NL.seq_moments(Y, np.asarray(T.load_src(ctl, ep, H), np.float32), M)
    A = NL.seq_moments(Y, np.asarray(T.load_src(arm, ep, H), np.float32), M)
    b = NL.paired_bootstrap(A[NF], B[NF], n_boot=2000, seed=0)
    loo = np.array([wp(A, NF) - wp(B, NF) - (NL.wp_from_moments(A[NF].sum(0) - A[i])[0] -
                                             NL.wp_from_moments(B[NF].sum(0) - B[i])[0]) for i in NF])
    k = np.ones(len(NF), bool); k[np.argsort(-loo)[:3]] = False
    per = " ".join(f"{wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c in range(4))
    print(f"  e{ep}: arm {wp(A, ALL):.5f} (non-fine {wp(A, NF):.5f}) control {wp(B, ALL):.5f} (non-fine {wp(B, NF):.5f})\n"
          f"      total {wp(A, ALL) - wp(B, ALL):+.4f} | NON-FINE {b['delta']:+.4f} CI [{b['ci95'][0]:+.4f}, "
          f"{b['ci95'][1]:+.4f}] P>0 {b['p_gt0']:.2f}, drop-best-3 {wp(A, NF[k]) - wp(B, NF[k]):+.4f}, "
          f"helped {100 * (loo > 0).mean():.0f}% | fine/u241/u469/coarse {per}")
