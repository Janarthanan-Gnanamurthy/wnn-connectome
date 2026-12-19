"""Truth-injected label screen (tx_chain.sh): 2x128 pretrains, batch 32, 3 epochs, seed 42, one arm per label.
Compared with the control C0 (the 0.66505 model's label) at each epoch on H: total, NON-FINE (the yardstick whose sign
has matched the LB 8/8), per tick class, paired bootstrap over sequences, drop-best-3 and share of sequences helped.
usage: python tx_report.py"""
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
NF = np.flatnonzero(vc != 0); ALL = np.arange(len(H))
ARMS = {"C0": "control: 0.5 causal + 0.5 look-ahead (the 0.66505 label)", "A1": "0.15 true + 0.85 teacher, all classes",
        "A2": "0.3 true on u.241 / u.469, teacher on coarse / fine", "A3": "true direction x teacher size",
        "A4": "0.15 smoothed truth (Gauss sigma 3) + 0.85 teacher"}


def latest(p):
    c = sorted(R.glob(p + "_2*")); return c[-1] if c else None


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


ctrl = latest("TX_C0_h128_s42")
print("label screen, 2x128 pretrain (batch 32, seed 42), held-out H; control = C0")
for ep in (1, 2, 3):
    f = ctrl / "oof" / f"ema_epoch{ep:02d}_pred.npy" if ctrl else None
    if not f or not f.exists():
        continue
    B = NL.seq_moments(Y, np.asarray(T.load_src(ctrl, ep, H), np.float32), M)
    print(f"\n== epoch {ep}: C0 total {wp(B, ALL):.5f} non-fine {wp(B, NF):.5f}")
    for arm in ("A1", "A2", "A3", "A4"):
        r = latest(f"TX_{arm}_h128_s42")
        if r is None or not (r / "oof" / f"ema_epoch{ep:02d}_pred.npy").exists():
            continue
        A = NL.seq_moments(Y, np.asarray(T.load_src(r, ep, H), np.float32), M)
        b = NL.paired_bootstrap(A[NF], B[NF], n_boot=2000, seed=0)
        loo = np.array([wp(A, NF) - wp(B, NF) - (NL.wp_from_moments(A[NF].sum(0) - A[i])[0] -
                                                 NL.wp_from_moments(B[NF].sum(0) - B[i])[0]) for i in NF])
        k = np.ones(len(NF), bool); k[np.argsort(-loo)[:3]] = False
        per = " ".join(f"{wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c in range(4))
        print(f"   {arm} ({ARMS[arm]}):\n      total {wp(A, ALL) - wp(B, ALL):+.4f} | NON-FINE {b['delta']:+.4f} "
              f"CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] P>0 {b['p_gt0']:.2f}, drop-best-3 "
              f"{wp(A, NF[k]) - wp(B, NF[k]):+.4f}, helped {100 * (loo > 0).mean():.0f}% | fine/u241/u469/coarse {per}")
