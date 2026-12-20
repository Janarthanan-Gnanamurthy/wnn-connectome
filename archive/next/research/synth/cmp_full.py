"""Paired comparison of two full-valid prediction caches (1873,20000,2) -- inference-only diagnostic helper.

  python research/synth/cmp_full.py A.npy B.npy [--n-boot 4000]

Reports WP(A) - WP(B) with a paired sequence bootstrap on: all 1873 valid, H (256), R (1617), all without
group 1652, all without the 5 most influential sequences, and per tick class.  Only meaningful as a clean
'all valid' comparison when NEITHER model trained on valid (train_member.py --no-include-valid students /
teachers); otherwise use the H row only.  Streams the memmapped caches sequence by sequence (< 1 GB RAM).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[2]          # .../next
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402

CACHE = HERE / "cache"


def moments(P: np.ndarray, Y: np.ndarray, M: np.ndarray) -> np.ndarray:
    out = np.zeros((P.shape[0], 2, 6))
    for i in range(P.shape[0]):
        out[i] = NL.seq_moments(Y[i:i + 1], P[i:i + 1], M[i:i + 1])[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    Y = np.load(CACHE / "y.npy", mmap_mode="r")
    M = np.load(CACHE / "mask.npy", mmap_mode="r")
    PA = np.load(a.a, mmap_mode="r")
    PB = np.load(a.b, mmap_mode="r")
    assert PA.shape == PB.shape == Y.shape, (PA.shape, PB.shape, Y.shape)
    MA, MB = moments(PA, Y, M), moments(PB, Y, M)
    n = MA.shape[0]
    H = np.zeros(n, bool)
    H[NL.heldout_groups()] = True
    cls = np.load(HERE / "folds" / "valid_unit_class.npy")
    # influence: change in the all-valid delta when a sequence is dropped
    base_d = NL.wp_from_moments(MA.sum(0))[0] - NL.wp_from_moments(MB.sum(0))[0]
    tA, tB = MA.sum(0), MB.sum(0)
    infl = np.array([abs((NL.wp_from_moments(tA - MA[i])[0] - NL.wp_from_moments(tB - MB[i])[0]) - base_d)
                     for i in range(n)])
    top5 = np.argsort(-infl)[:5]
    sets = {"all": np.ones(n, bool), "H": H, "R": ~H, "all_no1652": np.arange(n) != 1652,
            "all_no_top5": ~np.isin(np.arange(n), top5)}
    for c, u in enumerate((0.125, 0.241, 0.469, 0.657)):
        sets[f"class_{u}"] = cls == c
    print(f"A={a.a}\nB={a.b}\ntop-5 influential groups: {top5.tolist()}")
    for k, s in sets.items():
        r = NL.paired_bootstrap(MA[s], MB[s], n_boot=a.n_boot)
        print(f"{k:12s} n={r['n_seqs']:4d}  A {r['wp_a']:.5f}  B {r['wp_b']:.5f}  d {r['delta']:+.5f}  "
              f"se {r['boot_se']:.5f}  ci [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}]", flush=True)


if __name__ == "__main__":
    main()
