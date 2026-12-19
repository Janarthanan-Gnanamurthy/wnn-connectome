"""Checkpoint 2 gate (G1): do the teachers' labels on instrument-swapped sequences look like their labels on real i0?
Compares, per sequence (rows >= 99), real labels (labels/trainBig2_causal_mean + trainLA_LAe2e_la) with swapped
labels (labels/trainSWAP_*) on the same train groups:
  scale        : sd of the soft label 0.5 causal + 0.5 LA (the pretraining target), per target
  jump rate    : share of rows where the target label moves by more than 10 % of its sd
  agreement    : corr(causal mean, LA) -- do the two teachers still agree on swapped inputs?
  spread proxy : mean(t0 + t1) / sd
Gate: each median within 20 % of the real one (agreement: swapped >= 0.8 x real).
usage: python iswap_g1_check.py [N_GROUPS]"""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
L = NEXT / "labels"


def stats(c, la):
    c = c[99:].astype(np.float32); la = la[99:].astype(np.float32)
    s = 0.5 * c + 0.5 * la
    sd = s.std(0) + 1e-6
    jump = (np.abs(np.diff(s, axis=0)) > 0.1 * sd).mean(0)
    agree = [np.corrcoef(c[:, k], la[:, k])[0, 1] for k in (0, 1)]
    spread = (s[:, 0] + s[:, 1]).mean() / sd.mean()
    return np.array([sd.mean(), jump.mean(), np.nanmean(agree), spread])


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 400
    done = np.load(L / "trainSWAP_done.npy").astype(bool)
    G = np.flatnonzero(done)
    G = G[np.linspace(0, len(G) - 1, min(n, len(G))).astype(int)]
    rc, rl = np.load(L / "trainBig2_causal_mean.npy", mmap_mode="r"), np.load(L / "trainLA_LAe2e_la.npy", mmap_mode="r")
    sc, sl = np.load(L / "trainSWAP_causal_mean.npy", mmap_mode="r"), np.load(L / "trainSWAP_la.npy", mmap_mode="r")
    R = np.array([stats(rc[g], rl[g]) for g in G]); S = np.array([stats(sc[g], sl[g]) for g in G])
    names = ["label sd", "jump rate", "teacher agreement", "mean(t0+t1)/sd"]
    print(f"G1 on {len(G)} train groups (median over sequences; p10..p90 in brackets)")
    ok_all = True
    for j, nm in enumerate(names):
        r, s = np.median(R[:, j]), np.median(S[:, j])
        if j == 2:
            ok = s >= 0.8 * r
        elif j == 3:
            ok = abs(s - r) <= 0.2 * abs(r) + 0.05
        else:
            ok = abs(s / r - 1) <= 0.2
        ok_all &= ok
        print(f"  {nm:18s} real {r:+.4f} [{np.percentile(R[:, j], 10):+.3f}..{np.percentile(R[:, j], 90):+.3f}] | "
              f"swapped {s:+.4f} [{np.percentile(S[:, j], 10):+.3f}..{np.percentile(S[:, j], 90):+.3f}] -> {'ok' if ok else 'OFF'}")
    print(f"G1 {'PASS' if ok_all else 'FAIL'}")


if __name__ == "__main__":
    main()
