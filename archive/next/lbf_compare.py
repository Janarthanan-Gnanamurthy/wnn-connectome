"""Compare H predictions (OOF files, H order = NL.heldout_groups()) with paired bootstrap; per unit class; 50/50 blends.
usage: python lbf_compare.py REF.npy A.npy [B.npy ...]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

C = NL.TOOLKIT / "cache"
H = np.array(NL.heldout_groups())
Y = np.load(C / "y.npy", mmap_mode="r")
M = np.load(C / "mask.npy", mmap_mode="r")
Yh = np.stack([np.asarray(Y[g]) for g in H]); Mh = np.stack([np.asarray(M[g]) for g in H])
cls = NL.valid_classes()[H]


def load(p):
    P = np.load(p, mmap_mode="r")
    if P.shape[0] == NL.N_VALID:
        P = np.stack([np.asarray(P[g]) for g in H])
    assert P.shape[0] == len(H), P.shape
    return np.asarray(P, np.float32)


paths = sys.argv[1:]
Ps = [load(p) for p in paths]
Ms = [NL.seq_moments(Yh, P, Mh) for P in Ps]
ref = Ms[0]
print(f"{'model':70s}   WP_H     t0       t1    | per unit class 0..3          | d vs ref [CI95]  p>0")
for p, Mi in zip(paths, Ms):
    wp, r = NL.wp_from_moments(Mi.sum(0))
    pc = [NL.wp_from_moments(Mi[cls == c].sum(0))[0] for c in range(4)]
    bs = NL.paired_bootstrap(Mi, ref, 2000)
    print(f"{p[-70:]:70s} {wp:.5f} {r[0]:.5f} {r[1]:.5f} | {' '.join(f'{x:.4f}' for x in pc)} | {bs['delta']:+.5f} "
          f"[{bs['ci95'][0]:+.4f},{bs['ci95'][1]:+.4f}] {bs['p_gt0']:.2f}")
for i in range(1, len(Ps)):
    Mb = NL.seq_moments(Yh, 0.5 * (Ps[0] + Ps[i]), Mh)
    bs = NL.paired_bootstrap(Mb, ref, 2000)
    print(f"blend ref+{Path(paths[i]).parent.parent.name}: WP {bs['wp_a']:.5f} d {bs['delta']:+.5f} CI {bs['ci95']}")
    c = np.corrcoef(Ps[0][Mh].ravel(), Ps[i][Mh].ravel())[0, 1]
    print(f"   corr(ref, model) on scored rows {c:.4f}")
