"""Partner gate on ALL 1,873 valid sequences (leak-free: pretrains never see valid), from eval_all_valid.py outputs.
For every candidate pretrain C: blend 50/50 with the LB-best pretrain (L3H320_big2) and compare
  (a) against the LB-best pretrain alone, and (b) against the HS2 blend (LB-best + HS2 = the pair that scored LB 0.66551).
Non-fine WP is the headline (its sign has matched the LB every time); paired bootstrap over sequences.
Extra all-valid dirs (e.g. the instrument-swap round with S416 / S320) are merged when their scored_index matches.
GATE: non-fine (C blend - HS2 blend) > 0 with P>0 >= 0.80  -> package LB-best + C (after the H check, partner_screen.py).
usage: python partner_report.py DIR [EXTRA_DIR ...]"""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

REF, HS2 = "L3H320_big2", "HS2"
dirs = [Path(a) if Path(a).is_absolute() else NEXT / a for a in sys.argv[1:]] or [NEXT / "runs" / "allvalid_partner"]
idx = np.load(dirs[0] / "scored_index.npy")
P = {}
for d in dirs:
    if not np.array_equal(np.load(d / "scored_index.npy"), idx):
        print(f"skip {d}: scored_index differs"); continue
    for f in sorted(d.glob("*_scored_pred.npy")):
        P.setdefault(f.name[: -len("_scored_pred.npy")], f)
seq, row = idx[:, 0].astype(np.int64), idx[:, 1].astype(np.int64)
Ymm = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")
Y = np.empty((len(seq), 2), np.float32)
for g in np.unique(seq):
    m = seq == g
    Y[m] = np.asarray(Ymm[g])[row[m]]
cls_all = np.load(NEXT / "folds" / "valid_unit_class.npy")
starts = np.flatnonzero(np.r_[True, seq[1:] != seq[:-1]])        # rows are in sequence order
seqs = seq[starts]
nf = cls_all[seqs] != 0


def moments(p):
    """per-sequence weighted moments (n_seq,2,6), same definition as NL.seq_moments."""
    y = np.clip(Y, -2, 2).astype(np.float64); q = np.clip(p, -2, 2).astype(np.float64); w = np.abs(y)
    cols = [w, w * y, w * q, w * y * y, w * q * q, w * y * q]
    return np.stack([np.add.reduceat(c, starts, axis=0) for c in cols], -1)     # (n_seq, 2, 6)


wp = lambda m, s=slice(None): NL.wp_from_moments(m[s].sum(0))[0]  # noqa: E731
load = lambda t: np.load(P[t]).astype(np.float32)  # noqa: E731
if REF not in P:
    raise SystemExit(f"{REF} predictions missing in {dirs}")
pr = load(REF)
m_ref = moments(pr)
cands = [t for t in P if t != REF]
blend = {t: moments(0.5 * pr + 0.5 * load(t)) for t in cands}
alone = {t: moments(load(t)) for t in cands}
print(f"All-valid ({len(seqs)} seqs, {nf.sum()} non-fine). LB-best pretrain alone: all {wp(m_ref):.5f} non-fine {wp(m_ref, nf):.5f}\n")
print(f"{'partner':14s} {'alone nf':>9s} | {'blend all':>9s} {'blend nf':>9s} {'d nf vs ref':>12s} {'P>0':>5s}"
      + (f" | {'d nf vs HS2 blend':>18s} {'CI95':>17s} {'P>0':>5s}" if HS2 in blend else ""))
for t in sorted(cands, key=lambda t: -wp(blend[t], nf)):
    b = NL.paired_bootstrap(blend[t][nf], m_ref[nf], 1000)
    s = f"{t:14s} {wp(alone[t], nf) - wp(m_ref, nf):+9.4f} | {wp(blend[t]):9.5f} {wp(blend[t], nf):9.5f} {b['delta']:+12.4f} {b['p_gt0']:5.2f}"
    if HS2 in blend and t != HS2:
        h = NL.paired_bootstrap(blend[t][nf], blend[HS2][nf], 1000)
        verdict = "PASS" if (h["delta"] > 0 and h["p_gt0"] >= 0.80) else "fail"
        s += f" | {h['delta']:+18.4f} [{h['ci95'][0]:+.4f},{h['ci95'][1]:+.4f}] {h['p_gt0']:5.2f} {verdict}"
    print(s)
print("\nGATE: non-fine (C blend - HS2 blend) > 0 with P>0 >= 0.80 -> confirm on H (partner_screen.py), then package.")
