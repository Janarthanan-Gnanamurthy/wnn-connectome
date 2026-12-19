"""From the all-valid scored-row predictions (eval_all_valid.py), score prediction MEANS of pretrains on all 1,873 valid
sequences: the causal-teacher means that produced the label files (Big2 = mean of 3x256 old + 4x256 old pretrains;
Big3 = mean of 3x320 big2 + 4x256 big2) and a few top-k means. Non-fine WP is the headline. CPU, ~1 min."""
import json
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

D = NEXT / (sys.argv[1] if len(sys.argv) > 1 else "runs/allvalid_20261110")
idx = np.load(D / "scored_index.npy")                      # (n_scored, 2): seq, row
seq, row = idx[:, 0].astype(np.int64), idx[:, 1].astype(np.int64)
Ymm = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")
Y = np.empty((len(seq), 2), np.float32)
for g in np.unique(seq):
    m = seq == g
    Y[m] = np.asarray(Ymm[g])[row[m]]
cls = np.load(NEXT / "folds" / "valid_unit_class.npy")[seq]
nonfine = cls != 0


def wp(P, sel=None):
    y, p = (Y, P) if sel is None else (Y[sel], P[sel])
    y = np.clip(y, -2, 2).astype(np.float64); p = np.clip(p, -2, 2).astype(np.float64)
    out = []
    for k in range(2):
        w = np.abs(y[:, k]); W = w.sum()
        my, mp = (w * y[:, k]).sum() / W, (w * p[:, k]).sum() / W
        cov = (w * (y[:, k] - my) * (p[:, k] - mp)).sum()
        out.append(cov / np.sqrt((w * (y[:, k] - my) ** 2).sum() * (w * (p[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))


def load(tag):
    return np.load(D / f"{tag}_scored_pred.npy")


P = {t: load(t) for t in ("L3H320_big2", "L4H256_big2", "L3H256_old", "L4H256_old", "HS2_twospeed", "L3H352_lab_b128",
                          "L2H256_old", "L3H320_TD97")}
ref = P["L3H320_big2"]
print(f"{'predictor':52s} {'all':>8s} {'non-fine':>9s} {'coarse':>8s}   d non-fine vs 3x320 pretrain")
rows = [("3x320 big2 pretrain (reference)", ref),
        ("Big2 teacher = mean(3x256 old, 4x256 old)", (P["L3H256_old"] + P["L4H256_old"]) / 2),
        ("Big3 teacher = mean(3x320 big2, 4x256 big2)", (P["L3H320_big2"] + P["L4H256_big2"]) / 2),
        ("mean(3x320 big2, 4x256 big2, HS2, 3x352)", (P["L3H320_big2"] + P["L4H256_big2"] + P["HS2_twospeed"] + P["L3H352_lab_b128"]) / 4),
        ("mean of all 8 loaded pretrains", sum(P.values()) / len(P)),
        ("2x256 old (the 0.66235 pretrain)", P["L2H256_old"])]
r0 = wp(ref, nonfine)
for name, p in rows:
    print(f"{name:52s} {wp(p):8.4f} {wp(p, nonfine):9.4f} {wp(p, cls == 3):8.4f}   {wp(p, nonfine) - r0:+.4f}")
# pairwise prediction correlation on non-fine scored rows (diversity available for teacher means)
tags = list(P)
print("\nprediction corr (non-fine scored rows):")
for i, a in enumerate(tags):
    print(f"  {a:18s} " + " ".join(f"{np.corrcoef(P[a][nonfine].ravel(), P[b][nonfine].ravel())[0, 1]:.4f}" for b in tags))
