"""Preview of 'more weight on peaks' in the squared-error loss, without training.
A model trained with row weights |y|^p converges to the |y|^p-weighted mean of the target given what it knows:
    pred_p = sum_l P(l) |v_l|^p v_l / sum_l P(l) |v_l|^p
P(l) = the LVpre level head's per-row probabilities over the true tick class's levels (saved log posteriors on H).
p = 0 plain mean, p = 1 today's loss (|y| weights = the metric's optimum), p = 2, 3 = heavier peak weights.
    ../venv/Scripts/python.exe tilt_preview.py   -> runs/stair_20261104/tilt{p}_LVpre_H.npy
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import level as LV  # noqa: E402
OUT = HERE / "runs" / "stair_20261104"
H = NL.heldout_groups()
cls = NL.valid_classes()[H]
outs = {p: np.zeros((len(H), NL.SEQ_LEN, 2), np.float32) for p in (0, 1, 2, 3)}
for c in range(4):
    pos = np.flatnonzero(cls == c)
    K = LV.KMAX[c]
    v = np.clip(np.arange(-K, K + 1) * NL.UNITS[c], -2, 2).astype(np.float64)
    LP = np.load(OUT / f"logp_LVpre_c{c}.npy", mmap_mode="r")
    for j in range(0, len(pos), 8):
        P = np.exp(np.asarray(LP[j:j + 8], np.float64))            # (b, L, 2, Kc)
        for p in outs:
            w = np.abs(v) ** p if p > 0 else np.ones_like(v)
            num = (P * (w * v)).sum(-1)
            den = (P * w).sum(-1)
            outs[p][pos[j:j + 8]] = (num / np.maximum(den, 1e-12)).astype(np.float32)
for p, A in outs.items():
    np.save(OUT / f"tilt{p}_LVpre_H.npy", A)
print("saved", [f"tilt{p}_LVpre_H.npy" for p in outs])
