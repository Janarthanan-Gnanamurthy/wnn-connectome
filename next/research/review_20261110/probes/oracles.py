"""Oracle pots on H with the LB-best predictions (CPU). Which known-truth component is worth what?"""
import json, random, sys, io
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Yr = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
P = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)
idx = np.flatnonzero(M.ravel()); sid = idx // T
y_raw = Yr.reshape(-1, 2)[idx].astype(np.float64); y = np.clip(y_raw, -2, 2)
p = np.clip(P.reshape(-1, 2)[idx].astype(np.float64), -2, 2)
cls = VC[sid]
def wp(pp, sel=None):
    out = []
    for k in range(2):
        yy, q = y[:, k], pp[:, k]
        if sel is not None: yy, q = yy[sel], q[sel]
        w = np.abs(yy); my = (w * yy).sum() / w.sum(); mq = (w * q).sum() / w.sum()
        out.append((w * (yy - my) * (q - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (q - mq) ** 2).sum()))
    return float(np.mean(out))
names = {0: "fine", 1: "u241", 2: "u469", 3: "coarse"}
def report(tag, pp):
    s = f"{tag:46s} all {wp(pp):.4f} ({wp(pp)-base:+.4f}) NF {wp(pp, cls != 0):.4f}"
    for c in range(4): s += f" {names[c]} {wp(pp, cls == c):.4f}"
    print(s)
base = wp(p); report("model (LB-best ft e2)", p)
# decomposition with RAW (unclipped) truth: s = (y0+y1)/2 (= -half spread), m = (y0-y1)/2
s_t = (y_raw[:, 0] + y_raw[:, 1]) / 2; m_t = (y_raw[:, 0] - y_raw[:, 1]) / 2
s_p = (p[:, 0] + p[:, 1]) / 2; m_p = (p[:, 0] - p[:, 1]) / 2
report("true spread s + predicted move m", np.clip(np.stack([s_t + m_p, s_t - m_p], 1), -2, 2))
report("predicted s + true move m", np.clip(np.stack([s_p + m_t, s_p - m_t], 1), -2, 2))
report("pred s + sign(true m)*|pred m|", np.clip(np.stack([s_p + np.sign(m_t) * np.abs(m_p), s_p - np.sign(m_t) * np.abs(m_p)], 1), -2, 2))
report("pred s + sign(pred m)*|true m|", np.clip(np.stack([s_p + np.sign(m_p) * np.abs(m_t), s_p - np.sign(m_p) * np.abs(m_t)], 1), -2, 2))
# per-sequence oracles
pb = p.copy(); ps = p.copy(); pa = p.copy()
for g in range(256):
    r = sid == g
    for k in range(2):
        w = np.abs(y[r, k]); 
        if w.sum() == 0: continue
        my = (w * y[r, k]).sum() / w.sum(); mq = (w * p[r, k]).sum() / w.sum()
        pb[r, k] = p[r, k] - mq + my
        var = (w * (p[r, k] - mq) ** 2).sum(); b = (w * (p[r, k] - mq) * (y[r, k] - my)).sum() / var if var > 0 else 1.0
        pa[r, k] = my + b * (p[r, k] - mq)
        b0 = (w * p[r, k] * y[r, k]).sum() / (w * p[r, k] ** 2).sum()
        ps[r, k] = b0 * p[r, k]
report("per-seq bias oracle (non-causal)", pb); report("per-seq scale oracle (non-causal)", ps); report("per-seq affine oracle (non-causal)", pa)
# distribution facts
print("\nshare of metric weight (|y| clipped) by class:", {names[c]: round(float(np.abs(y[cls == c]).sum() / np.abs(y).sum()), 3) for c in range(4)})
sp = -(y_raw[:, 0] + y_raw[:, 1])
for c in range(4):
    r = cls == c; u = {0: 0.125, 1: 0.241, 2: 0.469, 3: 0.657}[c]
    q = np.round(sp[r] / u).astype(int); vals, cnt = np.unique(q, return_counts=True); top = np.argsort(-cnt)[:5]
    print(f"{names[c]} spread in units (top 5): " + ", ".join(f"{vals[i]}:{cnt[i]/r.sum():.2f}" for i in top) + f" | corr(pred sum, true sum) {np.corrcoef(p[r,0]+p[r,1], y_raw[r,0]+y_raw[r,1])[0,1]:.3f}")
