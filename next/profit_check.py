"""What would a 'maximise profit' objective converge to, and what does the metric think of it? (CPU)
Profit of holding position p when the target moves y: sum p*y. Unbounded p -> no optimum (scale up forever), so a
profit loss needs bounded positions (tanh / sign) or a risk normaliser (= Sharpe-like). Apply those maps to LB-best's
H predictions and score the official-style metric (|y|-weighted pooled Pearson, clip +-2) and the profit per unit
of position. Also the power family sign(p)|p|^a (a < 1 = towards bang-bang, a > 1 = towards 'only bet on peaks')."""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

H = list(NL.heldout_groups())
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
p = np.clip(P[M], -2, 2).astype(np.float64)
y = np.clip(Y[M], -2, 2).astype(np.float64)
w = np.abs(y)


def wp(q):
    out = []
    for k in (0, 1):
        a, b, ww = q[:, k], y[:, k], w[:, k]
        am, bm = (ww * a).sum() / ww.sum(), (ww * b).sum() / ww.sum()
        out.append((ww * (a - am) * (b - bm)).sum() / np.sqrt((ww * (a - am) ** 2).sum() * (ww * (b - bm) ** 2).sum()))
    return float(np.mean(out))


def profit_per_position(q):
    """sum q*y / sum |q| : average profit per unit of position (per target, averaged)"""
    return float(np.mean([(q[:, k] * y[:, k]).sum() / np.abs(q[:, k]).sum() for k in (0, 1)]))


sd = p.std(0)
rows = [("LB-best as is (trained: |y|-weighted MSE + 0.15 x (1 - Pearson))", p)]
rows += [("sign(p): all-in long/short, what an unconstrained bounded-profit loss converges to", np.sign(p))]
rows += [(f"tanh(p / ({c} sd)): soft position limit", np.tanh(p / (c * sd))) for c in (0.25, 0.5, 1.0, 2.0)]
rows += [(f"sign(p)|p|^{a}", np.sign(p) * np.abs(p) ** a) for a in (0.5, 0.75, 1.25, 1.5, 2.0)]
base = wp(p)
print(f"H scored rows: {len(y):,}; LB-best metric {base:.4f}\n")
print(f"{'positions':84s} {'metric':>7s} {'vs LB':>8s} {'profit/position':>16s}")
for nm, q in rows:
    s = wp(q)
    print(f"{nm:84s} {s:7.4f} {s - base:+8.4f} {profit_per_position(q):16.4f}")
