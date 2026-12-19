"""Why does the truth-routed head (R0) lose on t1? Decompose H predictions into move m = t0 - t1 = 2(F - mid) and
spread component s = t0 + t1 = -spread; per class: WP of t0, t1, m, s; |y|-weighted calibration slope of y on p per
target; correlation between the two predicted targets vs the true one.
usage: python diag_t1.py LABEL=PRED.npy ..."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

cls = np.load(Path(__file__).resolve().parent / "folds/valid_unit_class.npy")
specs = [a.split("=", 1) for a in sys.argv[1:]]
G = np.load(Path(specs[0][1]).parent / "groups.npy")
rd = NL.SeqReader()
Y, S = [], []
for g in G:
    _, y, s = rd.read("valid", int(g))
    Y.append(np.clip(y, -2, 2)); S.append(s)
Y = np.stack(Y).astype(np.float64); S = np.stack(S); C = cls[G]


def wp1(y, p, w=None):
    w = np.abs(y) if w is None else w
    W = w.sum(); my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())


def slope(y, p):                       # |y|-weighted regression slope of y on p
    w = np.abs(y); W = w.sum(); my, mp = (w * y).sum() / W, (w * p).sum() / W
    return (w * (y - my) * (p - mp)).sum() / (w * (p - mp) ** 2).sum()


for cname, sel in (("non-fine", C != 0), ("coarse", C == 3), ("u469", C == 2), ("u241", C == 1), ("fine", C == 0)):
    rows = S & sel[:, None]
    y = Y[rows]; m_y, s_y = y[:, 0] - y[:, 1], y[:, 0] + y[:, 1]
    print(f"== {cname}: true corr(t0,t1) {np.corrcoef(y[:, 0], y[:, 1])[0, 1]:+.3f}; true move sd {m_y.std():.3f}, sum sd {s_y.std():.3f}")
    print(f"   {'model':12s} {'WP t0':>8s} {'WP t1':>8s} {'WP move':>8s} {'WP sum':>8s} {'slope t0':>9s} {'slope t1':>9s} {'pcorr':>7s} {'sd p0':>6s} {'sd p1':>6s}")
    for lab, f in specs:
        P = np.clip(np.load(f).astype(np.float64), -2, 2)[rows]
        m_p, s_p = P[:, 0] - P[:, 1], P[:, 0] + P[:, 1]
        print(f"   {lab:12s} {wp1(y[:, 0], P[:, 0]):8.4f} {wp1(y[:, 1], P[:, 1]):8.4f} {wp1(m_y, m_p, np.abs(m_y)):8.4f} "
              f"{wp1(s_y, s_p, np.abs(s_y)):8.4f} {slope(y[:, 0], P[:, 0]):9.3f} {slope(y[:, 1], P[:, 1]):9.3f} "
              f"{np.corrcoef(P[:, 0], P[:, 1])[0, 1]:+7.3f} {P[:, 0].std():6.3f} {P[:, 1].std():6.3f}", flush=True)
