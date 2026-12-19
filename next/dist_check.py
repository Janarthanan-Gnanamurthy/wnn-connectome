"""Does a model capture the TARGET DISTRIBUTION? (2026-11-15)
Compares saved held-out predictions (oof/ema_epochNN_pred.npy: 256 H sequences x 20,000 rows x 2) with the true targets
on the official scored rows, overall and for the coarse tick class (half the metric weight):
  WP            : the competition metric (|y|-weighted Pearson, mean of t0 / t1)
  spread        : sd(pred) / sd(target)                       (1.0 = same width; < 1 = hedged toward the mean)
  big reach     : mean signed prediction on |y| >= 1 rows / mean |y| there   (1.0 = full size of big moves)
  big share     : % of rows with |pred| >= 1  vs  % with |y| >= 1
  big precision : of the |pred| >= 1 rows, % that are true same-sign big moves
  zero share    : % of rows with |pred| < 0.5 tick  vs  % of targets that are exactly 0
  W1            : Wasserstein-1 distance between the prediction and target distributions (target units; 0 = identical)
usage: python dist_check.py <label=pred.npy> [...]   [--png out.png]     (groups.npy is read next to each file)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
png = sys.argv[sys.argv.index("--png") + 1] if "--png" in sys.argv else None
if png in args:
    args.remove(png)
items = [a.split("=", 1) for a in args]
UNITS = np.array([0.125, 0.241, 0.469, 0.657])
cls_all = np.load(Path(__file__).resolve().parent / "folds/valid_unit_class.npy")
G = np.load(Path(items[0][1]).parent / "groups.npy")
rd = NL.SeqReader()
Ys, Ss = [], []
for g in G:
    _, Y, S = rd.read("valid", int(g))
    Ys.append(np.clip(Y, -2, 2)); Ss.append(S)
Y, S = np.stack(Ys), np.stack(Ss)
C = cls_all[G]
UNIT_ROW = np.broadcast_to(UNITS[C][:, None], S.shape)


def wp(y, p):
    out = []
    for j in range(2):
        a, b = y[:, j].astype(np.float64), p[:, j].astype(np.float64)
        w = np.abs(a); W = w.sum(); ma, mb = (w * a).sum() / W, (w * b).sum() / W
        out.append((w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum()))
    return float(np.mean(out))


def w1(a, b, n=2000):
    q = (np.arange(n) + 0.5) / n
    return float(np.mean(np.abs(np.quantile(a, q) - np.quantile(b, q))))


def stats(y, p, unit):
    yy, pp, uu = y.reshape(-1), p.reshape(-1), np.repeat(unit, 2)
    big = np.abs(yy) >= 1.0
    pbig = np.abs(pp) >= 1.0
    return dict(wp=wp(y, p), spread=float(pp.std() / yy.std()),
                reach=float((pp[big] * np.sign(yy[big])).mean() / np.abs(yy[big]).mean()),
                big_y=float(big.mean() * 100), big_p=float(pbig.mean() * 100),
                prec=float((big & (np.sign(pp) == np.sign(yy)))[pbig].mean() * 100) if pbig.any() else float("nan"),
                zero_y=float((yy == 0).mean() * 100), zero_p=float((np.abs(pp) < 0.5 * uu).mean() * 100),
                w1=w1(pp, yy))


SUBSETS = {"all classes": S, "coarse class": S & (C == 3)[:, None]}
P_all = {}
hdr = f"{'model':26s} {'WP':>7s} {'spread':>7s} {'big reach':>9s} {'big share p/y %':>16s} {'big prec %':>10s} {'zero share p/y %':>17s} {'W1':>6s}"
rows_out = {k: [] for k in SUBSETS}
for label, f in items:
    P = np.clip(np.load(f).astype(np.float32), -2, 2)
    assert np.array_equal(np.load(Path(f).parent / "groups.npy"), G), f
    P_all[label] = P
    for k, M in SUBSETS.items():
        s = stats(Y[M], P[M], UNIT_ROW[M])
        rows_out[k].append(f"{label[:26]:26s} {s['wp']:7.4f} {s['spread']:7.3f} {s['reach']:9.3f} {s['big_p']:7.1f} /{s['big_y']:6.1f} "
                           f"{s['prec']:10.1f} {s['zero_p']:8.1f} /{s['zero_y']:6.1f} {s['w1']:6.3f}")
for k in SUBSETS:
    print(f"\n== {k} ({int(SUBSETS[k].sum()):,} scored rows) ==\n{hdr}")
    print("\n".join(rows_out[k]), flush=True)

if png:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#1f2933", "#52606d", "#d9e2ec"
    COLS = ["#2f6fde", "#e8590c", "#12a150", "#9333ea", "#b45309", "#0e7490"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), dpi=130)
    edges = np.linspace(-2.0, 2.0, 161)
    mids = (edges[:-1] + edges[1:]) / 2
    for r, (k, M) in enumerate(SUBSETS.items()):
        for j in range(2):
            ax = axes[r, j]
            hy, _ = np.histogram(Y[M][:, j], bins=edges, density=True)
            ax.fill_between(mids, hy, step="mid", color="#9aa5b1", alpha=0.55, linewidth=0, label="true target")
            for c, (label, P) in zip(COLS, P_all.items()):
                hp, _ = np.histogram(P[M][:, j], bins=edges, density=True)
                ax.plot(mids, hp, drawstyle="steps-mid", color=c, linewidth=1.5, label=label)
            ax.set_yscale("log"); ax.set_ylim(1e-3, None); ax.set_xlim(-2, 2)
            ax.set_title(f"{k} - target t{j}", loc="left", fontsize=11, color=INK)
            ax.grid(True, color=GRID, linewidth=0.6); ax.set_axisbelow(True)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"):
                ax.spines[sp].set_color(GRID)
            ax.tick_params(colors=MUTED, labelsize=9)
            if r == 1:
                ax.set_xlabel("value (target units)", color=MUTED, fontsize=9)
            if j == 0:
                ax.set_ylabel("density (log scale)", color=MUTED, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle("Do the predictions cover the target distribution?  Held-out scored rows: grey = true targets, lines = model predictions",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(png)
    print(f"\nwrote {png}")
