"""Plots for the 'Why coarse fails' page tab (2026-11-09). CPU only, no inference.
  whycoarse_direction.png : direction AUC of the predicted move on SMALL vs BIG moves, per tick class (all valid,
                            LB-best pretrain e7 predictions = out-of-sample; scratchpad coarse_audit/pre7_valid_pred.npy)
  whycoarse_oracle.png    : class WP now vs with the TRUE direction / size / spread swapped in (coarse_audit/why.py output)
  whycoarse_fix.png       : total H gain when a fraction of the wrong-direction coarse rows is corrected, big moves only vs
                            1-tick moves only (coarse_audit/sens.py output, LB-best ft e2 on H), with the gap to #10
Move m = (t0 - t1) / 2 (where the future price sits vs the quotes); its sign is the direction.
usage: python plot_whycoarse.py PRE7_PRED.npy"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
from plot_top3 import BLUE, ORANGE, AQUA, INK, INK2, MUTED, GRID, SURFACE, style  # noqa: E402

OUT = NL.REPO / "prediction_plots" / "whycoarse"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = ["fine\n(0.125)", "u 0.241", "u 0.469", "coarse\n(0.657)"]


def auc(lab, score):
    lab = np.asarray(lab, bool); score = np.asarray(score, np.float64)
    o = np.argsort(score, kind="mergesort"); sc, lb = score[o], lab[o]
    _, start = np.unique(sc, return_index=True)
    gn = np.add.reduceat((~lb).astype(float), start); gp = np.add.reduceat(lb.astype(float), start)
    return float((gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (gp.sum() * gn.sum()))


# ---------------------------------------------------------------- figure 1: direction on small vs big moves
vc = NL.valid_classes()
Yc = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r"); Mc = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
Pm = np.load(sys.argv[1], mmap_mode="r")
rows = []
for c in range(4):
    U = NL.UNITS[c]; Ys, Ps = [], []
    for g in np.flatnonzero(vc == c)[:300]:
        m = np.asarray(Mc[g]).astype(bool)
        Ys.append(np.asarray(Yc[g], np.float64)[m]); Ps.append(np.asarray(Pm[g], np.float64)[m])
    Y, P = np.concatenate(Ys), np.concatenate(Ps)
    mt = np.round((Y[:, 0] - Y[:, 1]) / U); mh = (P[:, 0] - P[:, 1]) / 2
    nz = mt != 0
    q70 = float(np.quantile(np.abs(mt[nz]), 0.7))
    lo, hi = (1, 4) if c == 3 else (q70 - 1, q70)          # non-coarse: small = the rest, big = top ~30%
    small, big = nz & (np.abs(mt) <= lo), np.abs(mt) >= hi
    yc = np.clip(Y, -2, 2); w = (np.abs(yc[:, 0]) + np.abs(yc[:, 1])) / 2
    rows.append(dict(small=auc(mt[small] > 0, mh[small]), big=auc(mt[big] > 0, mh[big]),
                     acc_s=np.mean(np.sign(mh[small]) == np.sign(mt[small])), acc_b=np.mean(np.sign(mh[big]) == np.sign(mt[big])),
                     wb=w[big].sum() / w.sum(), lo=lo, hi=hi))
    print(f"class {c}: small (<= {lo:.0f} ticks) AUC {rows[-1]['small']:.3f} right {rows[-1]['acc_s']:.3f} | "
          f"big (>= {hi:.0f} ticks) AUC {rows[-1]['big']:.3f} right {rows[-1]['acc_b']:.3f}, {rows[-1]['wb']:.0%} of class weight")

fig, ax = plt.subplots(figsize=(11.5, 5.2), facecolor=SURFACE)
style(ax); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.grid(False, axis="x")
x = np.arange(4)
for j, (key, col, lab) in enumerate((("small", AQUA, "small moves"), ("big", BLUE, "big moves (most of the weight)"))):
    xs = x + (-0.12 if j == 0 else 0.12)
    ax.plot(xs, [r[key] for r in rows], "o", ms=10, color=col, mec=SURFACE, mew=2, zorder=3, label=lab, ls="none")
    for xi, r in zip(xs, rows):
        ax.annotate(f"{r[key]:.2f}", (xi, r[key]), xytext=(0, 9), textcoords="offset points", ha="center",
                    fontsize=9, color=INK2)
for xi, r in zip(x, rows):
    ax.plot([xi - 0.12, xi + 0.12], [r["small"], r["big"]], color=MUTED, lw=1.0, zorder=2)
ax.set_xticks(x)
ax.set_xticklabels([f"{n}\nbig moves = {r['wb']:.0%} of weight" for n, r in zip(NAMES, rows)], color=INK2, fontsize=9.5)
ax.set_ylim(0.75, 1.0); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("direction AUC of the predicted move", color=INK2, fontsize=9.5)
ax.set_title("Big moves are easy to call on fine ticks and as hard as 1-tick moves on coarse ticks", loc="left",
             fontsize=11.5, color=INK)
ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK)
fig.text(0.5, 0.01, "Validation sequences (300 per class), the 0.66505 model's pretrain (never trained on validation).\n"
         "Big = top ~30% of move sizes, small = the rest; coarse: big = the (+k, -3) / (-3, +k) holds, small = 1-tick holds.",
         ha="center", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "whycoarse_direction.png", dpi=130, facecolor=SURFACE); plt.close(fig)

# ---------------------------------------------------------------- figure 2: oracle swaps (coarse_audit/why.py, 300 seqs/class)
ORA = {"now": [0.804, 0.776, 0.728, 0.435], "size": [0.855, 0.813, 0.749, 0.443], "dir": [0.891, 0.892, 0.875, 0.767]}
fig, ax = plt.subplots(figsize=(11.5, 5.0), facecolor=SURFACE)
style(ax); ax.grid(True, axis="y", color=GRID, lw=0.6); ax.grid(False, axis="x")
for j, (key, col, lab) in enumerate((("now", INK2, "model as it is"), ("size", AQUA, "true move SIZE swapped in"),
                                     ("dir", ORANGE, "true move DIRECTION swapped in"))):
    xs = x + (j - 1) * 0.16
    ax.plot(xs, ORA[key], "o", ms=10, color=col, mec=SURFACE, mew=2, zorder=3, label=lab, ls="none")
    for xi, v in zip(xs, ORA[key]):
        ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=9, color=INK2)
ax.set_xticks(x); ax.set_xticklabels(NAMES, color=INK2, fontsize=9.5)
ax.set_ylim(0.4, 0.95); ax.set_xlim(-0.5, 3.5)
ax.set_ylabel("WP of the tick class", color=INK2, fontsize=9.5)
ax.set_title("Coarse: knowing the direction is worth +0.33, knowing the size +0.01", loc="left", fontsize=11.5, color=INK)
ax.legend(loc="lower left", frameon=False, fontsize=9.5, labelcolor=INK)
fig.text(0.5, 0.01, "Each prediction split into a move part (t0 - t1) and a spread part (t0 + t1); one part replaced by the "
         "truth (scaled to the model's size), the rest kept. True spread: no gain in any class.", ha="center", fontsize=8.5,
         color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "whycoarse_oracle.png", dpi=130, facecolor=SURFACE); plt.close(fig)

# ---------------------------------------------------------------- figure 3: fixing wrong coarse direction calls (sens.py)
f = [0, 0.05, 0.1, 0.2, 0.3, 0.5]
big = [0, 0.0039, 0.0079, 0.0157, 0.0234, 0.0390]
small = [0, 0.0000, 0.0000, 0.0001, 0.0001, 0.0002]
fig, ax = plt.subplots(figsize=(11.5, 5.0), facecolor=SURFACE)
style(ax); ax.grid(True, axis="y", color=GRID, lw=0.6)
ax.plot(np.array(f) * 100, big, color=BLUE, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label="big coarse moves fixed")
ax.plot(np.array(f) * 100, small, color=AQUA, lw=2, marker="o", ms=7, mec=SURFACE, mew=1.5, label="1-tick coarse moves fixed")
ax.axhline(0.0071, color=ORANGE, lw=1.2, ls=(0, (5, 3)))
ax.annotate("gap to #10 on the leaderboard (+0.0071)", (50, 0.0071), xytext=(-4, 5), textcoords="offset points",
            ha="right", fontsize=9, color=INK2)
ax.annotate("+0.0079 at 10%", (10, 0.0079), xytext=(8, -14), textcoords="offset points", fontsize=9, color=INK2)
ax.set_xlabel("share of the model's WRONG direction calls on coarse rows that are corrected (%)", color=INK2, fontsize=9.5)
ax.set_ylabel("gain in total H score", color=INK2, fontsize=9.5)
ax.set_title("Correcting 1 in 10 wrong calls on big coarse moves closes the gap to the top 10", loc="left",
             fontsize=11.5, color=INK)
ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK)
fig.text(0.5, 0.01, "0.66505 model on the 256 held-out sequences; corrected rows chosen at random (5 seeds), only the sign "
         "of the predicted move flipped. Coarse direction AUC 0.814 -> 0.833 at 10%.", ha="center", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "whycoarse_fix.png", dpi=130, facecolor=SURFACE); plt.close(fig)
print(OUT)
