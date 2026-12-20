"""Plot the A4 training label against the true target (2026-11-09).
A4: yt = 0.15 * G3(y) + 0.85 * L, y = clip(true target, +-2), G3 = two-sided Gaussian (sigma 3 rows) along the sequence,
L = 0.5 * clip(causal teacher) + 0.5 * clip(look-ahead teacher) (the 0.66505 model's label). Training sequences only
(labels exist for train). One sequence per tick class: the median sequence by |y| weight among the first 3,000 train
sequences of that class; the 400-row window with the most |y| weight.
Writes prediction_plots/txlabels/tx_a4_labels.png and prints per-class label statistics on 256 train sequences.
usage: python plot_tx_labels.py"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
from plot_top3 import BLUE, ORANGE, INK, INK2, MUTED, SURFACE, C_TARGET, style, best_window  # noqa: E402

OUT = NL.REPO / "prediction_plots" / "txlabels"; OUT.mkdir(parents=True, exist_ok=True)
C = np.load(HERE / "labels" / "trainBig2_causal_mean.npy", mmap_mode="r")
LA = np.load(HERE / "labels" / "trainLA_LAe2e_la.npy", mmap_mode="r")
A4 = np.load(HERE / "labels" / "trainTX_s3a15.npy", mmap_mode="r")
tcls = np.load(HERE / "folds" / "train_unit_class.npy")
pf = pq.ParquetFile(str(NL.TRAIN_PQ))
NAMES = {0: "fine tick (u 0.125)", 1: "u 0.241", 2: "u 0.469", 3: "coarse tick (u 0.657)"}


def load(g):
    tb = pf.read_row_group(int(g), columns=NL.TARGET_COLUMNS)
    y = np.clip(np.column_stack([tb[c].to_numpy() for c in NL.TARGET_COLUMNS]).astype(np.float32), -2, 2)
    L = 0.5 * np.clip(np.asarray(C[g], np.float32), -2, 2) + 0.5 * np.clip(np.asarray(LA[g], np.float32), -2, 2)
    return y, L, gaussian_filter1d(y, 3.0, axis=0, mode="nearest"), np.asarray(A4[g], np.float32)


def wcorr(a, b, w):
    ma, mb = (w * a).sum() / w.sum(), (w * b).sum() / w.sum()
    return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())


# per-class statistics on 64 train sequences per class (|y|-weighted correlation with the true target; movement =
# mean |row-to-row change| relative to the target's)
rng = np.random.default_rng(0)
print("per class, 64 train seqs: corr with true target (teacher L / smoothed truth G3 / A4) | movement vs target")
stats = {}
for c in range(4):
    gs = rng.choice(np.flatnonzero(tcls[:10607] == c), 64, replace=False)
    acc = np.zeros((3, 2)); n = 0
    for g in gs:
        y, L, G, A = load(g)
        w = np.abs(y[NL.WARMUP:]).ravel()
        if w.sum() == 0:
            continue
        mv = np.abs(np.diff(y[NL.WARMUP:], axis=0)).mean()
        for i, s in enumerate((L, G, A)):
            acc[i, 0] += wcorr(s[NL.WARMUP:].ravel(), y[NL.WARMUP:].ravel(), w)
            acc[i, 1] += np.abs(np.diff(s[NL.WARMUP:], axis=0)).mean() / max(mv, 1e-9)
        n += 1
    stats[c] = acc / n
    print(f"  {NAMES[c]:22s} corr {stats[c][0, 0]:.3f} / {stats[c][1, 0]:.3f} / {stats[c][2, 0]:.3f} | movement "
          f"{stats[c][0, 1]:.2f}x / {stats[c][1, 1]:.2f}x / {stats[c][2, 1]:.2f}x")

# one sequence per class: median |y| weight among the first 3,000 train sequences of that class
picks = []
for c in range(4):
    gs = np.flatnonzero(tcls[:3000] == c)[:40]
    wts = []
    for g in gs:
        tb = pf.read_row_group(int(g), columns=NL.TARGET_COLUMNS)
        wts.append(np.abs(np.clip(np.column_stack([tb[k].to_numpy() for k in NL.TARGET_COLUMNS]), -2, 2)).sum())
    picks.append(int(gs[np.argsort(wts)[len(wts) // 2]]))

fig, axes = plt.subplots(4, 2, figsize=(17, 15), facecolor=SURFACE)
W = 400
for row, g in enumerate(picks):
    y, L, G, A = load(g)
    s = best_window(y, np.ones(len(y), bool) & (np.arange(len(y)) >= NL.WARMUP), W)
    x = np.arange(s, s + W)
    for k in range(2):
        ax = axes[row, k]; style(ax)
        ax.step(x, y[s:s + W, k], where="mid", color=C_TARGET, lw=2.0, zorder=3)
        ax.plot(x, G[s:s + W, k], color=MUTED, lw=1.2, ls=(0, (4, 2.5)), zorder=4)
        ax.plot(x, L[s:s + W, k], color=BLUE, lw=1.3, zorder=5)
        ax.plot(x, A[s:s + W, k], color=ORANGE, lw=1.5, zorder=6)
        ax.axhline(0, color=MUTED, lw=0.6, zorder=1)
        ax.set_title(f"train seq {g} · {NAMES[tcls[g]]} · t{k}", loc="left", fontsize=10, color=INK)
        ax.set_xlim(s, s + W - 1)
        if row == 3:
            ax.set_xlabel("row (step)", color=INK2, fontsize=9)
        if k == 0:
            ax.set_ylabel("value", color=INK2, fontsize=9)
handles = [Line2D([], [], color=C_TARGET, lw=2.0, drawstyle="steps-mid", label="true target (clipped ±2)"),
           Line2D([], [], color=MUTED, lw=1.2, ls=(0, (4, 2.5)), label="smoothed truth G3 (Gaussian, σ 3 rows)"),
           Line2D([], [], color=BLUE, lw=1.3, label="teacher label L = ½ causal + ½ look-ahead (the 0.66505 label)"),
           Line2D([], [], color=ORANGE, lw=1.5, label="A4 label = 0.15 · G3 + 0.85 · L")]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10.5, labelcolor=INK,
           bbox_to_anchor=(0.5, 0.995))
fig.suptitle("A4 training label vs the true target: one training sequence per tick class, 400-row window with the most "
             "target weight", y=0.945, fontsize=12.5, color=INK)
fig.text(0.5, 0.004, "Labels are training-only, so the two-sided smoothing may read later rows. A4 moves the teacher label "
         "15% of the way toward the smoothed truth.", ha="center", fontsize=9, color=INK2)
fig.tight_layout(rect=(0, 0.02, 1, 0.93))
fig.savefig(OUT / "tx_a4_labels.png", dpi=130, facecolor=SURFACE); plt.close(fig)
print("picked train seqs:", picks, "->", OUT / "tx_a4_labels.png")
