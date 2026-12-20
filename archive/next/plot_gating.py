"""Plots for the gating / mixture-of-experts tests -> prediction_plots/gating/
  gating_scores.png      : H score of every output, separate CNN + LightGBM (left) and LightGBM on the GRU state (right)
  gating_gate.png        : how good the CNN peak gate is (precision vs rows flagged) + peak reach of each output
  gating_timeseries.png  : two H windows: target, GRU, gated experts (soft / hard) and the gate probability
Inputs: runs/cnn_lgbm_20261107/{results.json, h_preds.npz}, runs/mtp_20261106/lgbm_gate.json."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

OUT = NL.REPO / "prediction_plots" / "gating"
OUT.mkdir(parents=True, exist_ok=True)
D = NEXT / "runs" / "cnn_lgbm_20261107"
PLUM, NEUTRAL = "#9b2c8a", "#b5b3ad"
res = json.loads((D / "results.json").read_text())
lg = json.loads((NEXT / "runs" / "mtp_20261106" / "lgbm_gate.json").read_text())
GRU = 0.6798


def foot(fig, text):
    fig.text(0.5, 0.012, text, ha="center", fontsize=9, color=T.INK2)


def colour(name):
    if name.startswith("LB-best") or name.startswith("GRU output"):
        return T.BLUE
    if name.startswith("GRU +"):
        return PLUM
    if "gated" in name or "mixture" in name or "switch" in name:
        return T.ORANGE
    return NEUTRAL


# ------------------------------------------------------------------------------------------------ 1. scores
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), facecolor=T.SURFACE)
for ax, items, title in (
        (axes[0], list(res["results"].items()), "separate 1D CNN + LightGBM (trained on R)"),
        (axes[1], list(lg["res"].items()), "LightGBM gate on the GRU's hidden state (cross-fit on H)")):
    names = [k for k, _ in items]
    vals = np.array([v for _, v in items])
    yy = np.arange(len(items))[::-1]
    ax.barh(yy, vals - 0.5, left=0.5, color=[colour(nm) for nm in names], height=0.66, zorder=3)
    for y_, v, nm in zip(yy, vals, names):
        ref = nm.startswith("LB-best") or nm.startswith("GRU output")
        ax.text(v + 0.002, y_, f"{v:.4f}" + ("" if ref else f" ({v - GRU:+.4f})"), va="center", fontsize=8.5, color=T.INK)
    ax.axvline(GRU, color=T.BLUE, lw=1.2, ls=(0, (4, 3)))
    ax.set_yticks(yy)
    ax.set_yticklabels([nm.replace("CNN-gated LightGBM experts", "CNN-gated experts").replace(" (LB-best)", "")
                        for nm in names], fontsize=8.6)
    ax.set_xlim(0.5, 0.735)
    ax.set_xlabel("H score (official weighted Pearson)", color=T.INK2, fontsize=9)
    ax.set_title(title, loc="left", fontsize=10.5, color=T.INK)
    T.style(ax)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Blue: the LB-best GRU (dashed line 0.6798). Grey: a model on its own. Orange: gated experts. "
          "Plum: a small share of the gated experts blended into the GRU.")
fig.savefig(OUT / "gating_scores.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. gate
H = NL.heldout_groups()
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
z = np.load(D / "h_preds.npz")
G = z["G"].astype(np.float32)
Yc = np.clip(Y, -2, 2)
m3 = np.broadcast_to(M[..., None], Y.shape)
big = (np.abs(Yc) >= 1)[m3]
g = G[m3]
order = np.argsort(-g)
cum = np.cumsum(big[order])
k = np.arange(1, len(g) + 1)
fr = k / len(g)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
ax = axes[0]
sel = np.unique(np.r_[np.geomspace(1, len(g), 400).astype(int) - 1])
ax.plot(100 * fr[sel], 100 * cum[sel] / k[sel], color=T.ORANGE, lw=2.2, label="CNN gate: rows ranked by its peak probability",
        zorder=3)
ax.axhline(100 * big.mean(), color=T.MUTED, lw=1, ls=(0, (4, 3)))
ax.text(60, 100 * big.mean() + 1.2, f"base rate: {100 * big.mean():.0f}% of scored rows are peaks", fontsize=8.5,
        color=T.INK2, ha="center")
f05 = (g > 0.5).mean()
p05 = big[g > 0.5].mean()
pts = ((100 * f05, 100 * p05, "CNN gate > 0.5", T.ORANGE),
       (8, 56, "gate on the GRU state > 0.5", T.BLUE),
       (10, 55, "look-alike memory, top 10%", PLUM))
offs = {"CNN gate > 0.5": (10, 8), "gate on the GRU state > 0.5": (-10, 12), "look-alike memory, top 10%": (10, -16)}
for x_, y_, lab, col in pts:
    ax.scatter([x_], [y_], color=col, s=55, zorder=4)
    ox, oy = offs[lab]
    ax.annotate(lab, (x_, y_), xytext=(ox, oy), textcoords="offset points", fontsize=8.6, color=T.INK,
                ha="right" if ox < 0 else "left")
ax.set_xscale("log")
ax.set_xlim(0.1, 100)
ax.set_ylim(0, 100)
ax.set_xticks([0.1, 0.3, 1, 3, 10, 30, 100])
ax.set_xticklabels(["0.1", "0.3", "1", "3", "10", "30", "100"])
ax.set_xlabel("share of scored rows the gate flags as peaks (%)", color=T.INK2, fontsize=9)
ax.set_ylabel("share of flagged rows that really are peaks (%)", color=T.INK2, fontsize=9)
ax.set_title("how well a gate can spot peak rows", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
ax = axes[1]
reach = res["reach"]
rows = [("GRU (LB-best)", reach["GRU"], T.BLUE), ("1D CNN alone", reach["CNN"], NEUTRAL),
        ("LightGBM alone", reach["LightGBM"], NEUTRAL), ("CNN-gated experts, soft", reach["gated soft"], T.ORANGE),
        ("CNN-gated experts, hard 0.5", reach["gated hard 0.5"], T.ORANGE),
        ("GRU-state gate, soft", 0.37, T.ORANGE), ("GRU-state gate, hard 0.5", 0.32, T.ORANGE)]
yy = np.arange(len(rows))[::-1]
ax.barh(yy, [r[1] for r in rows], color=[r[2] for r in rows], height=0.62, zorder=3)
for y_, r in zip(yy, rows):
    ax.text(r[1] + 0.008, y_, f"{r[1]:.2f}", va="center", fontsize=8.8, color=T.INK)
ax.set_yticks(yy)
ax.set_yticklabels([r[0] for r in rows], fontsize=8.8)
ax.set_xlim(0, 0.62)
ax.set_xlabel("average prediction on peak rows, as a share of the average peak", color=T.INK2, fontsize=9)
ax.set_title("how much of the peaks each output reaches", loc="left", fontsize=10.5, color=T.INK)
for a_ in axes:
    T.style(a_)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Peak row: |target| ≥ 1, scored rows of H. The CNN gate's AUC is 0.695; the gate on the GRU's hidden state 0.698.")
fig.savefig(OUT / "gating_gate.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 3. time series
P = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
S_, A_, B_ = (z[k_].astype(np.float32) for k_ in ("S", "A", "B"))
soft = G * B_ + (1 - G) * A_
hard = np.where(G > 0.5, B_, A_)
# second window: the 600-row window with the most gate firings on scored rows
best, bw = None, -1
for i in range(len(H)):
    for c in range(2):
        f_ = (G[i, :, c] > 0.5) & M[i]
        cs = np.r_[0, np.cumsum(f_)]
        s0s = np.arange(NL.WARMUP, NL.SEQ_LEN - 600, 100)
        v = cs[s0s + 600] - cs[s0s]
        j = int(np.argmax(v))
        if v[j] > bw:
            bw, best = v[j], (i, c, int(s0s[j]))
wins = [(list(H).index(88), 0, 2000), best]
fig, axes = plt.subplots(4, 1, figsize=(13, 9.4), facecolor=T.SURFACE, gridspec_kw=dict(height_ratios=[3, 1, 3, 1]),
                         sharex=False)
for w_, (i, c, s0) in enumerate(wins):
    ax, axg = axes[2 * w_], axes[2 * w_ + 1]
    r = np.arange(s0, s0 + 600)
    sc = M[i, r]
    ax.step(r, Yc[i, r, c], where="post", color=T.INK, lw=1.8, label="target", zorder=5)
    ax.plot(r, np.clip(P[i, r, c], -2, 2), color=T.BLUE, lw=1.1, label="LB-best GRU", zorder=3)
    hs = np.where(sc, np.clip(hard[i, r, c], -2, 2), np.nan)
    ss = np.where(sc, np.clip(soft[i, r, c], -2, 2), np.nan)
    ax.plot(r, ss, color=T.ORANGE, lw=0, marker=".", ms=3.2, label="CNN-gated experts, soft (scored rows)", zorder=4)
    ax.plot(r, hs, color=PLUM, lw=0, marker="x", ms=3.2, label="hard switch at 0.5 (scored rows)", zorder=4)
    ax.set_xlim(s0, s0 + 600)
    ax.set_title(f"sequence {int(H[i])}, t{c}, rows {s0:,}–{s0 + 600:,}", loc="left", fontsize=10.5, color=T.INK)
    ax.legend(loc="upper left", fontsize=8.3, frameon=False, ncol=4)
    lo = min(Yc[i, r, c].min(), np.nanmin(hs), np.nanmin(P[i, r, c]))
    hi = max(Yc[i, r, c].max(), np.nanmax(hs), np.nanmax(P[i, r, c]))
    ax.set_ylim(max(-2.1, lo - 0.3), min(2.1, hi + 0.7))
    axg.fill_between(r, 0, G[i, r, c], color=T.ORANGE, alpha=0.35, lw=0, step="post")
    axg.step(r, G[i, r, c], where="post", color=T.ORANGE, lw=1)
    pk = np.abs(Yc[i, r, c]) >= 1
    axg.fill_between(r, 0, 1, where=pk, color=T.INK, alpha=0.08, lw=0, step="post")
    axg.axhline(0.5, color=T.MUTED, lw=1, ls=(0, (4, 3)))
    axg.set_ylim(0, 1)
    axg.set_xlim(s0, s0 + 600)
    axg.set_ylabel("gate", color=T.INK2, fontsize=9)
    axg.text(s0 + 5, 0.88, "CNN peak probability (orange) · grey band: target is a peak", fontsize=8.3, color=T.INK2, va="top")
    for a_ in (ax, axg):
        T.style(a_)
axes[-1].set_xlabel("row", color=T.INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Top: the window used on the other tabs. Bottom: the H window where the CNN gate fires most often on scored rows. "
          "Gated outputs are drawn on scored rows only (where they were computed).")
fig.savefig(OUT / "gating_timeseries.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)
print("wrote gating_scores.png gating_gate.png gating_timeseries.png | windows",
      [(int(H[w[0]]), w[1], w[2]) for w in wins], f"| gate > 0.5: flags {100 * f05:.1f}%, precision {100 * p05:.0f}%")
