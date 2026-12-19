"""Plots for the MTP forecast-direction analysis -> prediction_plots/mtp/
  mtp_direction.png           : forecasts vs the current prediction (reversion) + what the direction explains
  mtp_confirm.png             : jump filters on the gated latch: score vs exact peaks, bad-jump share vs jump rate
  mtp_confirm_timeseries.png  : the gated latch with and without prediction-confirmed jumps on two H windows
Inputs: runs/mtp_20261106/direction_A_e3.npz + direction_frontier.json (mtp_direction2.py), the saved staircases."""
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

OUT = NL.REPO / "prediction_plots" / "mtp"
D = NEXT / "runs" / "mtp_20261106"
PLUM, NEUTRAL = "#9b2c8a", "#b5b3ad"
RAMP = ("#f4a06a", "#eb6834", "#b03e15")          # +8 / +32 / +128 (one hue, light -> dark)
H = NL.heldout_groups()
n, TT, W0 = len(H), NL.SEQ_LEN, NL.WARMUP
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
z = np.load(D / "direction_A_e3.npz")
Pc, Fc, Yc = np.clip(z["P"], -2, 2), np.clip(z["FY"], -2, 2), np.clip(Y, -2, 2)
K = (8, 32, 128)
U = np.asarray(NL.UNITS, np.float32)[NL.valid_classes()[H]][:, None, None]


def foot(fig, text):
    fig.text(0.5, 0.012, text, ha="center", fontsize=9, color=T.INK2)


def r2(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ beta
    return 1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum()


# ------------------------------------------------------------------------------------------------ 1. direction
rng = np.random.default_rng(0)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
ax = axes[0]
edges = np.linspace(-2, 2, 33)
mid = 0.5 * (edges[1:] + edges[:-1])
ax.plot([-2, 2], [-2, 2], color=T.MUTED, lw=1, ls=(0, (4, 3)), label="no change (forecast = current prediction)")
r2s = []
for j, k in enumerate(K):
    t = np.arange(W0, TT - k)
    p, f = Pc[:, t].ravel(), Fc[:, t, j].ravel()
    dy = (Yc[:, t + k] - Yc[:, t]).ravel()
    pick = rng.choice(len(p), 3_000_000, replace=False)
    p, f, dy = p[pick], f[pick], dy[pick]
    b = np.digitize(p, edges) - 1
    ok = (b >= 0) & (b < len(mid))
    cnt = np.bincount(b[ok], minlength=len(mid))
    mean_f = np.bincount(b[ok], weights=f[ok], minlength=len(mid)) / np.maximum(cnt, 1)
    keep = cnt >= 2000
    ax.plot(mid[keep], mean_f[keep], color=RAMP[j], lw=2.2, marker="o", ms=3.5, label=f"forecast {k} rows ahead")
    one = np.ones_like(p)
    r2s.append((r2(np.c_[one, p], dy), r2(np.c_[one, p, f - p], dy)))
ax.set_xlim(-2.05, 2.05)
ax.set_ylim(-2.05, 2.05)
ax.set_xlabel("current prediction p(t)", color=T.INK2, fontsize=9)
ax.set_ylabel("average forecast for row t+k", color=T.INK2, fontsize=9)
ax.set_title("the forecasts pull the prediction toward the average", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.text(0.98, 0.04, "slope 0.91 / 0.75 / 0.54 at +8 / +32 / +128 rows", transform=ax.transAxes, ha="right",
        fontsize=8.8, color=T.INK)
ax = axes[1]
xx = np.arange(len(K))
a_ = np.array(r2s)
ax.bar(xx - 0.2, a_[:, 0], width=0.36, color=NEUTRAL, label="current prediction alone (pull toward the average)", zorder=3)
ax.bar(xx + 0.2, a_[:, 1], width=0.36, color=T.ORANGE, label="+ forecast direction (forecast − prediction)", zorder=3)
for i in range(len(K)):
    ax.annotate(f"{a_[i, 1]:.3f}", (xx[i] + 0.2, a_[i, 1]), xytext=(0, 3), textcoords="offset points", ha="center",
                fontsize=8.8, color=T.INK)
    ax.annotate(f"{a_[i, 0]:.3f}", (xx[i] - 0.2, a_[i, 0]), xytext=(0, 3), textcoords="offset points", ha="center",
                fontsize=8.8, color=T.INK)
ax.set_xticks(xx)
ax.set_xticklabels([f"change over the next {k} rows" for k in K])
ax.set_ylim(0, 0.16)
ax.set_ylabel("share of the target's future change explained (R²)", color=T.INK2, fontsize=9)
ax.set_title("the direction knows a little about the future change…", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="upper left", fontsize=8.5, frameon=False)
ax.text(0.98, 0.80, "…but nothing about the current row:\nadding the forecasts to it 0.6798 → 0.6731 (cross-fit)",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.8, color=T.INK)
for a in axes:
    T.style(a)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "H, rows after warm-up, both targets, 3M sampled rows per horizon. Model: 2×256 Arm A (MTP fine-tune), epoch 3.")
fig.savefig(OUT / "mtp_direction.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. frontier
R = json.loads((D / "direction_frontier.json").read_text())
gate = sorted([r for r in R if r["kind"] == "gate"], key=lambda r: r["peaks"])
mtp = [r for r in R if r["kind"] == "mtp"]
ctl = [r for r in R if r["kind"] == "ctrl"]
mg = [float(r["name"].split("margin ")[1].rstrip(")")) for r in mtp]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
ax = axes[0]
gl = {"latch, no gate": "no gate", "gate tau 0.3 (decoding)": "gate τ 0.3", "gate tau 0.2 (decoding)": "gate τ 0.2",
      "gate learned (decoding)": "learned gate"}
ax.plot([r["peaks"] for r in gate], [r["wp"] for r in gate], color=PLUM, lw=1.6, marker="o", ms=7,
        label="gate at decoding (no filter)", zorder=3)
for r in gate:
    off = (0, -15) if r["name"] == "gate tau 0.3 (decoding)" else (7, -3)
    ax.annotate(gl[r["name"]], (r["peaks"], r["wp"]), xytext=off, textcoords="offset points", fontsize=8.5,
                color=T.INK, ha="center" if off[0] == 0 else "left")
for rs, col, mk, lab in ((mtp, T.ORANGE, "s", "τ 0.2 + jumps confirmed by the MTP forecast (+8)"),
                         (ctl, T.BLUE, "D", "τ 0.2 + jumps confirmed by the current prediction")):
    ax.plot([r["peaks"] for r in rs], [r["wp"] for r in rs], color=col, lw=2, marker=mk, ms=6, label=lab, zorder=4)
for r, m in zip(ctl, mg):
    if m in (0.0, 0.5, 1.0):
        off, ha = {0.0: ((9, -12), "left"), 0.5: ((-8, 8), "right"), 1.0: ((9, 0), "left")}[m]
        ax.annotate(f"margin {m:g}", (r["peaks"], r["wp"]), xytext=off, textcoords="offset points", ha=ha,
                    va="center", fontsize=8.3, color=T.BLUE)
ax.set_xlabel("exact peaks (share of |target| ≥ 1 rows on the right tick)", color=T.INK2, fontsize=9)
ax.set_ylabel("staircase H score", color=T.INK2, fontsize=9)
ax.set_title("score against peaks: up and to the right is better", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), fontsize=8.5, frameon=False)
ax = axes[1]
ax.scatter([r["jumps"] for r in gate], [r["bad"] for r in gate], color=PLUM, s=45, label="gate at decoding", zorder=3)
for rs, col, mk, lab in ((mtp, T.ORANGE, "s", "confirmed by the MTP forecast"),
                         (ctl, T.BLUE, "D", "confirmed by the current prediction")):
    ax.plot([r["jumps"] for r in rs], [r["bad"] for r in rs], color=col, lw=2, marker=mk, ms=6, label=lab, zorder=4)
    for r, m in zip(rs, mg):
        if m in (0.0, 0.5, 1.0):
            ax.annotate(f"{m:g}", (r["jumps"], r["bad"]), xytext=(6, 4), textcoords="offset points", fontsize=8.3,
                        color=col)
ax.set_xlabel("jumps per 1,000 rows", color=T.INK2, fontsize=9)
ax.set_ylabel("share of jumps that move away from the target (%)", color=T.INK2, fontsize=9)
ax.set_title("which jumps each filter removes (labels: margin in ticks)", loc="left", fontsize=10.5, color=T.INK)
ax.legend(loc="upper right", fontsize=8.5, frameon=False)
for a in axes:
    T.style(a)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Old latch model (ftLATCHdet, γ 2). A filtered staircase holds its level unless the reference sits on the new "
          "level's side by more than the margin. Raw regression output: 0.6798.")
fig.savefig(OUT / "mtp_confirm.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 3. time series
A = np.clip(np.load(NEXT / "runs" / "stair_20261104" / "latchconf_g2_t0.2_k0.1_H.npy").astype(np.float32), -2, 2)
Fl = A.copy()
mgt = 0.5 * U[:, 0, :]
for t in range(W0 + 1, TT):
    cur, want = Fl[:, t - 1], A[:, t]
    mv = np.abs(want - cur) > 1e-6
    ok = (np.sign(Pc[:, t] - cur) == np.sign(want - cur)) & (np.abs(Pc[:, t] - cur) > mgt)
    Fl[:, t] = np.where(mv & ~ok, cur, want)


def badj(S):
    pr = np.concatenate([S[:, :1], S[:, :-1]], 1)
    jm = np.abs(S - pr) > 1e-6
    jm[:, :W0 + 1] = False
    return jm & (np.abs(S - Yc) > np.abs(pr - Yc) + 1e-6)


ba, bf = badj(A), badj(Fl)
best, bw = None, -1
for i in range(n):
    for c in range(2):
        cs_a = np.r_[0, np.cumsum(ba[i, :, c])]
        cs_f = np.r_[0, np.cumsum(bf[i, :, c])]
        cs_m = np.r_[0, np.cumsum(M[i] & (np.abs(Yc[i, :, c]) >= 1))]
        for s0 in range(W0, TT - 600, 100):
            if cs_m[s0 + 600] - cs_m[s0] < 30:
                continue
            gain = (cs_a[s0 + 600] - cs_a[s0]) - (cs_f[s0 + 600] - cs_f[s0])
            if gain > bw:
                bw, best = gain, (i, c, s0)
gi88 = list(H).index(88)
wins = [(gi88, 0, 2000), best]
fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), facecolor=T.SURFACE)
for ax, (i, c, s0) in zip(axes, wins):
    r = np.arange(s0, s0 + 600)
    ax.plot(r, Pc[i, r, c], color=NEUTRAL, lw=0.9, label="regression output (the reference)", zorder=2)
    ax.step(r, Yc[i, r, c], where="post", color=T.INK, lw=1.8, label="target", zorder=5)
    ax.step(r, A[i, r, c], where="post", color=PLUM, lw=1.6, label="gated latch, τ 0.2", zorder=3)
    ax.step(r, Fl[i, r, c], where="post", color=T.BLUE, lw=1.6, ls=(0, (5, 2)),
            label="+ jumps confirmed by the current prediction (margin 0.5 tick)", zorder=4)
    nb_a, nb_f = int(ba[i, r, c].sum()), int(bf[i, r, c].sum())
    ax.set_title(f"sequence {int(H[i])}, t{c}, rows {s0:,}–{s0 + 600:,} · jumps away from the target: {nb_a} → {nb_f}",
                 loc="left", fontsize=10.5, color=T.INK)
    ax.set_xlim(s0, s0 + 600)
    lo, hi = min(Yc[i, r, c].min(), A[i, r, c].min()), max(Yc[i, r, c].max(), A[i, r, c].max())
    ax.set_ylim(lo - 0.35, hi + 0.75)
    ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=4)
    T.style(ax)
axes[-1].set_xlabel("row", color=T.INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.035, 1, 1))
foot(fig, "Top: the same window as the forecast plot. Bottom: the H window where the rule removes the most jumps "
          "away from the target (among windows with at least 30 scored big-target rows).")
fig.savefig(OUT / "mtp_confirm_timeseries.png", dpi=130, facecolor=T.SURFACE)
plt.close(fig)
wp_f = NL.wp_official(Y, Fl, M)["wp"]
print("wrote mtp_direction.png mtp_confirm.png mtp_confirm_timeseries.png | filtered staircase H", f"{wp_f:.4f}",
      "| windows", [(int(H[w[0]]), w[1], w[2]) for w in wins], "r2", np.round(np.array(r2s), 3).tolist())
