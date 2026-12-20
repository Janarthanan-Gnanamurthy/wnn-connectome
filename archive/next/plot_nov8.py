"""Plots for the Nov 7-8 rounds (depth, engine3 int8, stronger labels, TD(lambda), 3x384 blocks) -> prediction_plots/nov8/
  nov8_lb.png      : every leaderboard upload in order, the running best, and the #10 / #1 scores
  nov8_fit.png     : the gap analysis: train fit (training loss vs the TRUE targets) against the LB score (left) and H (right)
  nov8_curves.png  : H by epoch, pretrain and fine-tune, for the label runs (top) and the 3x384 block runs (bottom)
  nov8_runtime.png : platform run time per upload, fp16 vs int8 engine, against the 60-minute limit"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

OUT = NL.REPO / "prediction_plots" / "nov8"
OUT.mkdir(parents=True, exist_ok=True)
R = NEXT / "runs"
DPI = 130
BEST_C = T.INK                       # the current LB-best in ink everywhere


def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None


def rows(run):
    if run is None:
        return []
    if (run / "metrics.jsonl").exists():
        rr = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    elif (run / "summary.json").exists():
        rr = json.loads((run / "summary.json").read_text()).get("history", [])
    else:
        return []
    return [r for r in rr if "epoch" in r and "wp" in r and not r.get("dry_run")]


def curve(run):
    rr = rows(run)
    return (np.array([r["epoch"] for r in rr]), np.array([r["wp"] for r in rr])) if rr else None


def fit(run):
    rr = rows(run)
    return rr[-1]["train_loss"]["hard_corr"] if rr else None


def foot(fig, text, y=0.012):
    fig.text(0.5, y, text, ha="center", fontsize=9, color=T.INK2)


# ------------------------------------------------------------------------------------------------ 1. leaderboard history
LB = [("10-26", "2×128 joint (epoch5)", 0.65662), ("10-26", "2×128 EMA ckbest", 0.65605),
      ("10-26", "2×128 + valid fine-tune", 0.65765), ("10-27", "2×128 distilled (D1)", 0.65980),
      ("10-27", "2×256 distilled", 0.66235), ("10-27", "2×256 all-valid ft", 0.66156),
      ("10-28", "2-model blend", 0.66220), ("10-28", "2×256 all-valid ft lr 5e-5", 0.66135),
      ("11-05", "2×128 hypersphere 13 ep", 0.65554), ("11-05", "your g256p", 0.65475),
      ("11-06", "2×256 chunk 2000", 0.6595), ("11-07", "3×256", 0.66366), ("11-07", "4×256", 0.66435),
      ("11-07", "3×256, 12-ep pretrain", 0.66194), ("11-08", "3×320 + new labels", 0.66505),
      ("11-08", "4×256 int8", 0.66431), ("11-08", "4×256 + new labels", 0.66439),
      ("11-08", "3×320 + TD97 labels", 0.66453)]
fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=T.SURFACE)
T.style(ax)
x = np.arange(1, len(LB) + 1)
y = np.array([v for _, _, v in LB])
run_best = np.maximum.accumulate(y)
ax.step(x, run_best, where="post", color=T.BLUE, lw=2, label="running best", zorder=2)
new_best = np.r_[True, y[1:] > run_best[:-1]]
ax.scatter(x[~new_best], y[~new_best], s=64, color=T.MUTED, edgecolor=T.SURFACE, lw=2, zorder=3, label="upload (not a new best)")
ax.scatter(x[new_best], y[new_best], s=90, color=T.BLUE, edgecolor=T.SURFACE, lw=2, zorder=4, label="new best")
for xi, (d, lab, v), nb in zip(x, LB, new_best):
    if nb or lab.startswith(("3×256, 12", "2×128 hypersphere", "your g256p", "3×320 + TD97")):
        ax.annotate(f"{lab}\n{v:.5f}", (xi, v), textcoords="offset points", xytext=(0, 10 if nb else -26),
                    ha="center", fontsize=7.6, color=T.INK if nb else T.INK2)
for v, lab in ((0.67211, "#10 on the leaderboard  0.67211"), (0.67627, "#1  0.67627")):
    ax.axhline(v, color=T.INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(len(LB) + 0.4, v, lab, va="center", ha="right", fontsize=8, color=T.INK2,
            bbox=dict(facecolor=T.SURFACE, edgecolor="none", pad=1.5))
ax.set_xticks(x)
ax.set_xticklabels([d for d, _, _ in LB], fontsize=7.5)
ax.set_xlim(0.3, len(LB) + 0.7)
ax.set_ylim(0.652, 0.6785)
ax.set_xlabel("upload (date)", color=T.INK2, fontsize=9)
ax.set_ylabel("public leaderboard score", color=T.INK2, fontsize=9)
ax.set_title("Every leaderboard upload since Oct 26", fontsize=10, color=T.INK, loc="left")
ax.legend(fontsize=8, frameon=False, loc="upper left")
foot(fig, "Every new best since Oct 27 added pretrain capacity (width or depth); uploads that fit the validation period harder "
          "(longer / all-valid fine-tunes, long training) all scored below the best.")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "nov8_lb.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. fit vs LB / H
OLD = [("2×256", "D256_s42", 0.66235), ("3×256", "D256L3_s42", 0.66366), ("4×256", "D256L4_s42", 0.66435)]
NEW = [("4×256", "DBT_L4H256_s42", 0.66439), ("3×320", "DBT_L3H320_s42", 0.66505)]
LONG = ("3×256, 12 ep", "D256L3e12_s42", 0.66194)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), facecolor=T.SURFACE)
ax = axes[0]; T.style(ax)
for series, col, lab in ((OLD, T.ORANGE, "old labels, 7-epoch pretrain"), (NEW, T.AQUA, "new labels, 7-epoch pretrain")):
    pts = [(fit(latest(p)), lb, n) for n, p, lb in series]
    fx, fy = [a for a, _, _ in pts], [b for _, b, _ in pts]
    ax.plot(fx, fy, color=col, lw=2, marker="o", ms=8, mec=T.SURFACE, mew=2, label=lab, zorder=3)
    for a, b, n in pts:
        ax.annotate(f"{n}  {b:.5f}", (a, b), textcoords="offset points", xytext=(8, -4), fontsize=8, color=T.INK)
f12 = fit(latest(LONG[1]))
ax.scatter([f12], [LONG[2]], marker="X", s=110, color=T.MAGENTA, edgecolor=T.SURFACE, lw=1.5, zorder=4,
           label="old labels, 12-epoch pretrain (overfit)")
ax.annotate(f"{LONG[0]}  {LONG[2]:.5f}", (f12, LONG[2]), textcoords="offset points", xytext=(8, -4), fontsize=8, color=T.INK)
ftd = fit(latest("DTD_TD97_s42"))
ax.scatter([ftd], [0.66453], marker="D", s=80, color=T.BLUE, edgecolor=T.SURFACE, lw=1.5, zorder=4,
           label="new causal + TD97 labels (predicted ≤ best: held)")
ax.annotate("3×320 TD97  0.66453", (ftd, 0.66453), textcoords="offset points", xytext=(8, -4), fontsize=8, color=T.INK)
ax.invert_xaxis()
ax.set_xlabel("train fit: training loss vs the true targets at the last pretrain epoch  (→ fits train better)",
              color=T.INK2, fontsize=8.6)
ax.set_ylabel("public leaderboard score", color=T.INK2, fontsize=9)
ax.set_title("More capacity → better train fit → higher leaderboard", fontsize=10, color=T.INK, loc="left")
ax.legend(fontsize=7.8, frameon=False, loc="upper left")

ax = axes[1]; T.style(ax)
PTS = [("2×256", "D256_s42", T.BLUE, "o"), ("3×256", "D256L3_s42", T.BLUE, "o"), ("4×256", "D256L4_s42", T.BLUE, "o"),
       ("4×256 new labels", "DBT_L4H256_s42", T.BLUE, "o"), ("3×320 (LB-best)", "DBT_L3H320_s42", BEST_C, "*"),
       ("3×256 12 ep", "D256L3e12_s42", T.MAGENTA, "X"),
       ("3×384 residual 0.1", "DBLK_RS384_s42", T.ORANGE, "v"), ("3×384 residual 1.0", "DBLK_RSI1_s42", T.ORANGE, "^"),
       ("3×384 low-rank gate", "DBLK_LG384_s42", T.YELLOW, "v"), ("3×384 low-rank + dropout 0.2", "DBLK_LGD2_s42", T.YELLOW, "^"),
       ("3×320 TD97", "DTD_TD97_s42", T.AQUA, "D"), ("3×384 plain TD97", "DTD_W384T_s42", T.AQUA, "s")]
OFFS = {"4×256 new labels": (-9, 7, "right"), "3×384 low-rank + dropout 0.2": (9, 7, "left"),
        "3×320 (LB-best)": (10, -11, "left"), "3×384 residual 1.0": (-9, -13, "right")}
for n, p, col, mk in PTS:
    run = latest(p); rr = rows(run)
    if not rr:
        continue
    fx, hy = rr[-1]["train_loss"]["hard_corr"], rr[-1]["wp"]
    ax.scatter([fx], [hy], marker=mk, s=150 if mk == "*" else 70, color=col, edgecolor=T.SURFACE, lw=1.5, zorder=4)
    dx, dy, ha = OFFS.get(n, (7, 3, "left"))
    ax.annotate(n, (fx, hy), textcoords="offset points", xytext=(dx, dy), ha=ha, fontsize=7.4,
                color=T.INK, fontweight="bold" if mk == "*" else "normal")
ax.invert_xaxis()
ax.set_ylim(0.6735, 0.6785)
ax.set_xlabel("train fit (→ fits train better)", color=T.INK2, fontsize=8.6)
ax.set_ylabel("H score after the pretrain (256 held-out valid seqs)", color=T.INK2, fontsize=9)
ax.set_title("H stays at ~0.676–0.677 whatever the train fit", fontsize=10, color=T.INK, loc="left")
leg = [Line2D([], [], marker="o", ls="", color=T.BLUE, label="highway, 7 epochs"),
       Line2D([], [], marker="*", ls="", color=BEST_C, ms=11, label="LB-best 3×320"),
       Line2D([], [], marker="X", ls="", color=T.MAGENTA, label="12 epochs"),
       Line2D([], [], marker="^", ls="", color=T.ORANGE, label="3×384 residual (v round 1, ^ round 2)"),
       Line2D([], [], marker="^", ls="", color=T.YELLOW, label="3×384 low-rank gate (v round 1, ^ round 2)"),
       Line2D([], [], marker="D", ls="", color=T.AQUA, label="TD97 labels")]
ax.legend(handles=leg, fontsize=7.6, frameon=False, loc="lower left")
foot(fig, "Train fit = 1 − chunk Pearson against the true targets on the training rows (epoch average, with dropout).\n"
          "Within each label set the leaderboard rose with train fit; the 12-epoch model fit train best and lost (it memorised); "
          "H barely moved for any of them.", y=0.01)
fig.tight_layout(rect=(0, 0.07, 1, 1))
fig.savefig(OUT / "nov8_fit.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 3. curves
BEST = ("3×320 highway (LB-best 0.66505)", "DBT_L3H320_s42", "ftDBT_L3H320_H", BEST_C, "-", "*")
ROWS = [("Label runs (3×320 unless noted)", [BEST,
         ("TD97 look-ahead labels", "DTD_TD97_s42", "ftDTD_TD97_H", T.AQUA, "-", "D"),
         ("50/50 look-ahead + TD97", "DTD_TDMIX_s42", "ftDTD_TDMIX_H", T.YELLOW, "-", "o"),
         ("4×256, new labels (LB 0.66439)", "DBT_L4H256_s42", "ftDBT_L4H256_H", T.BLUE, (0, (4, 2)), "o"),
         ("3×384 plain + TD97", "DTD_W384T_s42", "ftDTD_W384T_H", T.MAGENTA, (0, (1, 2)), "s")]),
        ("3×384 blocks (same labels as the LB-best)", [BEST,
         ("residual, scale init 0.1", "DBLK_RS384_s42", "ftDBLK_RS384_H", T.ORANGE, (0, (4, 2)), "v"),
         ("residual, scale init 1.0", "DBLK_RSI1_s42", "ftDBLK_RSI1_H", T.ORANGE, "-", "^"),
         ("low-rank gate", "DBLK_LG384_s42", "ftDBLK_LG384_H", T.AQUA, (0, (4, 2)), "v"),
         ("low-rank gate, dropout 0.2", "DBLK_LGD2_s42", "ftDBLK_LGD2_H", T.AQUA, "-", "^")])]
fig, axes = plt.subplots(2, 2, figsize=(13, 10.2), facecolor=T.SURFACE)
for r, (rtitle, items) in enumerate(ROWS):
    for c, (stage, idx) in enumerate((("pretrain (train data, soft labels)", 1), ("fine-tune on R (epoch 2 is packaged)", 2))):
        ax = axes[r, c]; T.style(ax)
        for lab, pp, fp, col, ls, mk in items:
            cv = curve(latest(pp if idx == 1 else fp))
            if cv is None:
                continue
            best = col == BEST_C
            ax.plot(cv[0], cv[1], color=col, ls=ls, marker=mk, ms=7 if best else 5, lw=2.4 if best else 1.6,
                    label=lab, zorder=5 if best else 3)
        if idx == 2:
            ax.axvline(2, color=T.MUTED, lw=1, ls=(0, (2, 3)), zorder=1)
            ax.set_ylim(0.655, 0.6825)
        else:
            ax.set_ylim(0.6685, 0.6785)
        ax.set_title(f"{rtitle}: {stage}", fontsize=10, color=T.INK, loc="left")
        ax.set_xlabel("epoch", color=T.INK2, fontsize=9)
        ax.set_ylabel("H score (256 held-out seqs)", color=T.INK2, fontsize=9)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.legend(fontsize=7.6, frameon=False, loc="lower right" if idx == 1 else "lower left")
foot(fig, "Every fine-tune peaks at epoch 2–3 and then overfits; epoch 2 (dotted line) is what gets packaged. Ink = the current LB-best.",
     y=0.008)
fig.tight_layout(rect=(0, 0.025, 1, 1))
fig.savefig(OUT / "nov8_curves.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 4. runtime
RT = [("2×256 fp16 (LB 0.66235)", 27.2, "fp16"), ("3×256 fp16 (LB 0.66366)", 38.78, "fp16"),
      ("3×256 12-ep fp16", 37.35, "fp16"), ("4×256 fp16 (LB 0.66435)", 54.18, "fp16"),
      ("4×256 int8 (LB 0.66431)", 41.7, "int8"), ("4×256 new labels int8 (LB 0.66439)", 40.1, "int8"),
      ("3×320 int8 (LB 0.66505)", 42.52, "int8"), ("3×320 TD97 int8 (LB 0.66453)", 46.27, "int8")]
fig, ax = plt.subplots(figsize=(12, 4.6), facecolor=T.SURFACE)
T.style(ax)
yy = np.arange(len(RT))[::-1]
for yi, (lab, v, kind) in zip(yy, RT):
    ax.barh(yi, v, height=0.62, color=T.BLUE if kind == "int8" else T.MUTED, edgecolor=T.SURFACE, lw=2)
    ax.text(v + 0.6, yi, f"{v:.1f} min", va="center", fontsize=8.4, color=T.INK)
ax.axvline(60, color=T.INK, lw=1.2, ls=(0, (4, 3)))
ax.text(60.3, yy[0] + 0.45, "60-min limit", fontsize=8, color=T.INK2)
ax.set_yticks(yy)
ax.set_yticklabels([lab for lab, _, _ in RT], fontsize=8.4)
ax.set_xlim(0, 66)
ax.set_xlabel("platform run time on the public test set (minutes)", color=T.INK2, fontsize=9)
ax.set_title("The int8 engine: the same 4×256 model in 41.7 instead of 54.2 minutes", fontsize=10, color=T.INK, loc="left")
ax.legend(handles=[Line2D([], [], lw=8, color=T.MUTED, label="fp16 weights (engine2)"),
                   Line2D([], [], lw=8, color=T.BLUE, label="int8 weights (engine3)")], fontsize=8, frameon=False, loc="lower right")
foot(fig, "The platform runs on 1 vCPU and is limited by weight memory traffic; int8 halves the bytes per row (score unchanged: 0.66431 vs 0.66435).")
fig.tight_layout(rect=(0, 0.05, 1, 1))
fig.savefig(OUT / "nov8_runtime.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)
print("wrote", sorted(p.name for p in OUT.glob("nov8_*.png")))
