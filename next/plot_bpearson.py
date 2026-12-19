"""Plots for the pure batch-Pearson pretrain (bpearson.py, chain pb_chain.sh) -> prediction_plots/bpearson/
  bp_curves.png   : H score by epoch, pretrain (left) and fine-tune (right): batch-Pearson vs D1-recipe controls and G3
  bp_training.png : the loss's own progress reports during pretraining: pooled correlation with the soft-label target,
                    and the anchor (prediction sd / anchor sd, mean offset)
  bp_robust.png   : robust comparison vs the seed-matched control (gain, drop-best-3, share of sequences helped; by class)
Missing runs (still training) are skipped. Controls: seed 42 = D1, seed 43 = D2 (pod; the local C43 was stopped)."""
import json
import re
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

OUT = NL.REPO / "prediction_plots" / "bpearson"
OUT.mkdir(parents=True, exist_ok=True)
R = NEXT / "runs"
GREY = "#8a8984"
PB_C, G3_C = T.ORANGE, T.AQUA
DPI = 130


def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None


def curve(run):
    if run is None:
        return None
    if (run / "metrics.jsonl").exists():
        rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    elif (run / "summary.json").exists():                       # pod runs (D2): per-epoch history in summary.json
        rows = json.loads((run / "summary.json").read_text()).get("history", [])
    else:
        return None
    rows = [r for r in rows if "epoch" in r and "wp" in r and not r.get("dry_run")]
    return (np.array([r["epoch"] for r in rows]), np.array([r["wp"] for r in rows])) if rows else None


def foot(fig, text):
    fig.text(0.5, 0.012, text, ha="center", fontsize=9, color=T.INK2)


# ------------------------------------------------------------------------------------------------ 1. curves
PRE = [("batch Pearson, seed 42", latest("PB42"), PB_C, "-", "o"),
       ("batch Pearson, seed 43", latest("PB43"), PB_C, (0, (4, 2)), "s"),
       ("D1 recipe, seed 42 (D1)", R / "D1_s42_LAe2e_20261027_011125", GREY, "-", "o"),
       ("D1 recipe, seed 43 (local C43, stopped after epoch 3)", latest("C43"), GREY, (0, (4, 2)), "s"),
       ("G3 adapters, seed 42", latest("ADP42"), G3_C, "-", "o"),
       ("G3 adapters, seed 43", latest("ADP43"), G3_C, (0, (4, 2)), "s")]
FT = [("batch Pearson + standard ft, s42", latest("ftPB42_H"), PB_C, "-", "o"),
      ("batch Pearson + batch-Pearson ft, s42", latest("ftPB42p_H"), "#b4441b", ":", "D"),
      ("batch Pearson + standard ft, s43", latest("ftPB43_H"), PB_C, (0, (4, 2)), "s"),
      ("batch Pearson + batch-Pearson ft, s43", latest("ftPB43p_H"), "#b4441b", (0, (1, 2)), "D"),
      ("D1 recipe, seed 42 (D1)", R / "ftD1_H_hard_20261027_015623", GREY, "-", "o"),
      ("D1 recipe, seed 43 (D2)", R / "ftD2_H_20261027_035214", GREY, (0, (4, 2)), "s"),
      ("G3 adapters, seed 42", latest("ftADP42_H"), G3_C, "-", "o"),
      ("G3 adapters, seed 43", latest("ftADP43_H"), G3_C, (0, (4, 2)), "s")]
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), facecolor=T.SURFACE)
for ax, items, title in ((axes[0], PRE, "pretrain (train.parquet, soft labels), H after each epoch"),
                         (axes[1], FT, "fine-tune on R (6 epochs, lr 1e-4), H after each epoch")):
    T.style(ax)
    for lab, run, col, ls, mk in items:
        c = curve(run)
        if c is None:
            continue
        lw = 2.2 if col in (PB_C, "#b4441b") else 1.4
        ax.plot(c[0], c[1], color=col, ls=ls, marker=mk, ms=4.5, lw=lw, label=lab, zorder=4 if lw > 2 else 3)
    ax.set_title(title, fontsize=10, color=T.INK, loc="left")
    ax.set_xlabel("epoch", color=T.INK2, fontsize=9)
    ax.set_ylabel("H score (official weighted Pearson, 256 seqs)", color=T.INK2, fontsize=9)
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")
foot(fig, "Same data, labels, architecture (2x128 GRU), epochs and seeds as the D1 recipe; only the output loss of the batch-Pearson "
          "models differs. Seed 43's control is D2 (pod run of the D1 recipe).")
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(OUT / "bp_curves.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 2. training reports
pat = re.compile(r"1 - pooled rho t0 ([\d.]+) t1 ([\d.]+) \| pred sd / anchor sd t0 ([\d.]+) t1 ([\d.]+) \| "
                 r"mean offset \(target sds\) t0 ([+-][\d.]+) t1 ([+-][\d.]+)")
fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), facecolor=T.SURFACE)
for ax in axes:
    T.style(ax)
chunks_per_epoch = 332 * 20
for seed, ls in ((42, "-"), (43, (0, (4, 2)))):
    log = R / "pb_20261107" / f"PB{seed}_pre.log"
    if not log.exists():
        continue
    v = np.array([[float(x) for x in m.groups()] for m in pat.finditer(log.read_text(errors="ignore"))])
    if not len(v):
        continue
    x = np.arange(1, len(v) + 1) * 2000 / chunks_per_epoch
    for k, col in ((0, PB_C), (1, "#b4441b")):
        axes[0].plot(x, 1 - v[:, k], color=col, ls=ls, lw=2, label=f"t{k}, seed {seed}")
        axes[1].plot(x, v[:, 2 + k], color=col, ls=ls, lw=2, label=f"t{k}, seed {seed}")
axes[0].set_title("pooled correlation with the soft-label target (training rows)", fontsize=10, color=T.INK, loc="left")
axes[1].set_ylabel("prediction sd / anchor sd", color=T.INK2, fontsize=9)
axes[0].set_ylabel("pooled weighted Pearson over the last ~20 chunks", color=T.INK2, fontsize=9)
axes[1].axhline(1.0, color=T.INK2, lw=1, ls=(0, (3, 3)))
axes[1].set_title("the anchor: prediction sd / anchor sd (1.0 = the scale an MSE model has)", fontsize=10,
                  color=T.INK, loc="left")
for ax in axes:
    ax.set_xlabel("pretraining epochs", color=T.INK2, fontsize=9)
    ax.legend(fontsize=7.8, frameon=False)
foot(fig, "Each point averages 2,000 training steps (about 100 batches). Correlations here are against the soft labels the "
          "pretrain learns from, so they sit higher than the H scores, which use the true targets.")
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(OUT / "bp_training.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)

# ------------------------------------------------------------------------------------------------ 3. robust
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
cache = {}


def mom(run):
    if run not in cache:
        cache[run] = NL.seq_moments(Y, np.asarray(T.load_src(run, 6, H), np.float32), M)
    return cache[run]


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def robust(A, B):
    idx = np.arange(len(H)); tot = wp(A, idx) - wp(B, idx)
    loo = np.array([tot - (NL.wp_from_moments(A.sum(0) - A[i])[0] - NL.wp_from_moments(B.sum(0) - B[i])[0]) for i in idx])
    o = np.argsort(-loo); k1 = np.ones(len(idx), bool); k1[o[:3]] = False
    cls = [wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)) for c in range(4)]
    return dict(gain=tot, drop_best3=wp(A, idx[k1]) - wp(B, idx[k1]), helped=float((loo > 0).mean()), cls=cls)


def done(run):
    c = curve(run); return c is not None and 6 in c[0]


CTRL = {42: R / "ftD1_H_hard_20261027_015623", 43: R / "ftD2_H_20261027_035214"}
entries = []
for seed in (42, 43):
    for lab, pref, col in (("batch Pearson + standard ft", f"ftPB{seed}_H", PB_C),
                           ("batch Pearson + batch-Pearson ft", f"ftPB{seed}p_H", "#b4441b"),
                           ("G3 adapters (for scale)", f"ftADP{seed}_H", G3_C)):
        run = latest(pref)
        if done(run):
            entries.append((f"{lab}, s{seed}", col, robust(mom(run), mom(CTRL[seed]))))
noise = robust(mom(CTRL[43]), mom(CTRL[42]))
entries.append(("seed noise: D2 vs D1 (same recipe)", GREY, noise))
json.dump({lab: r for lab, _, r in entries}, open(OUT / "bp_robust.json", "w"), indent=1)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), facecolor=T.SURFACE)
for ax in axes:
    T.style(ax)
labs = [e[0] for e in entries]; cols = [e[1] for e in entries]
yy = np.arange(len(entries))[::-1]
ax = axes[0]
g = np.array([e[2]["gain"] for e in entries]); d = np.array([e[2]["drop_best3"] for e in entries])
ax.barh(yy + 0.18, g, height=0.34, color=cols, zorder=3)
ax.barh(yy - 0.18, d, height=0.34, color=cols, alpha=0.45, zorder=3, hatch="////", edgecolor=T.SURFACE)
for y_, a, b, e in zip(yy, g, d, entries):
    ax.text(max(a, 0) + 0.0002, y_ + 0.18, f"{a:+.4f}", va="center", fontsize=8, color=T.INK)
    ax.text(0.0034, y_ - 0.18, f"{b:+.4f} without top 3 · helped {100 * e[2]['helped']:.0f}%", va="center",
            fontsize=8, color=T.INK2)
ax.axvline(0.003, color=T.INK, lw=1, ls=(0, (4, 3)))
ax.text(0.003, len(entries) - 0.45, " pass bar +0.003", fontsize=8, color=T.INK, va="bottom")
ax.axvline(0, color=T.MUTED, lw=0.8)
ax.set_yticks(yy); ax.set_yticklabels(labs, fontsize=8.4)
ax.set_xlabel("H score vs the seed-matched D1-recipe control (solid: all 256 seqs; hatched: without the 3 most helped)",
              color=T.INK2, fontsize=8.6)
ax.set_xlim(min(-0.004, g.min() - 0.001, d.min() - 0.001), 0.009)
ax = axes[1]
CN = ["fine", "u 0.241", "u 0.469", "coarse"]
w = 0.8 / len(entries)
for j, (lab, col, r) in enumerate(entries):
    ax.bar(np.arange(4) + (j - (len(entries) - 1) / 2) * w, r["cls"], width=w * 0.92, color=col, zorder=3,
           alpha=0.45 if col == GREY else (0.55 if lab.endswith("s43") else 1.0),
           hatch="///" if lab.endswith("s43") else None, edgecolor=T.SURFACE, label=lab.replace(" (for scale)", ""))
ax.axhline(0, color=T.MUTED, lw=0.8)
ax.set_xticks(np.arange(4)); ax.set_xticklabels([f"{c}\n({int((vc == k).sum())} seqs)" for k, c in enumerate(CN)], fontsize=8.6)
ax.set_ylabel("H score change vs control, by tick class", color=T.INK2, fontsize=9)
ax.set_title("by tick class", fontsize=10, color=T.INK, loc="left")
ax.legend(fontsize=7.6, frameon=False, loc="upper right")
foot(fig, "Controls: seed 42 = D1, seed 43 = D2. Pass rule set before the run: mean gain >= +0.003, still > 0 without the "
          "3 most helped sequences, > 50% of sequences helped.")
fig.tight_layout(rect=(0, 0.035, 1, 1))
fig.savefig(OUT / "bp_robust.png", dpi=DPI, facecolor=T.SURFACE)
plt.close(fig)
for f in ("bp_curves", "bp_training", "bp_robust"):
    im = plt.imread(OUT / f"{f}.png"); print(f, im.shape[1], "x", im.shape[0])
print(json.dumps({k: {kk: (round(vv, 4) if isinstance(vv, float) else [round(x, 4) for x in vv]) for kk, vv in r.items()}
                  for k, r in json.load(open(OUT / "bp_robust.json")).items()}, indent=0))
