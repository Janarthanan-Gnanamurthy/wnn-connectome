"""Two figures for the Lattice Latch tab (H, from the runs' metrics.jsonl and gamma_epochXX.json):
  latch_training.png : H score by epoch, pretrain e1-7 then fine-tune e1-6. Left: the mean head (the regular output);
                       right: the staircase. End-to-end latch vs detached latch vs LV256 (same recipe, no staircase loss).
  latch_gamma.png    : the decision weight gamma's trade-off, staircase score against exact peaks, with the earlier
                       outputs as reference points.
    ../venv/Scripts/python.exe -B plot_latch_extra.py   -> prediction_plots/latch/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

RUNS = HERE / "runs"
OUT = NL.REPO / "prediction_plots" / "latch"
GREY = T.INK2


def latest(prefix):
    c = sorted(RUNS.glob(prefix + "_2*"))
    return c[-1]


def metrics(run):
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines() if x.strip()]
    return {int(r["epoch"]): r for r in rows}


def label_end(ax, x, y, text, color, dy=0.0):
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center", ha="left", fontsize=9,
                color=T.INK, path_effects=None)
    ax.plot([x], [y], "o", color=color, ms=6, mec=T.SURFACE, mew=1.2, zorder=6)


def training():
    e2e, det, ftd = metrics(latest("D_LATCH_s42")), metrics(latest("D_LATCHdet_s42")), metrics(latest("ftLATCHdet_H"))
    lv_pre = metrics(RUNS / "D_LV256_s42_20261104_221148")
    lv_ft = metrics(RUNS / "ftLV256_H_20261104_222607")
    xp, xf = list(range(1, 8)), list(range(8, 14))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
    panels = [("mean head (the regular output) · H score", "wp"), ("staircase output · H score", "stair")]
    for ax, (title, key) in zip(axes, panels):
        T.style(ax)
        ax.axvspan(7.5, 13.5, color=T.SCORED, alpha=0.55, lw=0, zorder=0)
        get = (lambda r: r["wp"]) if key == "wp" else (lambda r: r["stair"]["wp"])
        if key == "wp":
            ax.plot(xp + xf, [lv_pre[e]["wp"] for e in xp] + [lv_ft[e]["wp"] for e in range(1, 7)], color=GREY, lw=1.6,
                    ls=(0, (4, 2.5)), zorder=3)
            label_end(ax, 13, lv_ft[6]["wp"], "LV256: same recipe,\nno staircase loss", GREY, dy=-12)
            ax.axhline(0.6798, color=T.BLUE, lw=1.2, ls=(0, (1.5, 2)), zorder=2)
            ax.text(1.0, 0.6798 + 0.0006, "LB-best, fine-tune epoch 3: 0.6798", color=T.INK, fontsize=8.5, va="bottom")
        else:
            for yv, txt, x0, dy, va in ((0.6798, "raw LB-best (continuous, never flat): 0.680", 1.0, 0.0012, "bottom"),
                                        (0.6362, "level decoder (Nov 4): 0.636", 8.0, -0.0012, "top")):
                ax.axhline(yv, color=T.BLUE if yv > 0.66 else GREY, lw=1.2, ls=(0, (1.5, 2)), zorder=2)
                ax.text(x0, yv + dy, txt, color=T.INK, fontsize=8.5, va=va)
        ye = [get(e2e[e]) for e in xp]
        ax.plot(xp, ye, color=T.AQUA, lw=2.0, marker="o", ms=5, mec=T.SURFACE, mew=1, zorder=4)
        label_end(ax, 7, ye[-1], "latch, end to end", T.AQUA, dy=-10 if key == "wp" else -10)
        yd = [get(det[e]) for e in xp] + [get(ftd[e]) for e in range(1, 7)]
        ax.plot(xp + xf, yd, color=T.ORANGE, lw=2.0, marker="o", ms=5, mec=T.SURFACE, mew=1, zorder=5)
        label_end(ax, 13, yd[-1], "latch, detached", T.ORANGE, dy=10)
        ax.set_xticks(xp + xf)
        ax.set_xticklabels([str(e) for e in xp] + [str(e) for e in range(1, 7)])
        ax.set_xlim(0.6, 15.6)
        ax.set_xlabel("pretrain epoch (train sequences)                fine-tune epoch (valid R, shaded)", color=T.INK2,
                      fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=T.INK)
        if key == "wp":
            ax.set_ylim(0.654, 0.684)
        else:
            ax.set_ylim(0.60, 0.69)
    fig.text(0.5, 0.01, "Held-out H, 256 sequences, EMA weights. Detached = the staircase loss trains only the latch and level "
             "heads (its gradient stops at the GRU); end to end = it also trains the GRU. Gamma 1 throughout.",
             ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "latch_training.png", dpi=130, facecolor=T.SURFACE)
    print(OUT / "latch_training.png")


def gamma():
    ft = latest("ftLATCHdet_H")
    g3 = json.loads((ft / "gamma_epoch03.json").read_text())["results"]
    pre = json.loads((latest("D_LATCHdet_s42") / "gamma_epoch07.json").read_text())["results"]
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=T.SURFACE)
    T.style(ax)
    y0, y1 = 0.615, 0.690
    refs = [("raw LB-best (continuous)", 0.025, 0.6798, (10, 0)), ("snap to ticks", 0.025, 0.6740, (10, 0)),
            ("level decoder (Nov 4)", 0.148, 0.6362, (10, 0))]
    for lab, x, y, off in refs:
        ax.plot([x], [y], marker="s", ms=7, color=GREY, mec=T.SURFACE, mew=1.2, zorder=5)
        ax.annotate(f"{lab}: {y:.3f}", (x, y), xytext=off, textcoords="offset points", fontsize=9, color=T.INK,
                    ha="left", va="center")
    ax.annotate("LVpre + settling window (Nov 4): exact peaks 0.246, score 0.445 (below the axis)", (0.246, y0),
                xytext=(0.246, y0 + 0.012), fontsize=9, color=T.INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    for res, col, ls, lab, below in ((pre, T.AQUA, (0, (4, 2.5)), "latch, pretrain e7", True),
                                     (g3, T.ORANGE, "-", "latch, fine-tune e3", False)):
        xs = [r["look"]["all"]["peak_exact"] for r in res]
        ys = [r["wp"] for r in res]
        ax.plot(xs, ys, color=col, lw=2.0, ls=ls, marker="o", ms=7, mec=T.SURFACE, mew=1.2, zorder=6)
        for r, x, y in zip(res, xs, ys):
            a = r["look"]["all"]
            if below:
                txt, off, va = f"γ {r['gamma']:g}", (0, -13), "top"
            else:
                txt = f"γ {r['gamma']:g} · {y:.3f}\n{100 * a['flat']:.1f}% flat · {a['offmarker_jumps_per_1k']:.0f}/1k off-marker"
                off, va = (0, 12), "bottom"
            ax.annotate(txt, (x, y), xytext=off, textcoords="offset points", fontsize=8.8, color=T.INK, ha="center",
                        va=va, linespacing=1.25)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(12, 0), textcoords="offset points", fontsize=9.5, color=T.INK,
                    ha="left", va="center", fontweight="medium")
    ax.set_xlabel("exact peaks: |y|-weighted share of rows with |target| ≥ 1 where the output sits on the target's tick level",
                  color=T.INK2, fontsize=9)
    ax.set_ylabel("H score (official weighted Pearson)", color=T.INK2, fontsize=9)
    ax.set_xlim(-0.005, 0.27)
    ax.set_ylim(y0, y1)
    ax.set_title("decision weight γ: staircase score against exact peaks", loc="left", fontsize=10.5, color=T.INK)
    fig.text(0.5, 0.01, "γ sets how far toward big levels the latch commits (weights |v|^γ + 0.1). Same trained model for "
             "every γ; no retraining. Up and to the right is better.", ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "latch_gamma.png", dpi=130, facecolor=T.SURFACE)
    print(OUT / "latch_gamma.png")


def gate_frontier():
    """confidence-gate settings (runs/latch_local_20261106/conf_grid*.json): staircase score against exact peaks."""
    D = RUNS / "latch_local_20261106"
    recs = {}
    for f in sorted(D.glob("conf_grid*.json")):
        for r in json.loads(f.read_text())["results"]:
            recs[r["name"]] = r
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=T.SURFACE)
    T.style(ax)
    y0, y1 = 0.615, 0.690
    for lab, x, y, off in [("raw LB-best (continuous)", 0.025, 0.6798, (10, 0)), ("snap to ticks", 0.025, 0.6740, (10, 0)),
                           ("level decoder (Nov 4)", 0.148, 0.6362, (10, 0))]:
        ax.plot([x], [y], marker="s", ms=7, color=GREY, mec=T.SURFACE, mew=1.2, zorder=5)
        ax.annotate(f"{lab}: {y:.3f}", (x, y), xytext=off, textcoords="offset points", fontsize=9, color=T.INK, va="center")
    ax.annotate("LVpre + settling window (Nov 4): exact peaks 0.246, score 0.445 (below the axis)", (0.246, y0),
                xytext=(0.246, y0 + 0.012), fontsize=9, color=T.INK, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", color=GREY, lw=1.2))
    fams = [  # label, color, style, plain setting, gated settings (in order of falling tau)
        ("γ 2 + single-row gate (keep = τ − 0.1)", "#9b2c8a", "-", "g2",
         ["g2_t0.45_k0.35", "g2_t0.4_k0.3", "g2_t0.35_k0.25", "g2_t0.3_k0.2", "g2_t0.25_k0.15", "g2_t0.2_k0.1"]),
        ("γ 1 + single-row gate (keep = τ − 0.1)", "#f4a06a", "-", "g1",
         ["g1_t0.45_k0.35", "g1_t0.4_k0.3", "g1_t0.35_k0.25", "g1_t0.3_k0.2", "g1_t0.25_k0.15", "g1_t0.2_k0.1"]),
        ("γ 2 + hold-accumulated gate (ρ 0.9)", GREY, (0, (4, 2.5)), "g2",
         ["g2_r0.9_t0.9_k0.7", "g2_r0.9_t0.8_k0.6", "g2_r0.9_t0.6_k0.4"]),
    ]
    for lab, col, ls, plain, names in fams:
        rs = [recs[plain]] + [recs[n] for n in names if n in recs]
        xs, ys = [r["peak_exact"] for r in rs], [r["wp"] for r in rs]
        hollow = ls != "-"
        ax.plot(xs, ys, color=col, lw=2.0, ls=ls, marker="o", ms=7, mec=col if hollow else T.SURFACE,
                mfc=T.SURFACE if hollow else col, mew=1.4 if hollow else 1.2, zorder=6)
        ax.annotate(lab, (xs[-1], ys[-1]), xytext=(10, 0), textcoords="offset points", fontsize=9.2, color=T.INK, va="center")
        if col == "#9b2c8a":
            for r, x, y in zip(rs, xs, ys):
                t = "no gate" if r["tau"] is None else f"τ {r['tau']:g}"
                ax.annotate(t, (x, y), xytext=(0, 10), textcoords="offset points", fontsize=8.5, color=T.INK, ha="center")
    ax.set_xlabel("exact peaks: |y|-weighted share of rows with |target| ≥ 1 where the output sits on the target's tick level",
                  color=T.INK2, fontsize=9)
    ax.set_ylabel("H score (official weighted Pearson)", color=T.INK2, fontsize=9)
    ax.set_xlim(-0.005, 0.27)
    ax.set_ylim(y0, y1)
    ax.set_title("confidence gate: staircase score against exact peaks, latch fine-tune e3", loc="left", fontsize=10.5,
                 color=T.INK)
    fig.text(0.5, 0.01, "Each line starts at the plain latch (no gate) and lowers the entry threshold τ. Same trained "
             "model throughout; decoding only. Up and to the right is better.", ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "latch_gate_frontier.png", dpi=130, facecolor=T.SURFACE)
    print(OUT / "latch_gate_frontier.png")


PLUM, ORANGE_C, AQUA_C = "#9b2c8a", T.ORANGE, T.AQUA
OLD_GATE = (0.6533, 0.175)                                   # old model (trained without the gate), gamma 2 + tau 0.2


def gate_training_curves():
    """per-epoch gated staircase (learned thresholds, at the run's training gamma) of the two corrected-objective runs."""
    runs = [("β 0.25, trained at γ 2", latest("ftLATCHobj2_b025_H"), AQUA_C),
            ("β 1.0, trained at γ 1", latest("ftLATCHobj3_b10_g1_H"), ORANGE_C)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.6), facecolor=T.SURFACE)
    for ax, key, title in ((axes[0], "wp", "gated staircase · H score"), (axes[1], "peak_exact", "gated staircase · exact peaks")):
        T.style(ax)
        ref = OLD_GATE[0] if key == "wp" else OLD_GATE[1]
        ax.axhline(ref, color=PLUM, lw=1.4, ls=(0, (1.5, 2)), zorder=2)
        ax.text(1.0 if key == "wp" else 2.4, ref + (0.0006 if key == "wp" else -0.004),
                f"old model, gate at decoding only (γ 2, τ 0.2): {ref:.3f}", color=T.INK, fontsize=8.5,
                va="bottom" if key == "wp" else "top")
        for lab, run, col in runs:
            mt = metrics(run)
            eps = sorted(e for e in mt if "stair" in mt[e])
            ys = [mt[e]["stair"]["wp"] if key == "wp" else mt[e]["stair"]["look"]["all"]["peak_exact"] for e in eps]
            ax.plot(eps, ys, color=col, lw=2.0, marker="o", ms=6, mec=T.SURFACE, mew=1.2, zorder=5)
            label_end(ax, eps[-1], ys[-1], lab, col, dy=0)
        ax.set_xticks(range(1, 7))
        ax.set_xlim(0.7, 8.6)
        ax.set_xlabel("fine-tune epoch (valid R)", color=T.INK2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10.5, color=T.INK)
        ax.set_ylim((0.615, 0.660) if key == "wp" else (0.0, 0.22))
    fig.text(0.5, 0.01, "Held-out H, EMA weights, each run scored with its own learned per-class thresholds at the γ it was "
             "trained with. Dotted: the old model with the gate applied only at decoding.", ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=3)
    fig.savefig(OUT / "gatetrain_curves.png", dpi=130, facecolor=T.SURFACE)
    print(OUT / "gatetrain_curves.png")


def gate_training_frontier():
    """score against exact peaks: the old model's decode-only gate sweep vs the trained models' settings (epoch 3)."""
    D = RUNS / "latch_local_20261106"
    def recs(tag):
        f = D / f"conf_grid_{tag}.json"
        return {r["name"]: r for r in json.loads(f.read_text())["results"]} if f.exists() else {}
    old, b025, b10 = recs("xfit"), recs("obj2_b025_e3"), recs("obj3_b10_g1_e3")
    fig, ax = plt.subplots(figsize=(13, 5.6), facecolor=T.SURFACE)
    T.style(ax)
    for lab, x, y in [("raw LB-best (continuous)", 0.025, 0.6798), ("level decoder (Nov 4)", 0.148, 0.6362)]:
        ax.plot([x], [y], marker="s", ms=7, color=GREY, mec=T.SURFACE, mew=1.2, zorder=5)
        ax.annotate(f"{lab}: {y:.3f}", (x, y), xytext=(10, 0), textcoords="offset points", fontsize=9, color=T.INK, va="center")
    order = ["g2", "g2_t0.5_k0.25", "g2_t0.4_k0.2", "g2_t0.35_k0.175", "g2_t0.3_k0.15", "g2_t0.25_k0.125", "g2_t0.2_k0.1",
             "g2_t0.15_k0.075", "g2_t0.1_k0.05"]
    pts = [old[n] for n in order if n in old]
    if pts:
        xs, ys = [r["peak_exact"] for r in pts], [r["wp"] for r in pts]
        ax.plot(xs, ys, color=PLUM, lw=2.0, marker="o", ms=6, mec=T.SURFACE, mew=1.2, zorder=6)
        ax.annotate("old model, gate at decoding only (γ 2; no gate, then τ 0.5 → 0.1)", (xs[0], ys[0]), xytext=(0, 12),
                    textcoords="offset points", fontsize=9.2, color=T.INK, va="bottom", ha="left")
    for rs, col, lab in ((b025, AQUA_C, "β 0.25, trained at γ 2"), (b10, ORANGE_C, "β 1.0, trained at γ 1")):
        for name, r in rs.items():
            learned = "learned" in name
            ax.plot([r["peak_exact"]], [r["wp"]], marker="D" if learned else "o", ms=8 if learned else 6, color=col,
                    mec=T.INK if learned else T.SURFACE, mew=1.2, zorder=7, ls="none")
            short = name.replace("_k0.1", "").replace("_k0.15", "").replace("_t", " τ ").replace("g1", "γ1").replace("g2", "γ2")
            short = short.replace("_learned", " learned")
            ax.annotate(short, (r["peak_exact"], r["wp"]), xytext=(6, 6 if r["wp"] > 0.64 else -10), textcoords="offset points",
                        fontsize=8, color=T.INK)
        ax.plot([], [], marker="o", color=col, ls="none", label=lab)
    ax.plot([], [], marker="D", color=GREY, mec=T.INK, ls="none", label="◆ = the run's learned thresholds")
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=T.INK)
    ax.set_xlabel("exact peaks: |y|-weighted share of rows with |target| ≥ 1 where the output sits on the target's tick level",
                  color=T.INK2, fontsize=9)
    ax.set_ylabel("H score (official weighted Pearson)", color=T.INK2, fontsize=9)
    ax.set_xlim(-0.005, 0.27)
    ax.set_ylim(0.615, 0.690)
    ax.set_title("trained gate vs gate at decoding only: staircase score against exact peaks (fine-tune epoch 3)", loc="left",
                 fontsize=10.5, color=T.INK)
    fig.text(0.5, 0.01, "Each point is one decoding of a trained model (γ and τ as labelled). A training objective helps if its "
             "points sit above the plum curve: more peaks at the same score.", ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "gatetrain_frontier.png", dpi=130, facecolor=T.SURFACE)
    print(OUT / "gatetrain_frontier.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["training", "gamma", "gate"]
    if "gatetrain" in which:
        gate_training_curves()
        gate_training_frontier()
    if "training" in which:
        training()
    if "gamma" in which:
        gamma()
    if "gate" in which:
        gate_frontier()
