"""Long flat holds on held-out H: how far each model gets toward the hold's level, how long it stays, and how the
local score falls with hold age.   ../venv/Scripts/python.exe plot_holds.py  -> prediction_plots/holds/holds_profile.png
Models are put on the target scale with a |y|-weighted linear fit (score unchanged); the weighted quantile map is
shown as-is (already in target units)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_postproc as PP  # noqa: E402
import plot_top3 as T  # noqa: E402

AGES = [(0, 5), (5, 20), (20, 50), (50, 100), (100, 300), (300, 10 ** 6)]
LABS = ["0–4", "5–19", "20–49", "50–99", "100–299", "300+"]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="qt03", choices=["qt03", "td"])
    a = ap.parse_args()
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    fold = np.arange(len(H)) % 2
    la50 = T.load_src(T.RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy", H)
    if a.set == "td":
        models = [
            ("d1", "D1 control · LA25 labels", T.AQUA, True, T.load_src(T.RUNS / "ftD1_H_hard_20261027_015623", 6, H), False),
            ("td99", "TD99 · TD(0.99) labels", T.ORANGE, False, T.load_src(T._latest("ftD_TD99_H"), 6, H), False),
            ("td97", "TD97 · TD(0.97) labels", T.YELLOW, False, T.load_src(T._latest("ftD_TD97_H"), 6, H), False),
            ("la50", "look-ahead teacher LA50", T.NEUTRAL if hasattr(T, "NEUTRAL") else "#3b3b39", False, la50, False),
        ]
        return draw(a.set, models, H, Y, M)
    qt = T.load_src(T.RUNS / "pod_teach_20261104_merged" / "ft_QT03_s42_20261104_021048", 6, H)
    models = [  # key, label, color, dashed, predictions, as_is
        ("lb", "student · LB 0.66235", T.BLUE, False, T.load_src(*T.LBBEST["src"][0], H), False),
        ("wqm", "QT03 weighted map (pink line)", T.MAGENTA, True,
         PP.apply_maps(qt, Y, M, cls, fold, "wqmap", per_class=True), True),
        ("la25", "look-ahead teacher LA25", T.ORANGE, False,
         T.load_src(T.RUNS / "LAe2e_s44_20261027_000640", "teacher_epoch05_pred_fp16.npy", H), False),
        ("la50", "look-ahead teacher LA50", T.YELLOW, False, la50, False),
    ]
    return draw(a.set, models, H, Y, M)


def draw(setname, models, H, Y, M):
    N, L, _ = Y.shape
    AGE = np.zeros(Y.shape, np.int32)
    LEN = np.zeros(Y.shape, np.int32)
    for i in range(N):
        for k in range(2):
            y = Y[i, :, k]
            st = np.r_[0, np.flatnonzero(np.diff(y) != 0) + 1]
            for s, e in zip(st, np.r_[st[1:], L]):
                AGE[i, s:e, k] = np.arange(e - s)
                LEN[i, s:e, k] = e - s
    Yc = np.clip(Y, -2, 2)
    Ms = np.repeat(M[..., None], 2, axis=2)
    big = (np.abs(Yc) >= 1.0) & (LEN >= 50) & Ms
    wall = np.abs(Yc) * Ms

    def calib(P, as_is):
        if as_is:
            return np.clip(P, -2, 2)
        out = np.empty_like(P)
        for k in range(2):
            y, p = Yc[..., k][M], P[..., k][M]
            w = np.abs(y)
            X = np.c_[np.ones_like(p), p]
            a, b = np.linalg.solve(X.T @ (X * w[:, None]), (X * w[:, None]).T @ y)
            out[..., k] = a + b * P[..., k]
        return out

    def lwp(y, p):
        w = np.abs(y)
        my, mp = (w * y).sum() / w.sum(), (w * p).sum() / w.sum()
        return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())

    res = {}
    for key, lab, col, dash, P, as_is in models:
        c = calib(P, as_is)
        reach = [float((np.sign(Yc[s]) * c[s]).mean() / np.abs(Yc[s]).mean())
                 for s in [big & (AGE >= a) & (AGE < b) for a, b in AGES]]
        loc = [float(lwp(Yc[s], c[s])) for s in [Ms & (AGE >= a) & (AGE < b) for a, b in AGES]]
        res[key] = (reach, loc)
        print(f"{lab:<34s} reach " + " ".join(f"{v:.2f}" for v in reach) + " | local WP " + " ".join(f"{v:.3f}" for v in loc))
    share_big = [big[(AGE >= a) & (AGE < b)].sum() for a, b in AGES]
    share_w = [wall[(AGE >= a) & (AGE < b)].sum() / wall.sum() for a, b in AGES]

    out = NL.REPO / "prediction_plots" / "holds"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), facecolor=T.SURFACE)
    x = np.arange(len(AGES))
    for ax, j, title, ylab in [
        (axes[0], 0, "How far toward the level? Long holds (≥ 50 rows) at |level| ≥ 1: 32% of the metric weight",
         "mean prediction ÷ level  (1 = on the level)"),
        (axes[1], 1, "Local score by rows into the hold (all holds)", "local weighted correlation")]:
        T.style(ax)
        for key, lab, col, dash, _, _ in models:
            ax.plot(x, res[key][j], color=col, lw=2.0, ls=(0, (5, 2.5)) if dash else "-", marker="o", ms=7,
                    mec=T.SURFACE, mew=1.5, zorder=3)
        # end labels: one per distinct value, nudged apart so overlapping curves stay readable
        ends = sorted({round(res[key][j][-1], 2) for key, *_ in models})
        lo, hi = (0.0, 0.7) if j == 0 else ax.get_ylim()
        gap, ys = 0.045 * (hi - lo), []
        for v in ends:
            ys.append(max(v, ys[-1] + gap) if ys else v)
        for v, yv in zip(ends, ys):
            ax.annotate(f"{v:.2f}", (x[-1], v), xytext=(x[-1] + 0.12, yv), textcoords="data", va="center",
                        fontsize=8.5, color=T.INK2)
        ax.set_xticks(x)
        sub = share_big if j == 0 else [f"{s:.0%} wt" for s in share_w]
        ax.set_xticklabels([f"{l}\n{s if j else f'{s:,} rows'}" for l, s in zip(LABS, sub)], color=T.INK2, fontsize=8.5)
        ax.set_xlim(-0.3, len(AGES) - 0.4)
        ax.set_xlabel("rows since the hold started", color=T.INK2, fontsize=9)
        ax.set_ylabel(ylab, color=T.INK2, fontsize=9)
        ax.set_title(title, loc="left", fontsize=10, color=T.INK)
    axes[0].set_ylim(0, 0.7)
    handles = [Line2D([], [], color=col, lw=2.0, ls=(0, (5, 2.5)) if dash else "-", marker="o", ms=7, mec=T.SURFACE,
                      label=lab) for _, lab, col, dash, _, _ in models]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=10, labelcolor=T.INK,
               bbox_to_anchor=(0.5, 0.99))
    foot = ("the weighted map is plotted as-is. QT03 raw overlaps the LB-best student." if setname == "qt03" else
            "all students: same recipe and seed, fine-tune epoch 6; only the pretraining label differs.")
    fig.text(0.5, 0.01, "Held-out H, scored rows, both targets. Models rescaled to the target by a |target|-weighted "
             "linear fit (score unchanged); " + foot, ha="center", fontsize=8.5, color=T.INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92), w_pad=3)
    name = "holds_profile.png" if setname == "qt03" else f"holds_profile_{setname}.png"
    fig.savefig(out / name, dpi=130, facecolor=T.SURFACE)
    print(out / name)


if __name__ == "__main__":
    main()
