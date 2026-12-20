"""Post-processing that reshapes the LB-best model's predictions, plotted against the targets on held-out H.

Two families, all causal (row t uses rows <= t only):
  match the target distribution : quantile map (global / per tick class), quantile map + snap to the tick lattice,
                                  calibration to E_w[y | p] (the WP-optimal monotone remap, w = |y|)
  suppress peaks                : EMA, causal median, spike removal, rate limit, clip
Maps are fitted on one half of H (scored rows) and applied to the other half (2-fold cross-fit over sequences),
so the reported score changes are out-of-sample. Per-class maps use the true tick class (best case; the class is
~99% readable from the backbone state at inference).

  ../venv/Scripts/python.exe plot_postproc.py [--out ../prediction_plots/postproc]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

MAGENTA, VIOLET, NEUTRAL = "#e87ba4", "#6250d6", "#3b3b39"
Q = np.linspace(0, 1, 2001)


# ----------------------------------------------------------------------------------------------- transforms
def ema(P, a):
    out = np.empty_like(P); s = P[:, 0].copy(); out[:, 0] = s
    for t in range(1, P.shape[1]):
        s = a * P[:, t] + (1 - a) * s; out[:, t] = s
    return out


def slew(P, d):
    out = np.empty_like(P); s = P[:, 0].copy(); out[:, 0] = s
    for t in range(1, P.shape[1]):
        s = s + np.clip(P[:, t] - s, -d, d); out[:, t] = s
    return out


def cmed(P, k):
    pad = np.concatenate([np.repeat(P[:, :1], k - 1, axis=1), P], axis=1)
    return np.median(np.lib.stride_tricks.sliding_window_view(pad, k, axis=1), axis=-1).astype(np.float32)


def despike(P, tau):
    m = cmed(P, 3)
    return np.where(np.abs(P - m) > tau, m, P)


def fit_qmap(p, y):
    """Quantile map p -> y (unweighted counts on scored rows): output has the target's distribution."""
    return np.quantile(p, Q), np.quantile(y, Q)


def wquant(x, w, q):
    """Weighted quantiles (midpoint rule)."""
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    c = np.cumsum(w)
    return np.interp(q, (c - 0.5 * w) / c[-1], x)


def fit_wqmap(p, y):
    """Quantile map p -> y matched to the |y|-weighted target distribution (the metric's weights: zero targets
    drop out, so no dead zone at 0)."""
    w = np.abs(y)
    return wquant(p, w, Q), wquant(y, w, Q)


def fit_calib(p, y, nb=60):
    """E_w[y | p] on quantile bins of p, w = |y| (the metric's weights); piecewise-linear between bin centres."""
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    w = np.abs(y)
    sw = np.bincount(b, weights=w, minlength=nb)
    xc = np.bincount(b, weights=p * w, minlength=nb) / np.maximum(sw, 1e-12)
    yc = np.bincount(b, weights=y * w, minlength=nb) / np.maximum(sw, 1e-12)
    ok = sw > 0
    return xc[ok], yc[ok]


def apply_maps(P, Y, M, cls, fold, kind, per_class, snap=False):
    """Cross-fitted map: fit on fold f's scored rows, apply to every row of the other fold's sequences."""
    out = np.empty_like(P)
    for f in (0, 1):
        tr, te = fold == f, fold != f
        groups = [(c, cls == c) for c in range(4)] if per_class else [(None, np.ones_like(cls, bool))]
        for c, sel in groups:
            for k in range(2):
                p = P[tr & sel][..., k][M[tr & sel]]
                y = np.clip(Y[tr & sel][..., k][M[tr & sel]], -2, 2)
                xs, ys = {"qmap": fit_qmap, "wqmap": fit_wqmap}.get(kind, fit_calib)(p, y)
                v = np.interp(P[te & sel][..., k], xs, ys)
                if snap:
                    v = np.round(v / NL.UNITS[c]) * NL.UNITS[c]
                out[te & sel, :, k] = v
    return out.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(NL.REPO / "prediction_plots" / "postproc"))
    ap.add_argument("--window", type=int, default=400)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    fold = np.arange(len(H)) % 2
    P0 = T.load_src(*T.LBBEST["src"][0], H)

    V = {  # key: (label, family, color, predictions)
        "raw": ("LB 0.66235 raw prediction", "raw", T.BLUE, P0),
        "qm_g": ("quantile map to target distribution (all classes)", "dist", NEUTRAL,
                 apply_maps(P0, Y, M, cls, fold, "qmap", per_class=False)),
        "qm_c": ("quantile map per tick class", "dist", T.ORANGE,
                 apply_maps(P0, Y, M, cls, fold, "qmap", per_class=True)),
        "qm_snap": ("quantile map per class + snap to ticks", "dist", NEUTRAL,
                    apply_maps(P0, Y, M, cls, fold, "qmap", per_class=True, snap=True)),
        "calib": ("calibrate to E[target | prediction] per class", "dist", T.AQUA,
                  apply_maps(P0, Y, M, cls, fold, "calib", per_class=True)),
        "ema8": ("EMA α 0.8 (lightest)", "peak", NEUTRAL, ema(P0, 0.8)),
        "ema4": ("EMA α 0.4", "peak", T.YELLOW, ema(P0, 0.4)),
        "med5": ("median of last 5 rows", "peak", MAGENTA, cmed(P0, 5)),
        "desp": ("remove single-row spikes (τ 0.5)", "peak", VIOLET, despike(P0, 0.5)),
        "slew": ("rate limit |Δp| ≤ 0.1 per row", "peak", NEUTRAL, slew(P0, 0.1)),
        "clip": ("clip at ±1.5", "peak", NEUTRAL, np.clip(P0, -1.5, 1.5)),
    }
    base = NL.seq_moments(Y, P0, M)
    res = {}
    print(f"raw H WP {NL.wp_from_moments(base.sum(0))[0]:.5f}")
    for key, (lab, fam, col, P) in V.items():
        mo = NL.seq_moments(Y, P, M)
        b = NL.paired_bootstrap(mo, base, n_boot=2000, seed=0)
        cw = [float(NL.wp_from_moments(mo[cls == c].sum(0))[0] - NL.wp_from_moments(base[cls == c].sum(0))[0])
              for c in range(4)]
        res[key] = dict(mo=mo, b=b, cls=cw)
        print(f"  {key:>8s} {lab:<52s} {b['delta']:+.4f} CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]  "
              f"by class {' '.join(f'{d:+.4f}' for d in cw)}")

    # ------------------------------------------------------------------ figure 1: distributions per class
    show = ["raw", "qm_c", "calib"]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), facecolor=T.SURFACE)
    for c in range(4):
        u = NL.UNITS[c]
        sel = cls == c
        edges = np.arange(-2 - u / 4, 2 + u / 2, u / 2)          # tick values sit in the middle of every other bin
        for k in range(2):
            ax = axes[k, c]; T.style(ax)
            y = np.clip(Y[sel][..., k][M[sel]], -2, 2)
            h, _ = np.histogram(y, edges); h = h / h.sum()
            ax.bar(0.5 * (edges[1:] + edges[:-1]), h, width=u / 2 * 0.86, color="#d9d8d3", lw=0, zorder=1)
            for key in show:
                lab, fam, col, P = V[key]
                p = np.clip(P[sel][..., k][M[sel]], -2, 2)
                hp, _ = np.histogram(p, edges); hp = hp / hp.sum()
                ax.step(edges, np.r_[hp, hp[-1]], where="post", color=col, lw=1.8, zorder=3)
            ax.set_xlim(-2.05, 2.05)
            ax.set_title(f"t{k}", loc="left", fontsize=9.5, color=T.INK)
            if k == 0:
                ax.text(0, 1.12, T.CLASS_SHORT[c], transform=ax.transAxes, fontsize=10.5, color=T.INK, fontweight="bold")
            if k == 1:
                ax.set_xlabel(f"value (clipped to ±2) · bins of half a tick ({u / 2:.3f})", color=T.INK2, fontsize=9)
            if c == 0:
                ax.set_ylabel("share of scored rows", color=T.INK2, fontsize=9)
    handles = [Patch(color="#d9d8d3", label="target (sits only on whole ticks)")]
    handles += [Line2D([], [], color=V[k][2], lw=2, label=f"{V[k][0]}  ({res[k]['b']['delta']:+.4f} WP)") for k in show]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, fontsize=10, labelcolor=T.INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.005, "Scored H rows. Quantile mapping copies the target's spread; calibration keeps the prediction "
             "compressed where the target is uncertain. Maps fitted on the other half of H.",
             ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.9), h_pad=2.5)
    fig.savefig(out / "postproc_distribution.png", dpi=130, facecolor=T.SURFACE)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 2: time series, t0, two families
    seq_wp, _ = NL.wp_from_moments(res["raw"]["mo"])
    picks = []
    for c in range(4):
        idx = np.flatnonzero((cls == c) & np.isfinite(seq_wp))
        picks.append(int(idx[np.argsort(seq_wp[idx])[len(idx) // 2]]))
    cols = [("Match the target distribution", ["raw", "qm_c", "calib"]),
            ("Suppress peaks", ["raw", "ema4", "med5", "desp"])]
    k = 0
    L = a.window
    fig, axes = plt.subplots(4, 2, figsize=(17, 15), facecolor=T.SURFACE)
    for row, i in enumerate(picks):
        s = T.best_window(Y[i], M[i], L)
        x = np.arange(s, s + L)
        for j, (title, keys) in enumerate(cols):
            ax = axes[row, j]; T.style(ax)
            T.shade_scored(ax, M[i, s:s + L], s)
            ax.step(x, Y[i, s:s + L, k], where="mid", color=T.C_TARGET, lw=2.0, zorder=3)
            for z, key in enumerate(keys):
                ax.plot(x, V[key][3][i, s:s + L, k], color=V[key][2], lw=1.3 if key != "raw" else 1.6,
                        alpha=0.95, zorder=4 + z)
            ax.axhline(0, color=T.MUTED, lw=0.6, zorder=1)
            sw = " · ".join(f"{float(NL.wp_from_moments(res[key]['mo'][i])[1][k]):.3f}" for key in keys)
            ax.set_title(f"{title} · H seq {H[i]} · {T.CLASS_NAME[cls[i]]} · t0     per-seq WP: {sw}",
                         loc="left", fontsize=9.5, color=T.INK)
            ax.set_xlim(s, s + L - 1)
            if row == 3:
                ax.set_xlabel("row (step)", color=T.INK2, fontsize=9)
    handles = [Line2D([], [], color=T.C_TARGET, lw=2.0, drawstyle="steps-mid", label="target")]
    for key in ["raw", "qm_c", "calib", "ema4", "med5", "desp"]:
        handles.append(Line2D([], [], color=V[key][2], lw=2.0, label=f"{V[key][0]}  ({res[key]['b']['delta']:+.4f} WP)"))
    handles.append(Patch(color=T.SCORED, label="scored rows"))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=9.5, labelcolor=T.INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.004, "Same four sequences and windows as the other time-series plots, t0 only. "
             "WP change in the legend is for all of H, cross-fitted.", ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 0.93))
    fig.savefig(out / "postproc_timeseries.png", dpi=130, facecolor=T.SURFACE)
    plt.close(fig)

    # ------------------------------------------------------------------ figure 3: score change per transform
    order = [k for k in V if k != "raw"]
    fam_name = {"dist": "Match the target distribution", "peak": "Suppress peaks"}
    fig, ax = plt.subplots(figsize=(13, 6.4), facecolor=T.SURFACE)
    T.style(ax)
    ax.grid(True, axis="x", color=T.GRID, lw=0.6); ax.grid(False, axis="y")
    ylab, yy = [], []
    y0 = 0
    for fam in ("dist", "peak"):
        keys = [k for k in order if V[k][1] == fam]
        ax.text(0.0, y0 - 0.15, fam_name[fam], transform=ax.get_yaxis_transform(), fontsize=10.5, color=T.INK,
                fontweight="bold", va="bottom")
        for key in keys:
            y0 += 1
            b = res[key]["b"]; lo, hi = b["ci95"]
            ax.plot([lo, hi], [y0, y0], color=T.MUTED, lw=2.4, solid_capstyle="round", zorder=3)
            ax.plot(b["delta"], y0, "o", color=NEUTRAL, ms=8.5, mec=T.SURFACE, mew=2, zorder=4)
            ax.annotate(f"{b['delta']:+.4f}", (min(hi, 0) if hi < 0 else hi, y0), xytext=(8, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=T.INK2)
            ylab.append(V[key][0]); yy.append(y0)
        y0 += 1.0
    ax.axvline(0, color=T.MUTED, lw=1.0, zorder=2)
    ax.set_yticks(yy); ax.set_yticklabels(ylab, color=T.INK2, fontsize=9.5)
    ax.set_ylim(y0 - 0.3, -0.9)
    lo_all = min(res[k]["b"]["ci95"][0] for k in order)
    ax.set_xlim(lo_all * 1.08, max(0.004, max(res[k]["b"]["ci95"][1] for k in order) * 1.3))
    ax.set_xlabel("change in H score vs the raw LB-best prediction (dot) · 95% CI over sequences (bar)",
                  color=T.INK2, fontsize=9.5)
    ax.set_title("Every reshaping of the predictions lowers the score", loc="left", fontsize=12, color=T.INK)
    fig.tight_layout()
    fig.savefig(out / "postproc_gain.png", dpi=130, facecolor=T.SURFACE)
    plt.close(fig)
    print(out)


if __name__ == "__main__":
    main()
