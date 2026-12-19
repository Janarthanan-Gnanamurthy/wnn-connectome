"""How outputs MOVE vs the target, per tick class (held-out H, rows after warm-up, both targets):
top = share of rows on each tick level; bottom = hold-length distribution P(hold >= L).
    ../venv/Scripts/python.exe plot_look.py   -> prediction_plots/look/look_distribution.png"""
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

START = NL.WARMUP + 1


def holds(A):
    """lengths of runs of equal values along rows, for every sequence/target column of A (n, L)."""
    out = []
    for a in A:
        ch = np.flatnonzero(np.abs(np.diff(a)) > 1e-6)
        b = np.r_[0, ch + 1, len(a)]
        out.append(np.diff(b))
    return np.concatenate(out)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", nargs="*", default=[], help="LABEL=file_H.npy (in runs/stair_20261104) added as lines")
    ap.add_argument("--drop", nargs="*", default=[], help="labels of the default lines to leave out")
    ap.add_argument("--out", default="look_distribution.png")
    args = ap.parse_args()
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    fold = np.arange(len(H)) % 2
    P = T.load_src(*T.LBBEST["src"][0], H)
    S = T.STAIR
    series = [  # label, color, dashed, array, discrete-already
        ("target", T.C_TARGET, False, Y),
        ("level decoder", T.ORANGE, False, np.load(S / "decoder_H.npy")),
        ("quantile map + hold rule", T.AQUA, False, np.load(S / "qmhold_H.npy")),
        ("weighted map (pink line)", T.MAGENTA, True, PP.apply_maps(P, Y, M, cls, fold, "wqmap", per_class=True)),
        ("raw output rounded to ticks", T.BLUE, False, np.load(S / "snap1_H.npy")),
    ]
    series = [x for x in series if x[0] not in set(args.drop)]
    extra_cols = [T.YELLOW, "#6250d6", "#3b3b39"]
    for i, spec in enumerate(args.extra):        # LABEL=file_H.npy[@#rrggbb][@dashed]
        lab, rest = spec.split("=", 1)
        parts = rest.split("@")
        col = next((x for x in parts[1:] if x.startswith("#")), extra_cols[i % len(extra_cols)])
        series.append((lab, col, "dashed" in parts[1:], np.load(S / parts[0])))
    fig, axes = plt.subplots(2, 4, figsize=(19, 9.2), facecolor=T.SURFACE)
    for c in range(4):
        u = NL.UNITS[c]
        N = int(round(2 / u))
        sel = cls == c
        ax = axes[0, c]
        T.style(ax)
        lv = np.arange(-N, N + 1)
        for lab, col, dash, A in series:
            a = np.clip(np.rint(np.clip(A[sel][:, START:, :], -2, 2) / u), -N, N).astype(int).ravel() + N
            share = np.bincount(a, minlength=len(lv)) / a.size
            lw, z = (2.6, 5) if lab == "target" else (1.8, 4)
            ax.plot(lv, share, color=col, lw=lw, ls=(0, (5, 2.5)) if dash else "-", marker="o", ms=4.5,
                    mec=T.SURFACE, mew=1, zorder=z)
        ax.set_title(f"{T.CLASS_SHORT[c]} · share of rows on each level", loc="left", fontsize=10, color=T.INK)
        ax.set_xlabel(f"level in ticks (×{u:.3f}), clipped at ±2", color=T.INK2, fontsize=9)
        if c == 0:
            ax.set_ylabel("share of rows", color=T.INK2, fontsize=9)
        ax = axes[1, c]
        T.style(ax)
        for lab, col, dash, A in series:
            h = np.concatenate([holds(np.clip(A[sel][:, START:, k], -2, 2)) for k in range(2)])
            Ls = np.unique(np.logspace(0, np.log10(2000), 40).astype(int))
            ccdf = [(h >= L).sum() * 1.0 / len(h) for L in Ls]
            lw = 2.6 if lab == "target" else 1.8
            ax.plot(Ls, ccdf, color=col, lw=lw, ls=(0, (5, 2.5)) if dash else "-")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(1e-4, 1.2)
        ax.set_title(f"{T.CLASS_SHORT[c]} · how long it stays on one level", loc="left", fontsize=10, color=T.INK)
        ax.set_xlabel("hold length L (rows, log)", color=T.INK2, fontsize=9)
        if c == 0:
            ax.set_ylabel("share of holds lasting ≥ L rows (log)", color=T.INK2, fontsize=9)
    handles = [Line2D([], [], color=col, lw=2.6 if lab == "target" else 1.8, ls=(0, (5, 2.5)) if dash else "-",
                      label=lab) for lab, col, dash, _ in series]
    fig.legend(handles=handles, loc="upper center", ncol=min(6, len(series)), frameon=False, fontsize=10.5, labelcolor=T.INK,
               bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.008, "Held-out H, all rows after warm-up, t0 and t1 pooled. The closer a line sits to the dark target "
             "line, the more the output moves like the target. The raw output itself changes every row (every hold lasts 1 row).",
             ha="center", fontsize=9, color=T.INK2)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95), h_pad=2.5)
    out = NL.REPO / "prediction_plots" / "look"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / args.out, dpi=130, facecolor=T.SURFACE)
    print(out / args.out)


if __name__ == "__main__":
    main()
