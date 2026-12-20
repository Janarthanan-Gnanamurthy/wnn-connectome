"""Best tick-staircase outputs from saved predictions, tuned for the metric (CPU, 2-fold cross-fit over H sequences).

Output = u * level, level = integer tick, from x = s * p / u + b (p = raw prediction, u = the sequence's tick unit):
  snap1  : s = 1, b = 0, plain rounding (the October snap test)
  stair  : s, b per (tick class, target) tuned for the global weighted Pearson, plain rounding
  flat   : stair + hysteresis: the level only moves when x leaves [level - h, level + h] (h tuned per class/target)
  full   : centred stretch x = (s (p - m_p) + m_y) / u, m = |y|-weighted means, s per (class, target) set so the
           staircase's |y|-weighted spread matches the target's, h tuned
Fitted on one half of H (sequences, alternating), applied to the other half, and vice versa.

    ../venv/Scripts/python.exe staircase.py        -> table + runs/stair_20261104/{snap1,stair,flat,full}_H.npy (H order)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_postproc as PP  # noqa: E402
import plot_top3 as T  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"
S_GRID = [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0]
B_GRID = [-0.4, -0.2, 0.0, 0.2, 0.4]
H_GRID = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25]


def levels(x: np.ndarray, h: float) -> np.ndarray:
    """x (n, L) in tick units -> integer levels with hysteresis h (h = 0.5 is plain rounding)."""
    if h <= 0.5:
        return np.rint(x)
    out = np.empty_like(x)
    n = np.rint(x[:, 0])
    out[:, 0] = n
    for t in range(1, x.shape[1]):
        xt = x[:, t]
        n = np.where(np.abs(xt - n) > h, np.rint(xt), n)
        out[:, t] = n
    return out


def suff(y, p):
    w = np.abs(y)
    return np.array([w.sum(), (w * y).sum(), (w * p).sum(), (w * y * y).sum(), (w * p * p).sum(), (w * y * p).sum()],
                    dtype=np.float64)


def wp_of(S):
    W, Sy, Sp, Syy, Spp, Syp = S
    vy, vp = Syy / W - (Sy / W) ** 2, Spp / W - (Sp / W) ** 2
    return 0.0 if vp <= 1e-12 else (Syp / W - Sy / W * Sp / W) / np.sqrt(vy * vp)


def main():
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    P = T.load_src(*T.LBBEST["src"][0], H)
    U = np.asarray(NL.UNITS, dtype=np.float32)
    fold = np.arange(len(H)) % 2
    Yc = np.clip(Y, -2, 2)

    def out_vals(Pc, u, s, b, h, mp=0.0, my=0.0):
        lv = levels((s * (Pc - mp) + my) / u + b, h)
        nmax = np.ceil(2.0 / u)
        return np.clip(np.clip(lv, -nmax, nmax) * u, -2, 2)

    results = {v: np.zeros_like(P) for v in ("snap1", "stair", "flat", "full")}
    params = {}
    for f in (0, 1):
        tr, te = fold == f, fold != f
        for k in range(2):
            sel = {c: tr & (cls == c) for c in range(4)}
            Pk = {c: P[sel[c]][..., k] for c in range(4)}
            Mk = {c: M[sel[c]] for c in range(4)}
            yk = {c: Yc[sel[c]][..., k][Mk[c]] for c in range(4)}

            def S_of(c, s, b, h, mp=0.0, my=0.0):
                return suff(yk[c], out_vals(Pk[c], U[c], s, b, h, mp, my)[Mk[c]])

            # stair: (s, b) per class, coordinate ascent, plain rounding
            par = {c: [1.0, 0.0, 0.5] for c in range(4)}
            cur = {c: S_of(c, *par[c]) for c in range(4)}
            for _ in range(2):
                for c in range(4):
                    rest = sum(cur[d] for d in range(4) if d != c)
                    best = max(((wp_of(rest + S_of(c, s, b, 0.5)), s, b) for s in S_GRID for b in B_GRID))
                    par[c] = [best[1], best[2], 0.5]
                    cur[c] = S_of(c, *par[c])
            stair = {c: list(par[c]) for c in range(4)}
            # flat: hysteresis h per class with (s, b) fixed, then re-tune s around the current value
            for c in range(4):
                rest = sum(cur[d] for d in range(4) if d != c)
                best = max(((wp_of(rest + S_of(c, par[c][0], par[c][1], h)), h) for h in H_GRID))
                par[c][2] = best[1]
                cur[c] = S_of(c, *par[c])
            for c in range(4):
                rest = sum(cur[d] for d in range(4) if d != c)
                cand = sorted({x for x in S_GRID if abs(x - par[c][0]) <= 0.51} | {par[c][0]})
                best = max(((wp_of(rest + S_of(c, s, par[c][1], par[c][2])), s) for s in cand))
                par[c][0] = best[1]
                cur[c] = S_of(c, *par[c])
            flat = {c: list(par[c]) for c in range(4)}
            # full: centred stretch, spread matched to the target's (|y|-weighted std on scored rows), h tuned
            full = {}
            for c in range(4):
                w = np.abs(yk[c])
                pk = Pk[c][Mk[c]]
                my_, mp_ = float(np.average(yk[c], weights=w)), float(np.average(pk, weights=w))
                sy = np.sqrt(np.average((yk[c] - my_) ** 2, weights=w))
                def spread(s):
                    o = out_vals(Pk[c], U[c], s, 0.0, 0.5, mp_, my_)[Mk[c]]
                    return np.sqrt(np.average((o - np.average(o, weights=w)) ** 2, weights=w))
                s_full = min(np.arange(0.5, 8.01, 0.1), key=lambda s: abs(spread(s) - sy))
                full[c] = [float(s_full), 0.0, 0.5, mp_, my_]
            curf = {c: S_of(c, *full[c]) for c in range(4)}
            for c in range(4):
                rest = sum(curf[d] for d in range(4) if d != c)
                best = max(((wp_of(rest + S_of(c, full[c][0], 0.0, h, full[c][3], full[c][4])), h) for h in H_GRID))
                full[c][2] = best[1]
                curf[c] = S_of(c, *full[c])
            params[f"fold{f}_t{k}"] = dict(stair=stair, flat=flat, full=full)
            # apply to the other half
            for c in range(4):
                tsel = te & (cls == c)
                Pc = P[tsel][..., k]
                results["snap1"][tsel, :, k] = out_vals(Pc, U[c], 1.0, 0.0, 0.5)
                results["stair"][tsel, :, k] = out_vals(Pc, U[c], *stair[c])
                results["flat"][tsel, :, k] = out_vals(Pc, U[c], *flat[c])
                results["full"][tsel, :, k] = out_vals(Pc, U[c], *full[c])
            print(f"fold {f} t{k}: stair {stair} | flat {flat} | full {full}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    for v, A in results.items():
        np.save(OUT / f"{v}_H.npy", A)
    (OUT / "params.json").write_text(json.dumps(params, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ table
    N, L, _ = Y.shape
    AGE = np.zeros(Y.shape, np.int32)
    LEN = np.zeros(Y.shape, np.int32)
    for i in range(N):
        for k in range(2):
            st = np.r_[0, np.flatnonzero(np.diff(Y[i, :, k]) != 0) + 1]
            for s_, e in zip(st, np.r_[st[1:], L]):
                AGE[i, s_:e, k] = np.arange(e - s_)
                LEN[i, s_:e, k] = e - s_
    Ms = np.repeat(M[..., None], 2, axis=2)
    big = (np.abs(Yc) >= 1.0) & (LEN >= 50) & Ms
    rows = np.zeros(Y.shape, bool)
    rows[:, NL.WARMUP + 1:] = True

    def stats(A):
        mo = NL.seq_moments(Y, A, M)
        wp = float(NL.wp_from_moments(mo.sum(0))[0])
        b = NL.paired_bootstrap(mo, NL.seq_moments(Y, P, M), n_boot=2000, seed=0)
        Ac = np.clip(A, -2, 2)
        same = np.zeros(Y.shape, bool)
        same[:, 1:] = Ac[:, 1:] == Ac[:, :-1]
        reach = float((np.sign(Yc[big]) * Ac[big]).mean() / np.abs(Yc[big]).mean())
        return wp, b, float(same[rows].mean()), reach

    refs = {"raw (LB-best)": P,
            "quantile map": PP.apply_maps(P, Y, M, cls, fold, "qmap", per_class=True),
            "weighted map (pink)": PP.apply_maps(P, Y, M, cls, fold, "wqmap", per_class=True),
            "snap to ticks, s=1": results["snap1"], "staircase tuned for the metric": results["stair"],
            "flat staircase (+hold rule)": results["flat"], "full-range flat staircase": results["full"]}
    ysame = np.zeros(Y.shape, bool)
    ysame[:, 1:] = Y[:, 1:] == Y[:, :-1]
    lines = ["# Staircase ceiling (LB-best raw predictions on H, 2-fold cross-fit)", "",
             f"Target itself: flat on {ysame[rows].mean():.1%} of rows; reach 1.000.", "",
             "| output | H WP | vs raw (95% CI) | rows flat (= previous row) | reach in long big holds (as plotted) |",
             "|---|---|---|---|---|"]
    for name, A in refs.items():
        wp, b, flat_share, reach = stats(A)
        lines.append(f"| {name} | {wp:.4f} | {b['delta']:+.4f} [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}] | "
                     f"{flat_share:.1%} | {reach:.2f} |")
    txt = "\n".join(lines)
    print(txt)
    (OUT / "RESULTS.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
