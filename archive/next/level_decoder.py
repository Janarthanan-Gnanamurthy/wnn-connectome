"""Make the output MOVE like the target: a causal level-tracking decoder on top of a model's raw predictions.

Per tick class and target: a belief over integer tick levels (|value| <= 2) updated row by row (forward filter):
    belief_t  ~  emission(p_t | level)^kappa  *  (T^T belief_{t-1})
T  = the TARGET's own row-to-row level transition matrix (how often it stays, how far it jumps, how it reverts),
emission = Gaussian of the raw prediction given the level (mean/spread per level, fitted on the other half of H),
output = the most likely level x u (a staircase that holds unless the evidence builds up).
kappa (evidence temper) is tuned so the output's jump rate matches the target's, NOT for the score.
Fitted on one half of H (sequences, alternating) and applied to the other half.

    ../venv/Scripts/python.exe level_decoder.py   -> runs/stair_20261104/decoder_H.npy + look stats (runs/stair_20261104/LOOK.md)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_postproc as PP  # noqa: E402
import plot_top3 as T  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"
KAPPAS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
START = NL.WARMUP + 1


def nlev(u: float) -> int:
    return int(round(2.0 / u))


def pav(y, w):
    """isotonic (non-decreasing) weighted fit, pool-adjacent-violators."""
    blocks = []                                    # [mean, weight, count]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            m2, w2, c2 = blocks.pop()
            m1, w1, c1 = blocks.pop()
            blocks.append([(m1 * w1 + m2 * w2) / (w1 + w2), w1 + w2, c1 + c2])
    return np.concatenate([[m] * c for m, _, c in blocks])


def fit(P, Y, u):
    """P, Y: (n, L) raw prediction / target of one class+target on the fit half -> (levels, mu, sd, Tm, prior)."""
    N = nlev(u)
    lv = np.arange(-N, N + 1)
    t = np.clip(np.rint(np.clip(Y[:, START:], -2, 2) / u), -N, N).astype(int) + N
    p = P[:, START:]
    K = len(lv)
    cnt = np.bincount(t.ravel(), minlength=K).astype(np.float64)
    s1 = np.bincount(t.ravel(), weights=p.ravel(), minlength=K)
    s2 = np.bincount(t.ravel(), weights=(p * p).ravel(), minlength=K)
    # linear backbone for sparse levels, shrink per-level means/spreads toward it
    A = np.c_[np.ones(K), lv]
    wls = np.linalg.lstsq(A * np.sqrt(cnt)[:, None], (s1 / np.maximum(cnt, 1)) * np.sqrt(cnt), rcond=None)[0]
    lin = A @ wls
    mean = np.where(cnt > 0, s1 / np.maximum(cnt, 1), lin)
    var = np.where(cnt > 1, s2 / np.maximum(cnt, 1) - mean ** 2, np.nan)
    pooled = np.nansum(var * cnt) / cnt[cnt > 1].sum()
    k0 = 200.0
    mu = (cnt * mean + k0 * lin) / (cnt + k0)
    vv = (cnt * np.nan_to_num(var, nan=pooled) + k0 * pooled) / (cnt + k0)
    sd = np.sqrt(np.maximum(vv, 1e-4))   # per-level spread (one shared spread / monotone means: worse histograms)
    # target transition matrix (row-to-row), lightly smoothed
    Tm = np.full((K, K), 0.05)
    np.add.at(Tm, (t[:, :-1].ravel(), t[:, 1:].ravel()), 1.0)
    Tm /= Tm.sum(1, keepdims=True)
    prior = (cnt + 1) / (cnt + 1).sum()
    return lv, mu, sd, Tm, prior


def decode(P, u, model, kappa):
    """Forward filter + per-row MAP level. P (n, L) -> values (n, L)."""
    lv, mu, sd, Tm, prior = model
    n, L = P.shape
    b = np.tile(prior, (n, 1))
    out = np.zeros((n, L), np.float32)
    logc = -np.log(sd)
    for t in range(L):
        if t > 0:
            b = b @ Tm
        z = (P[:, t:t + 1] - mu[None, :]) / sd[None, :]
        le = kappa * (logc[None, :] - 0.5 * z * z)
        le -= le.max(1, keepdims=True)
        b = b * np.exp(le)
        b /= b.sum(1, keepdims=True)
        out[:, t] = lv[np.argmax(b, 1)] * u
    return out


def look_stats(A, Y, cls, k, sel_cls=None, discrete=True):
    """Movement statistics on rows >= START of one target: flat share, jumps / 1000 rows, mean |jump| (ticks),
    mean hold length, level-histogram distance to the target (W1, in ticks)."""
    res = {}
    for c in range(4) if sel_cls is None else [sel_cls]:
        s = cls == c
        u = NL.UNITS[c]
        a = np.clip(A[s][:, START:, k], -2, 2) / u
        d = np.diff(a, axis=1)
        ch = np.abs(d) > 1e-6
        flat = 1 - ch.mean()
        jumps = ch.mean() * 1000
        js = np.abs(d[ch]).mean() if ch.any() else 0.0
        hold = 1.0 / max(ch.mean(), 1e-9)
        y = np.clip(Y[s][:, START:, k], -2, 2) / u
        qs = np.linspace(0.005, 0.995, 199)
        w1 = np.abs(np.quantile(a, qs) - np.quantile(y, qs)).mean()
        res[c] = (flat, jumps, js, hold, w1)
    return res


def main():
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    P = T.load_src(*T.LBBEST["src"][0], H)
    fold = np.arange(len(H)) % 2
    out = np.zeros_like(P)
    chosen = {}
    for f in (0, 1):
        tr, te = fold == f, fold != f
        for c in range(4):
            u = float(NL.UNITS[c])
            for k in range(2):
                a, b_ = tr & (cls == c), te & (cls == c)
                model = fit(P[a][..., k], Y[a][..., k], u)
                # tune kappa on the fit half so the decoded jump rate matches the target's
                yt = np.clip(Y[a][:, START:, k], -2, 2)
                tgt_rate = (np.abs(np.diff(yt, axis=1)) > 1e-6).mean()
                sub = np.flatnonzero(a)[:12]          # a subset of fit sequences keeps the search fast
                best = None
                for kap in KAPPAS:
                    dec = decode(P[sub][..., k], u, model, kap)
                    rate = (np.abs(np.diff(dec[:, START:], axis=1)) > 1e-6).mean()
                    gap = abs(np.log(max(rate, 1e-6) / tgt_rate))
                    if best is None or gap < best[0]:
                        best = (gap, kap, rate)
                chosen[(f, c, k)] = (best[1], best[2], tgt_rate)
                out[b_, :, k] = decode(P[b_][..., k], u, model, best[1])
                print(f"fold {f} class {c} t{k}: kappa {best[1]}  jump rate {best[2]:.3f} vs target {tgt_rate:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "decoder_H.npy", out)

    # ---- second approach: quantile map onto the target's level distribution (ALL rows) + a hold rule (hysteresis h)
    import staircase as SC
    Q = np.linspace(0, 1, 2001)
    qmh = np.zeros_like(P)
    for f in (0, 1):
        tr, te = fold == f, fold != f
        for c in range(4):
            u = float(NL.UNITS[c])
            for k in range(2):
                a, b_ = tr & (cls == c), te & (cls == c)
                xs = np.quantile(P[a][:, START:, k], Q)
                ys = np.quantile(np.clip(Y[a][:, START:, k], -2, 2), Q)
                tgt_rate = (np.abs(np.diff(np.clip(Y[a][:, START:, k], -2, 2), axis=1)) > 1e-6).mean()
                sub = np.flatnonzero(a)[:12]
                best = None
                for h in [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]:
                    lv = SC.levels(np.interp(P[sub][..., k], xs, ys) / u, h)
                    rate = (np.abs(np.diff(lv[:, START:], axis=1)) > 1e-6).mean()
                    gap = abs(np.log(max(rate, 1e-6) / tgt_rate))
                    if best is None or gap < best[0]:
                        best = (gap, h, rate)
                qmh[b_, :, k] = np.clip(SC.levels(np.interp(P[b_][..., k], xs, ys) / u, best[1]) * u, -2, 2)
                print(f"QM+hold fold {f} class {c} t{k}: h {best[1]}  jump rate {best[2]:.3f} vs target {tgt_rate:.3f}", flush=True)
    np.save(OUT / "qmhold_H.npy", qmh)

    outputs = {"target": Y, "raw (LB-best)": P,
               "quantile map": PP.apply_maps(P, Y, M, cls, fold, "qmap", per_class=True),
               "weighted map (pink)": PP.apply_maps(P, Y, M, cls, fold, "wqmap", per_class=True),
               "snap to ticks": np.load(OUT / "snap1_H.npy"), "full-range staircase": np.load(OUT / "full_H.npy"),
               "level decoder": out, "quantile map + hold rule": qmh}
    lines = ["# How the outputs MOVE compared with the target (H, rows after warm-up, both targets, per tick class)", "",
             "flat = share of rows equal to the previous row; jumps per 1000 rows; mean jump size in ticks; mean hold length "
             "in rows; hist gap = mean distance between the output's and the target's level quantiles, in ticks (0 = same distribution).",
             ""]
    for c in range(4):
        lines += [f"## {T.CLASS_SHORT[c]}", "", "| output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |",
                  "|---|---|---|---|---|---|"]
        for name, A in outputs.items():
            st = [look_stats(A, Y, cls, k, c)[c] for k in range(2)]
            v = np.mean(st, axis=0)
            lines.append(f"| {name} | {v[0]:.1%} | {v[1]:.0f} | {v[2]:.2f} | {v[3]:.1f} | {v[4]:.2f} |")
        lines.append("")
    wp = {name: float(NL.wp_from_moments(NL.seq_moments(Y, A, M).sum(0))[0]) for name, A in outputs.items() if name != "target"}
    lines += ["(score, for reference only: " + ", ".join(f"{n} {v:.3f}" for n, v in wp.items()) + ")"]
    txt = "\n".join(lines)
    print(txt)
    (OUT / "LOOK.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
