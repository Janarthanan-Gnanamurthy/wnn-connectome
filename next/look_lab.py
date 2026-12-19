"""Look lab: scorecard for outputs that should MOVE like the target, and the marker-gated level decoder.

Scorecard (held-out H, rows after warm-up, both targets, per tick class):
  peaks/lows : share of |target|-weighted rows where the output sits on the target's EXACT tick level (and within 1 tick),
               for big levels (|target| >= 1) and small ones (0 < |target| < 1); levels after clipping to +-2
  jumps      : output jumps per 1000 rows while the target holds (no target change within +-5 rows), and on rows without a
               change marker (the target can only change on marker rows: a6 == -5.19934)
  flat       : share of rows equal to the previous row (target: 86-96%); histogram gap (ticks)
  score      : decoded weighted Pearson (reference only)

Marker-gated decoder (on the level head's per-row posteriors, hybrid NN/HMM):
  log-belief  l_t = rho * l_{t-1}  [ + level transition, ONLY on marker rows, from the target's own marker-row statistics ]
                    + kappa * (log posterior_t - log prior)
  output = most likely level, with hysteresis: it only switches when the new level beats the current one by delta (log units);
  with out_gate the output may only switch on marker rows. Fitted on one half of H (sequences), shown on the other.

    ../venv/Scripts/python.exe look_lab.py posteriors --run ftLVpre_H --tag LVpre   (GPU ~1 min, saves per-class log posteriors)
    ../venv/Scripts/python.exe look_lab.py gated --tag LVpre                         (CPU: tune + decode + scorecard)
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import level as LV  # noqa: E402
import lbf  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"
START = NL.WARMUP + 1


def markers_H(H):
    f = OUT / "markers_H.npy"
    if f.exists():
        return np.load(f)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(NL.VALID_PQ))
    mk = np.stack([np.abs(pf.read_row_group(int(g), columns=["a6"])["a6"].to_numpy() - lbf.MARKER_VALUE) < lbf.MARKER_TOL
                   for g in H])
    np.save(f, mk)
    return mk


# ----------------------------------------------------------------------------------------------- scorecard
def scorecard(A, Y, M, cls, mk):
    """-> dict class -> metrics (also 'all'), A/Y (n, L, 2) in H order."""
    res = {}
    groups = [(c, cls == c) for c in range(4)] + [("all", np.ones_like(cls, bool))]
    for key, sel in groups:
        if not sel.any():
            continue
        acc = dict(wbig=0.0, hbig=0.0, h1big=0.0, wsmall=0.0, hsmall=0.0, h1small=0.0, rows=0, flat=0, jumps=0,
                   false=0, nomark=0, obig=0, obig_hit=0)
        lvl_n, lvl_h = {}, {}                                 # per target level (value): rows, exact hits
        for i in np.flatnonzero(sel):
            u = NL.UNITS[cls[i]]
            for k in range(2):
                y = np.clip(Y[i, START:, k], -2, 2)
                a = np.clip(A[i, START:, k], -2, 2)
                ly, la = np.rint(y / u), np.rint(a / u)
                w = np.abs(y)
                big, small = w >= 1.0, (w > 0) & (w < 1.0)
                hit, hit1 = la == ly, np.abs(la - ly) <= 1
                acc["wbig"] += w[big].sum(); acc["hbig"] += w[big & hit].sum(); acc["h1big"] += w[big & hit1].sum()
                acc["wsmall"] += w[small].sum(); acc["hsmall"] += w[small & hit].sum(); acc["h1small"] += w[small & hit1].sum()
                for v in np.unique(ly[ly != 0]):
                    sl = ly == v
                    key_ = round(float(v) * u, 4)
                    lvl_n[key_] = lvl_n.get(key_, 0) + int(sl.sum())
                    lvl_h[key_] = lvl_h.get(key_, 0) + int((sl & hit).sum())
                ob = np.abs(a) >= 1.0                       # output on a big level: is the target really there?
                acc["obig"] += ob.sum(); acc["obig_hit"] += (ob & hit).sum()
                ch = np.r_[False, np.abs(np.diff(a)) > 1e-6]
                ych = np.r_[False, np.diff(y) != 0]
                near = np.convolve(ych.astype(int), np.ones(11, int), "same") > 0
                acc["rows"] += len(a); acc["flat"] += (~ch).sum(); acc["jumps"] += ch.sum()
                acc["false"] += (ch & ~near).sum(); acc["nomark"] += (ch & ~mk[i, START:]).sum()
        r = acc["rows"]
        lv_ok = [v for v in lvl_n if lvl_n[v] >= 200]
        macro = (sum(abs(v) * lvl_h[v] / lvl_n[v] for v in lv_ok) / max(sum(abs(v) for v in lv_ok), 1e-9)) if lv_ok else 0.0
        res[key] = dict(macro_recall=macro,
                        all_exact=(acc["hbig"] + acc["hsmall"]) / max(acc["wbig"] + acc["wsmall"], 1e-9),
                        peak_precision=acc["obig_hit"] / max(acc["obig"], 1),
                        peak_exact=acc["hbig"] / max(acc["wbig"], 1e-9), peak_1tick=acc["h1big"] / max(acc["wbig"], 1e-9),
                        small_exact=acc["hsmall"] / max(acc["wsmall"], 1e-9), small_1tick=acc["h1small"] / max(acc["wsmall"], 1e-9),
                        flat=acc["flat"] / r, jumps=1000 * acc["jumps"] / r, false_jumps=1000 * acc["false"] / r,
                        nomarker_jumps=1000 * acc["nomark"] / r)
    return res


def wp(A, Y, M):
    return float(NL.wp_from_moments(NL.seq_moments(Y, A, M).sum(0))[0])


# ----------------------------------------------------------------------------------------------- posteriors
def cmd_posteriors(a):
    import torch
    import level_eval as LE
    rd = sorted((HERE / "runs").glob(a.run + "_2*"))[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LE.load_level_model(rd / "checkpoints" / f"epoch{a.epoch:03d}.pt", device)
    H = NL.heldout_groups()
    cls = NL.valid_classes()[H]
    pos, LPc, mass = LE.posteriors(model, H, cls, device)
    for c in range(4):
        np.save(OUT / f"logp_{a.tag}_c{c}.npy", LPc[c])
    print(f"{rd.name}: saved log posteriors (true-class mass {mass:.4f})")


# ----------------------------------------------------------------------------------------------- gated decoder
def lse(x, axis=-1):
    m = x.max(axis, keepdims=True)
    return m + np.log(np.exp(x - m).sum(axis, keepdims=True))


def decode_gated(LP, mk, u, K, prior, Tmk, kappa, rho, delta, out_gate):
    """LP (n, L, Kc) log posteriors, mk (n, L) markers -> staircase values (n, L)."""
    n, L, Kc = LP.shape
    vals = np.clip(np.arange(-K, K + 1) * u, -2, 2)
    lpri = np.log(prior)
    lb = np.tile(lpri, (n, 1))
    cur = np.argmax(lb, 1)
    ar = np.arange(n)
    out = np.zeros((n, L), np.float32)
    for t in range(L):
        if t > 0:
            lb = rho * lb
            m = mk[:, t]
            if m.any():
                x = lb[m]
                mx = x.max(1, keepdims=True)
                lb[m] = np.log(np.exp(x - mx) @ Tmk + 1e-300) + mx
        lb = lb + kappa * (LP[:, t].astype(np.float64) - lpri)
        lb -= lse(lb)
        best = np.argmax(lb, 1)
        sw = (lb[ar, best] - lb[ar, cur]) > delta
        if out_gate:
            sw &= mk[:, t]
        cur = np.where(sw, best, cur)
        out[:, t] = vals[cur]
    return out


def fit_stats(Y, mk, idx_rows, u, K):
    """prior and marker-row transition matrix from the target on the given sequences (H positions)."""
    lv = np.clip(np.rint(np.clip(Y[idx_rows][:, START:], -2, 2) / u), -K, K).astype(int) + K
    m = mk[idx_rows][:, START + 1:]
    prior = np.bincount(lv.ravel(), minlength=2 * K + 1) + 1.0
    prior /= prior.sum()
    Tm = np.full((2 * K + 1, 2 * K + 1), 0.05)
    a, b = lv[:, :-1][m], lv[:, 1:][m]
    np.add.at(Tm, (a, b), 1.0)
    Tm /= Tm.sum(1, keepdims=True)
    return prior, Tm


# out_gate=True cannot work (evidence for a new level arrives rows after the marker) -> off; alpha = prior scale
# (evidence = kappa * (log posterior - alpha * log prior); alpha 1 inflates rare edge levels when evidence accumulates)
GRID = dict(kappa=[0.1, 0.25, 0.5, 1.0], rho=[0.8, 0.9, 0.97, 1.0], delta=[0.0, 2.0, 4.0, 8.0], out_gate=[False],
            alpha=[0.0, 0.5, 1.0])
PRIOR_FLOOR = 1e-3


def decode_gated_batch(LP, mk, u, K, prior, Tmk, P):
    """All parameter settings at once. LP (n, L, Kc), mk (n, L), P list of (kappa, rho, delta, out_gate)
    -> values (len(P), n, L). One pass over the rows for every setting (batch = settings x sequences)."""
    n, L, Kc = LP.shape
    C = len(P)
    kap = np.repeat(np.array([p[0] for p in P], float), n)[:, None]
    rho = np.repeat(np.array([p[1] for p in P], float), n)[:, None]
    dl = np.repeat(np.array([p[2] for p in P], float), n)
    og = np.repeat(np.array([p[3] for p in P], bool), n)
    al = np.repeat(np.array([p[4] if len(p) > 4 else 1.0 for p in P], float), n)[:, None]
    vals = np.clip(np.arange(-K, K + 1) * u, -2, 2)
    lpri = np.log(np.maximum(prior, PRIOR_FLOOR))
    lb = np.tile(lpri, (C * n, 1))
    cur = np.argmax(lb, 1)
    ar = np.arange(C * n)
    out = np.zeros((C * n, L), np.float32)
    for t in range(L):
        mt = np.tile(mk[:, t], C)
        if t > 0:
            lb = rho * lb
            if mt.any():
                x = lb[mt]
                mx = x.max(1, keepdims=True)
                lb[mt] = np.log(np.exp(x - mx) @ Tmk + 1e-300) + mx
        lb = lb + kap * (np.tile(LP[:, t].astype(np.float64), (C, 1)) - al * lpri)
        lb -= lse(lb)
        best = np.argmax(lb, 1)
        sw = (lb[ar, best] - lb[ar, cur]) > dl
        sw &= mt | ~og
        cur = np.where(sw, best, cur)
        out[:, t] = vals[cur]
    return out.reshape(C, n, L)


def tune_score(sc):
    """priority: exact levels weighted by |target| like the metric (peaks count more by themselves), then few unwanted
    jumps. (Counting big levels double let the tuner park the output on one common big level.)"""
    # the metric itself (|y|-weighted: a missed peak and a false peak both cost), minus a small cost per unwanted jump.
    # Hand-built hit objectives were gamed: always-one-big-level, always-the-common-small-level, over-visiting rare peaks.
    return sc["wp"] - 0.002 * sc["false_jumps"]


def _job(args):
    """one (class, fold): tune on the fit half (subset), decode the other half. Runs in a worker process."""
    tag, c, f, tune_seqs = args
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    mk = markers_H(H)
    fold = np.arange(len(H)) % 2
    P = np.flatnonzero(cls == c)
    LP = np.load(OUT / f"logp_{tag}_c{c}.npy", mmap_mode="r")
    u, K = float(NL.UNITS[c]), LV.KMAX[c]
    trp, tep = np.flatnonzero(fold[P] == f), np.flatnonzero(fold[P] != f)
    sub = trp[:tune_seqs]
    stats = [fit_stats(Y[..., k], mk, P[trp], u, K) for k in range(2)]
    settings = list(itertools.product(*GRID.values()))
    A = np.zeros((len(settings), len(sub), NL.SEQ_LEN, 2), np.float16)
    for k in range(2):
        A[..., k] = decode_gated_batch(np.asarray(LP[sub][:, :, k, :]), mk[P[sub]], u, K, *stats[k], settings)
    scored = []
    for j, st in enumerate(settings):
        Aj = A[j].astype(np.float32)
        sc = scorecard(Aj, Y[P[sub]], M[P[sub]], cls[P[sub]], mk[P[sub]])[c]
        v_ = wp(Aj, Y[P[sub]], M[P[sub]])
        sc["wp"] = v_ if np.isfinite(v_) else -1.0          # a constant output has no correlation (was +inf)
        scored.append((tune_score(sc), j, sc))
    v, j, sc = max(scored, key=lambda x: x[0])
    best = settings[j]
    dec = np.zeros((len(tep), NL.SEQ_LEN, 2), np.float32)
    for k in range(2):
        dec[..., k] = decode_gated_batch(np.asarray(LP[tep][:, :, k, :]), mk[P[tep]], u, K, *stats[k], [best])[0]
    table = [dict(kappa=s_[0], rho=s_[1], delta=s_[2], out_gate=s_[3], alpha=s_[4], **x[2]) for s_, x in
             zip(settings, sorted(scored, key=lambda z: z[1]))]
    return c, f, P[tep], dec, dict(kappa=best[0], rho=best[1], delta=best[2], out_gate=best[3], alpha=best[4]), sc, table


def cmd_gated(a):
    import multiprocessing as mp
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    mk = markers_H(H)
    out = np.zeros(Y.shape, np.float32)
    chosen, tables = {}, {}
    t0 = time.time()
    jobs = [(a.tag, c, f, a.tune_seqs) for c in range(4) for f in (0, 1)]
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for c, f, tep_pos, dec, best, sc, table in pool.imap_unordered(_job, jobs):
            out[tep_pos] = dec
            chosen[f"class{c}_fold{f}"] = best
            tables[f"class{c}_fold{f}"] = table
            print(f"class {c} fold {f}: {best}  (fit-half class score {sc['wp']:.3f}, peaks exact {sc['peak_exact']:.3f}, "
                  f"false jumps {sc['false_jumps']:.1f}/1000)  {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / f"gated_{a.tag}_H.npy", out)
    (OUT / f"gated_{a.tag}_params.json").write_text(json.dumps(dict(chosen=chosen, grid=tables), indent=1, default=float),
                                                     encoding="utf-8")
    report(a.tag, Y, M, cls, mk)


def report(tag, Y, M, cls, mk):
    outs = {"raw output, rounded to ticks (LB-best)": np.load(OUT / "snap1_H.npy"),
            "decoder on the single prediction": np.load(OUT / "decoder_H.npy"),
            "LVpre (level head + filter)": np.load(OUT / f"headdec_{tag}_H.npy"),
            "LVpre + marker-gated decoder": np.load(OUT / f"gated_{tag}_H.npy")}
    tgt = scorecard(Y, Y, M, cls, mk)
    lines = ["# Look scorecard (held-out H, rows after warm-up, both targets)", "",
             "peaks = |target|-weighted share of rows on the EXACT target level, big levels |y| >= 1 (within 1 tick in brackets); "
             "small = 0 < |y| < 1; false jumps = output jumps per 1000 rows while the target holds (+-5 rows); "
             "no-marker jumps = jumps on rows where the target cannot change.", ""]
    for key in [0, 1, 2, 3, "all"]:
        name = T_SHORT[key]
        lines += [f"## {name}", "", "| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        t = tgt[key]
        lines.append(f"| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | {t['flat']:.1%} | {t['jumps']:.0f} | {t['false_jumps']:.1f} | {t['nomarker_jumps']:.1f} |")
        for n_, A in outs.items():
            s = scorecard(A, Y, M, cls, mk)[key]
            lines.append(f"| {n_} | {s['macro_recall']:.3f} | {s['all_exact']:.3f} | {s['peak_exact']:.3f} ({s['peak_1tick']:.3f}) | {s['peak_precision']:.3f} | {s['small_exact']:.3f} ({s['small_1tick']:.3f}) | "
                         f"{s['flat']:.1%} | {s['jumps']:.0f} | {s['false_jumps']:.1f} | {s['nomarker_jumps']:.1f} |")
        lines.append("")
    lines.append("(decoded score, reference only: " + ", ".join(f"{n_} {wp(A, Y, M):.3f}" for n_, A in outs.items()) + ")")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"SCORECARD_{tag}.md").write_text(txt + "\n", encoding="utf-8")


T_SHORT = {0: "u 0.125 (fine)", 1: "u 0.241", 2: "u 0.469", 3: "u 0.657 (coarse)", "all": "all classes"}


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p1 = sp.add_parser("posteriors"); p1.add_argument("--run", required=True); p1.add_argument("--epoch", type=int, default=6)
    p1.add_argument("--tag", required=True)
    p2 = sp.add_parser("gated"); p2.add_argument("--tag", required=True); p2.add_argument("--tune-seqs", type=int, default=12)
    p2.add_argument("--workers", type=int, default=8)
    p2.add_argument("--out-tag", default=None, help="name of the decoded output (default: the --tag)")
    p3 = sp.add_parser("holdmean"); p3.add_argument("--tag", required=True); p3.add_argument("--tune-seqs", type=int, default=16)
    p3.add_argument("--workers", type=int, default=8)
    p4 = sp.add_parser("decode"); p4.add_argument("--tag", required=True); p4.add_argument("--workers", type=int, default=8)
    p4.add_argument("--W", type=int, default=20); p4.add_argument("--R", type=int, default=60)
    p4.add_argument("--ref", default="LVpre", help="reference arm shown next to it (its settle_<ref>_H.npy)")
    p4.add_argument("--reweight", default="none", choices=["none", "absy", "sqrty"],
                    help="undo the level-loss row weights the head was trained with (prior correction)")
    p4.add_argument("--out-tag", default=None)
    a = ap.parse_args()
    {"posteriors": cmd_posteriors, "gated": cmd_gated, "holdmean": cmd_holdmean, "decode": cmd_decode}[a.cmd](a)



# ================================================================================================ hold-mean decoder
# Inside a hold (no change marker) the target is constant, so judge the WHOLE hold: output = level with the best
# AVERAGE log-support since the hold began (a short spike cannot outvote a long consistent stretch). At a marker the
# running average is only partly reset (the marker means t0 OR t1 changed): kept with weight w = P(this target's
# level stays | marker), measured on the fit half. Partial prior division alpha; hysteresis delta on the averages.
def stay_at_marker(Y, mk, rows, u, K):
    lv = np.clip(np.rint(np.clip(Y[rows][:, START:], -2, 2) / u), -K, K)
    m = mk[rows][:, START + 1:]
    return float((lv[:, 1:][m] == lv[:, :-1][m]).mean())


def decode_holdmean_batch(LP, mk, u, K, prior, w_stay, P):
    """P list of (alpha, delta, rho). LP (n, L, Kc) log posteriors -> values (len(P), n, L)."""
    n, L, Kc = LP.shape
    C = len(P)
    al = np.repeat(np.array([p[0] for p in P], float), n)[:, None]
    dl = np.repeat(np.array([p[1] for p in P], float), n)
    rho = np.repeat(np.array([p[2] for p in P], float), n)
    vals = np.clip(np.arange(-K, K + 1) * u, -2, 2)
    lpri = np.log(np.maximum(prior, PRIOR_FLOOR))
    S = np.zeros((C * n, Kc))
    N = np.zeros(C * n)
    cur = np.zeros(C * n, int)
    ar = np.arange(C * n)
    out = np.zeros((C * n, L), np.float32)
    for t in range(L):
        mt = np.tile(mk[:, t], C)
        if t > 0:
            f = rho * np.where(mt, w_stay, 1.0)
            S *= f[:, None]
            N *= f
        S += np.tile(LP[:, t].astype(np.float64), (C, 1)) - al * lpri
        N += 1.0
        mean = S / N[:, None]
        best = np.argmax(mean, 1)
        if t == 0:
            cur = best
        sw = (mean[ar, best] - mean[ar, cur]) > dl
        cur = np.where(sw, best, cur)
        out[:, t] = vals[cur]
    return out.reshape(C, n, L)


HM_GRID = dict(alpha=[0.0, 0.5, 1.0], delta=[0.05, 0.15, 0.3, 0.6, 1.0], rho=[1.0, 0.995, 0.98])


def look_gap(A, Y, cls, c):
    """look-based tuning target: histogram gap (ticks) + 2 |log(jump-rate ratio)| vs the target (rows after warm-up)."""
    import level_decoder as LD
    st = [LD.look_stats(A, Y, cls, k, c)[c] for k in range(2)]
    tg = [LD.look_stats(Y, Y, cls, k, c)[c] for k in range(2)]
    gap = np.mean([s[4] for s in st])
    rate = np.mean([s[1] for s in st]); trate = np.mean([t[1] for t in tg])
    return gap + 2 * abs(np.log(max(rate, 1e-3) / trate))


def _job_hm(args):
    tag, c, f, tune_seqs = args
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    cls = NL.valid_classes()[H]
    mk = markers_H(H)
    fold = np.arange(len(H)) % 2
    P = np.flatnonzero(cls == c)
    LP = np.load(OUT / f"logp_{tag}_c{c}.npy", mmap_mode="r")
    u, K = float(NL.UNITS[c]), LV.KMAX[c]
    trp, tep = np.flatnonzero(fold[P] == f), np.flatnonzero(fold[P] != f)
    sub = trp[:tune_seqs]
    pri = [fit_stats(Y[..., k], mk, P[trp], u, K)[0] for k in range(2)]
    ws = [stay_at_marker(Y[..., k], mk, P[trp], u, K) for k in range(2)]
    settings = list(itertools.product(*HM_GRID.values()))
    A = np.zeros((len(settings), len(sub), NL.SEQ_LEN, 2), np.float16)
    for k in range(2):
        A[..., k] = decode_holdmean_batch(np.asarray(LP[sub][:, :, k, :]), mk[P[sub]], u, K, pri[k], ws[k], settings)
    clsub = cls[P[sub]]
    scored = [(look_gap(A[j].astype(np.float32), Y[P[sub]], clsub, c), j) for j in range(len(settings))]
    v, j = min(scored)
    best = settings[j]
    dec = np.zeros((len(tep), NL.SEQ_LEN, 2), np.float32)
    for k in range(2):
        dec[..., k] = decode_holdmean_batch(np.asarray(LP[tep][:, :, k, :]), mk[P[tep]], u, K, pri[k], ws[k], [best])[0]
    return c, f, P[tep], dec, dict(alpha=best[0], delta=best[1], rho=best[2], w_stay=ws, look_gap=v)


def cmd_holdmean(a):
    import multiprocessing as mp
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    mk = markers_H(H)
    out = np.zeros(Y.shape, np.float32)
    chosen = {}
    jobs = [(a.tag, c, f, a.tune_seqs) for c in range(4) for f in (0, 1)]
    t0 = time.time()
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for c, f, tep_pos, dec, best in pool.imap_unordered(_job_hm, jobs):
            out[tep_pos] = dec
            chosen[f"class{c}_fold{f}"] = best
            print(f"class {c} fold {f}: {best}  {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / f"holdmean_{a.tag}_H.npy", out)
    (OUT / f"holdmean_{a.tag}_params.json").write_text(json.dumps(chosen, indent=1, default=float), encoding="utf-8")
    import level_decoder as LD
    for c in range(4):
        for name, A in [("target", Y), ("LVpre", np.load(OUT / f"headdec_{a.tag}_H.npy")), ("hold-mean", out)]:
            v = np.mean([LD.look_stats(A, Y, cls, k, c)[c] for k in range(2)], axis=0)
            sc = scorecard(A, Y, M, cls, mk)[c]
            print(f"class {c} {name:<10s} flat {v[0]:.1%} jumps/1000 {v[1]:.0f} hist gap {v[4]:.2f} | false jumps {sc['false_jumps']:.1f} "
                  f"no-marker jumps {sc['nomarker_jumps']:.1f} | peaks exact {sc['peak_exact']:.3f} precision {sc['peak_precision']:.3f}")


# ================================================================================================ LVpre-style decode + settle
def _job_hybrid(args):
    """LVpre's decoder (level_eval.py): prior and row-to-row transitions of the target on the fit half, kappa tuned
    on 12 fit sequences to match the target's jump rate, then the other half decoded."""
    import level_eval as LE
    tag, c, f, reweight = args
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    cls = NL.valid_classes()[H]
    fold = np.arange(len(H)) % 2
    P = np.flatnonzero(cls == c)
    LPall = np.load(OUT / f"logp_{tag}_c{c}.npy", mmap_mode="r")
    u, K = float(NL.UNITS[c]), LV.KMAX[c]
    lw = np.zeros(2 * K + 1)
    if reweight != "none":       # undo the level-loss row weights: p(level) / w(level), renormalised
        av = np.abs(np.clip(np.arange(-K, K + 1) * u, -2, 2))
        lw = np.log((av if reweight == "absy" else np.sqrt(av)) + 0.1)
    tr, te = fold[P] == f, fold[P] != f
    dec = np.zeros((int(te.sum()), NL.SEQ_LEN, 2), np.float32)
    kap_used = []
    for k in range(2):
        LP = np.asarray(LPall[:, :, k, :], dtype=np.float32)
        if reweight != "none":
            LP = LP - lw[None, None, :].astype(np.float32)
            LP = LP - np.log(np.exp(LP - LP.max(-1, keepdims=True)).sum(-1, keepdims=True)) - LP.max(-1, keepdims=True)
        idx = np.clip(np.rint(Y[P][:, :, k] / u), -K, K).astype(int) + K
        ti = idx[tr][:, START:]
        prior = (np.bincount(ti.ravel(), minlength=2 * K + 1) + 1.0)
        prior /= prior.sum()
        Tm = np.full((2 * K + 1, 2 * K + 1), 0.05)
        np.add.at(Tm, (ti[:, :-1].ravel(), ti[:, 1:].ravel()), 1.0)
        Tm /= Tm.sum(1, keepdims=True)
        tgt = (np.diff(ti, axis=1) != 0).mean()
        sub = np.flatnonzero(tr)[:12]
        best = None
        for kap in LE.KAPPAS:
            d = LE.decode_logp(LP[sub], u, K, prior, Tm, kap)
            rate = (np.abs(np.diff(d[:, START:], axis=1)) > 1e-6).mean()
            gap = abs(np.log(max(rate, 1e-6) / tgt))
            if best is None or gap < best[0]:
                best = (gap, kap)
        dec[:, :, k] = LE.decode_logp(LP[te], u, K, prior, Tm, best[1])
        kap_used.append(best[1])
    return c, f, P[te], dec, kap_used


def settle(D, mk, W=20, R=60):
    """after each change marker follow D for W rows, then hold until the next marker, unless D keeps another level R rows."""
    n, L, _ = D.shape
    out = D.copy()
    for k in range(2):
        since = np.full(n, 10 ** 9)
        run = np.zeros(n, int)
        cur = D[:, 0, k].copy()
        for t in range(L):
            since = np.where(mk[:, t], 0, since + 1)
            d = D[:, t, k]
            run = np.where((t > 0) & (d == D[:, max(t - 1, 0), k]), run + 1, 1)
            follow = (since <= W) | ((d != cur) & (run >= R))
            cur = np.where(follow, d, cur)
            out[:, t, k] = cur
    return out


def cmd_decode(a):
    import multiprocessing as mp
    import level_decoder as LD
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = NL.valid_classes()[H]
    mk = markers_H(H)
    D = np.zeros(Y.shape, np.float32)
    jobs = [(a.tag, c, f, a.reweight) for c in range(4) for f in (0, 1)]
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs))) as pool:
        for c, f, pos, dec, kap in pool.imap_unordered(_job_hybrid, jobs):
            D[pos] = dec
            print(f"class {c} fold {f}: kappa {kap}", flush=True)
    otag = a.out_tag or a.tag
    np.save(OUT / f"headdec_{otag}_H.npy", D)
    S_ = settle(D, mk, a.W, a.R)
    np.save(OUT / f"settle_{otag}_H.npy", S_)
    rows = [("target", Y), (f"{a.ref} + settling window", np.load(OUT / f"settle_{a.ref}_H.npy")) if (OUT / f"settle_{a.ref}_H.npy").exists() else None,
            (f"{otag} + filter", D), (f"{otag} + settling window", S_)]
    for c in list(range(4)) + ["all"]:
        print(f"-- {T_SHORT[c]}")
        for item in rows:
            if item is None:
                continue
            name, A = item
            sc = scorecard(A, Y, M, cls, mk)[c]
            g = (np.mean([LD.look_stats(A, Y, cls, k, c)[c][4] for k in range(2)]) if c != "all" else
                 np.mean([np.mean([LD.look_stats(A, Y, cls, k, cc)[cc][4] for k in range(2)]) for cc in range(4)]))
            print(f"   {name:<32s} flat {sc['flat']:.1%}  jumps/1000 {sc['jumps']:4.0f}  unwanted {sc['false_jumps']:5.1f}  "
                  f"peaks exact {sc['peak_exact']:.3f}  peak precision {sc['peak_precision']:.3f}  small exact {sc['small_exact']:.3f}  hist gap {g:.2f}")


if __name__ == "__main__":
    main()
