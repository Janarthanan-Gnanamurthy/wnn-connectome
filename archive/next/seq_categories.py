"""Categorise LB-best's per-sequence performance on H (CPU).
Quartiles of the per-sequence score (mean of t0/t1 weighted Pearson on scored rows) -> what sets them apart;
failure mode per sequence-target; how much of the pooled metric each group holds."""
import json
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

H = list(NL.heldout_groups())
n = len(H)
Y = np.clip(np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float64), -2, 2)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
P = np.clip(np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float64), -2, 2)
LA = np.clip(np.asarray(T.load_src(T.RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy", H), np.float64), -2, 2)
cls = NL.valid_classes()[H]
U = np.asarray(NL.UNITS)[cls]
F = json.loads((NEXT / "folds" / "folds_K5_chain2026.json").read_text())
par = list(range(F["n"]))


def find(a):
    while par[a] != a:
        par[a] = par[par[a]]
        a = par[a]
    return a


for a_, b_ in F["links"]:
    par[find(a_)] = find(b_)
Hs = set(H)
hasR = {find(g): True for g in range(F["n"]) if g not in Hs}
chained = np.array([hasR.get(find(g), False) for g in H])


def wp1(yy, pp):
    w = np.abs(yy)
    if w.sum() <= 0:
        return np.nan
    ym, pm = (w * yy).sum() / w.sum(), (w * pp).sum() / w.sum()
    v = np.sqrt((w * (yy - ym) ** 2).sum() * (w * (pp - pm) ** 2).sum())
    return (w * (yy - ym) * (pp - pm)).sum() / v if v > 0 else np.nan


rows = []
for i in range(n):
    m = M[i]
    st = dict(g=H[i], cls=int(cls[i]), chained=bool(chained[i]), scored=int(m.sum()))
    s_t = -(Y[i, :, 0] + Y[i, :, 1])
    st["wide_spread"] = float((np.rint(s_t[m] / U[i]) >= 2).mean())
    st["weight"] = float(np.abs(Y[i][m]).sum())
    mv_p, s_p = (P[i, :, 0] - P[i, :, 1]) / 2, -(P[i, :, 0] + P[i, :, 1])
    mv_t = (Y[i, :, 0] - Y[i, :, 1]) / 2
    for k in (0, 1):
        yy, pp = Y[i, m, k], P[i, m, k]
        big = np.abs(yy) >= 1
        w = np.abs(yy)
        st[f"wp{k}"] = wp1(yy, pp)
        st[f"la{k}"] = wp1(yy, LA[i, m, k])
        st[f"bigw{k}"] = float(w[big].sum() / max(w.sum(), 1e-9))
        st[f"sign{k}"] = float((np.sign(pp[big]) == np.sign(yy[big])).mean()) if big.any() else np.nan
        st[f"reach{k}"] = float(np.mean(np.sign(yy[big]) * pp[big]) / np.mean(np.abs(yy[big]))) if big.any() else np.nan
        sgn = -1.0 if k else 1.0
        o_spread = sgn * mv_p - s_t / 2
        o_move = sgn * mv_t - s_p / 2
        st[f"orc_spread{k}"] = wp1(yy, o_spread[m])
        st[f"orc_move{k}"] = wp1(yy, o_move[m])
    st["wp"] = np.nanmean([st["wp0"], st["wp1"]])
    st["la"] = np.nanmean([st["la0"], st["la1"]])
    rows.append(st)

wp = np.array([r["wp"] for r in rows])
q = np.quantile(wp, [0.25, 0.5, 0.75])
grp = np.digitize(wp, q)                           # 0 worst .. 3 best
names = ["worst quarter", "second", "third", "best quarter"]
Wtot = sum(r["weight"] for r in rows)
Mx = NL.seq_moments(Y, P, M)
print(f"H: 256 sequences, pooled score {NL.wp_from_moments(Mx.sum(0))[0]:.4f}; per-sequence score: median {np.median(wp):.3f}, "
      f"range {wp.min():.3f} to {wp.max():.3f}\n")
hdr = (f"{'group':14s} {'score range':>14s} {'pooled':>7s} {'weight':>7s} {'coarse':>7s} {'fine':>5s} {'chained':>8s} "
       f"{'big-row wt':>10s} {'sign big':>9s} {'reach big':>10s} {'2+ tick spread':>14s} {'LA50 teacher':>12s}")
print(hdr)
for gi in range(4):
    sel = grp == gi
    R_ = [r for r, s in zip(rows, sel) if s]
    f = lambda key: np.nanmean([r[key + "0"] for r in R_] + [r[key + "1"] for r in R_])  # noqa: E731
    print(f"{names[gi]:14s} {wp[sel].min():6.3f}-{wp[sel].max():6.3f} {NL.wp_from_moments(Mx[sel].sum(0))[0]:7.3f} "
          f"{100 * sum(r['weight'] for r in R_) / Wtot:6.0f}% {100 * np.mean([r['cls'] == 3 for r in R_]):6.0f}% "
          f"{100 * np.mean([r['cls'] == 0 for r in R_]):4.0f}% {100 * np.mean([r['chained'] for r in R_]):7.0f}% "
          f"{100 * f('bigw'):9.0f}% {100 * f('sign'):8.0f}% {f('reach'):10.2f} {100 * np.mean([r['wide_spread'] for r in R_]):13.0f}% "
          f"{np.nanmean([r['la'] for r in R_]):12.3f}")

print("\nby tick class (sequences, median per-sequence score, pooled score, share of the metric's weight):")
for c, nm in enumerate(["fine 0.125", "0.241", "0.469", "coarse 0.657"]):
    sel = cls == c
    print(f"   {nm:13s} {sel.sum():4d} seqs  median {np.median(wp[sel]):.3f}  pooled {NL.wp_from_moments(Mx[sel].sum(0))[0]:.3f}  "
          f"weight {100 * sum(r['weight'] for r, s in zip(rows, sel) if s) / Wtot:4.0f}%  "
          f"in worst quarter {np.sum(sel & (grp == 0)):3d}  in best quarter {np.sum(sel & (grp == 3)):3d}")

# failure modes for each sequence-target in the worst half
print("\nmain failure mode, sequence-targets in the worst half (score < median):")
modes = {}
for r, gi in zip(rows, grp):
    if gi > 1:
        continue
    for k in (0, 1):
        if np.isnan(r[f"wp{k}"]):
            continue
        if r[f"bigw{k}"] >= 0.4 and r[f"sign{k}"] < 0.7:
            mode = "big levels called the wrong way (sign right < 70%)"
        elif r[f"bigw{k}"] >= 0.4:
            mode = "big levels right way but too small"
        else:
            mode = "mostly small (±1 tick) levels missed"
        modes.setdefault(mode, []).append(r)
        r.setdefault("modes", {})[k] = mode
tot = sum(len(v) for v in modes.values())
for mode, R_ in sorted(modes.items(), key=lambda kv: -len(kv[1])):
    print(f"   {mode:52s} {len(R_):4d} ({100 * len(R_) / tot:3.0f}%)")
spread_trouble = sum(1 for r, gi in zip(rows, grp) if gi <= 1 for k in (0, 1)
                     if r[f"orc_spread{k}"] - r[f"wp{k}"] > 0.10)
print(f"   + spread trouble too (knowing the true spread would add > 0.10): {spread_trouble} of {tot}")
lift_move = np.nanmean([r[f"orc_move{k}"] - r[f"wp{k}"] for r, gi in zip(rows, grp) if gi <= 1 for k in (0, 1)])
lift_spread = np.nanmean([r[f"orc_spread{k}"] - r[f"wp{k}"] for r, gi in zip(rows, grp) if gi <= 1 for k in (0, 1)])
print(f"   average lift in the worst half if the model knew the true move: +{lift_move:.2f}; the true spread: +{lift_spread:.2f}")
r_la = np.corrcoef(wp, [r["la"] for r in rows])[0, 1]
print(f"\nper-sequence score vs the LA50 teacher's score on the same sequence: correlation {r_la:+.2f}")
out = [dict({k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items() if k != "modes"},
            group=int(gi), modes=r.get("modes", {})) for r, gi in zip(rows, grp)]
(NEXT / "runs" / "seq_categories_H.json").write_text(json.dumps(out, indent=1, default=float))
