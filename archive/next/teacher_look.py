"""Proxy check: can a model that SEES THE FUTURE land the levels the students miss? Decode the saved look-ahead teachers'
predictions on H (LA25 / LA50, regression outputs) into staircases exactly like the students: level_decoder's filter (target
transitions, Gaussian emission of the prediction, kappa tuned to the jump rate, 2-fold over H) + the settling window.
    ../venv/Scripts/python.exe teacher_look.py   -> runs/stair_20261104/{tdec,tsettle}_LA25|LA50_H.npy + scorecard
"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import level_decoder as LD  # noqa: E402
import look_lab as LL  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"
H = NL.heldout_groups()
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
cls = NL.valid_classes()[H]
mk = LL.markers_H(H)
fold = np.arange(len(H)) % 2
teachers = {"LA25": T.load_src(T.RUNS / "LAe2e_s44_20261027_000640", "teacher_epoch05_pred_fp16.npy", H),
            "LA50": T.load_src(T.RUNS / "LA50e2e_s45_20261027_023725", "teacher_epoch05_pred_fp16.npy", H)}
for name, P in teachers.items():
    out = np.zeros_like(P)
    for f in (0, 1):
        tr, te = fold == f, fold != f
        for c in range(4):
            u = float(NL.UNITS[c])
            for k in range(2):
                a, b = tr & (cls == c), te & (cls == c)
                model = LD.fit(P[a][..., k], Y[a][..., k], u)
                yt = np.clip(Y[a][:, LD.START:, k], -2, 2)
                tgt = (np.abs(np.diff(yt, axis=1)) > 1e-6).mean()
                sub = np.flatnonzero(a)[:12]
                best = None
                for kap in LD.KAPPAS:
                    d = LD.decode(P[sub][..., k], u, model, kap)
                    rate = (np.abs(np.diff(d[:, LD.START:], axis=1)) > 1e-6).mean()
                    gap = abs(np.log(max(rate, 1e-6) / tgt))
                    if best is None or gap < best[0]:
                        best = (gap, kap)
                out[b, :, k] = LD.decode(P[b][..., k], u, model, best[1])
    np.save(OUT / f"tdec_{name}_H.npy", out)
    S = LL.settle(out, mk, 20, 60)
    np.save(OUT / f"tsettle_{name}_H.npy", S)
    for lab, A in [(f"{name} teacher staircase + settling window", S)]:
        sc = LL.scorecard(A, Y, M, cls, mk)["all"]
        print(f"{lab:<44s} peaks exact {sc['peak_exact']:.3f}  precision {sc['peak_precision']:.3f}  small exact {sc['small_exact']:.3f}  "
              f"unwanted {sc['false_jumps']:.1f}  flat {sc['flat']:.1%}", flush=True)
sc = LL.scorecard(np.load(OUT / "settle_LVpre_H.npy"), Y, M, cls, mk)["all"]
print(f"{'LVpre (student) + settling window':<44s} peaks exact {sc['peak_exact']:.3f}  precision {sc['peak_precision']:.3f}  small exact {sc['small_exact']:.3f}  unwanted {sc['false_jumps']:.1f}  flat {sc['flat']:.1%}")
# the student's wrong episodes: what does each output say there?
i1206, i1493 = H.index(1206), H.index(1493)
eps = [("seq 1206 t0 rows 8860-9040", i1206, 0, slice(8860, 9040)), ("seq 1206 t1 rows 8650-8715", i1206, 1, slice(8650, 8715)),
       ("seq 1206 t1 rows 8860-9040", i1206, 1, slice(8860, 9040)), ("seq 1493 t1 rows 18220-18450", i1493, 1, slice(18220, 18450))]
srcs = {"target": Y, "LVpre": np.load(OUT / "settle_LVpre_H.npy"), "LA25 staircase": np.load(OUT / "tsettle_LA25_H.npy"),
        "LA50 staircase": np.load(OUT / "tsettle_LA50_H.npy"), "LA50 raw": teachers["LA50"]}
print()
for lab, i, k, sl in eps:
    print(f"{lab}: " + " | ".join(f"{n} {np.median(A[i, sl, k]):+.2f}" for n, A in srcs.items()))
