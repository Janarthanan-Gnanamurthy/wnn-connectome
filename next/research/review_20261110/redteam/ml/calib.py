"""Is the mask ignorable given the model's output?  Tilted calibration E_w[y|p] on scored vs unscored rows of H (LB-best ft e2
and its pretrain), and the in-sample value of recalibrating to the scored prior. CPU, read-only."""
import sys, io, random
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path("D:/wnn_connectome_starterpack/next"); R = NEXT / "runs"; T = 20000
H = sorted(random.Random(42).sample(range(1873), 256))
Y = np.clip(np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32), -2, 2)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
V = np.zeros_like(M); V[:, 99:] = True; U_ = V & ~M
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]; C = np.repeat(VC[:, None], T, 1)
names = ["fine", "u241", "u469", "coarse"]
def wp2(y, p):
    out = []
    for k in range(2):
        w = np.abs(y[:, k]); my = (w*y[:, k]).sum()/w.sum(); mq = (w*p[:, k]).sum()/w.sum()
        out.append((w*(y[:, k]-my)*(p[:, k]-mq)).sum()/np.sqrt((w*(y[:, k]-my)**2).sum()*(w*(p[:, k]-mq)**2).sum()))
    return float(np.mean(out))
def run(tag, rel):
    P = np.clip(np.asarray(np.load(R / rel, mmap_mode="r")).astype(np.float32), -2, 2)
    ys, ps, cs = Y[M].astype(np.float64), P[M].astype(np.float64), C[M]
    yu, pu, cu = Y[U_].astype(np.float64), P[U_].astype(np.float64), C[U_]
    base = wp2(ys, ps); print(f"\n=== {tag}: scored WP {base:.5f}; unscored-row WP {wp2(yu, pu):.5f}")
    rec_s = ps.copy(); rec_u = ps.copy(); NB = 40
    for c in range(4):
        for k in range(2):
            a = cs == c; b = cu == c
            edges = np.quantile(ps[a, k], np.linspace(0, 1, NB + 1)[1:-1])
            bs = np.searchsorted(edges, ps[a, k]); bu = np.searchsorted(edges, pu[b, k])
            ws, wu = np.abs(ys[a, k]), np.abs(yu[b, k])
            ts = np.bincount(bs, ws * ys[a, k], NB) / np.maximum(np.bincount(bs, ws, NB), 1e-9)
            tu = np.bincount(bu, wu * yu[b, k], NB) / np.maximum(np.bincount(bu, wu, NB), 1e-9)
            pm = np.bincount(bs, ps[a, k], NB) / np.maximum(np.bincount(bs, minlength=NB), 1)
            wb = np.bincount(bs, ws, NB); wb /= wb.sum()
            # zero-weight share and mean |y| (the 'prior' facts)
            sl = np.polyfit(tu, ts, 1, w=np.sqrt(wb))
            print(f"  {names[c]:6s} t{k}: mean|y| scored {ws.mean():.3f} unscored {wu.mean():.3f}; tilted-mean curves: weighted mean abs diff {np.sum(wb*np.abs(ts-tu)):.4f} (spread of scored curve {np.sqrt(np.sum(wb*(ts-np.sum(wb*ts))**2)):.3f}); scored = {sl[0]:.3f}*unscored {sl[1]:+.3f}; "
                  f"model vs scored curve: mean abs diff {np.sum(wb*np.abs(ts-pm)):.4f}")
            rec_s[a, k] = ts[bs]; rec_u[a, k] = tu[bs]
    print(f"  in-sample recalibration to the SCORED tilted mean (4 classes x 2 targets x {NB} bins): {wp2(ys, rec_s)-base:+.5f}")
    print(f"  recalibration to the UNSCORED tilted mean, scored on scored rows:                     {wp2(ys, rec_u)-base:+.5f}")
    for c in range(4):
        a = cs == c; print(f"     {names[c]}: scored-recal {wp2(ys[a], rec_s[a])-wp2(ys[a], ps[a]):+.5f}  unscored-recal {wp2(ys[a], rec_u[a])-wp2(ys[a], ps[a]):+.5f}", end=";")
    print()
run("LB-best 3x320 fine-tuned e2 (u=0.1)", "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy")
import glob
cand = sorted(glob.glob(str(R / "DBT_L3H320_s42_20261108_004503/oof/ema_epoch*_pred.npy")))
print("pretrain oof files:", [Path(c).name for c in cand])
if cand: run("its pretrain e7 (never saw valid, all rows weighted)", str(Path(cand[-1]).relative_to(R)))
u1 = sorted(glob.glob(str(R / "*u1*L3H320*/oof/ema_epoch02_pred.npy"))) + sorted(glob.glob(str(R / "ft*U1*/oof/ema_epoch02_pred.npy")))
print("u=1.0 candidates:", u1[:5])
