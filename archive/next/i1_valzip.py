"""Run solc_BT_L3H320_ft2_e3i8_i1x.zip on all 256 H seqs (DataPoint contract, row by row). Records the engine's raw
output (cout before the correction) and the returned (corrected) prediction. Checks: warm-up None, finite, raw vs torch,
(corrected - raw) vs the offline correction from x_feats.npz, H scores raw vs corrected, per-row cost of _i1."""
import io, sys, tempfile, time, zipfile, importlib.util, random
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(__file__).resolve().parent; sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
R = NEXT / "runs"; OUT = R / "i1_probe_20261111"
ZIP = NEXT / "ready_zips" / "solc_BT_L3H320_ft2_e3i8_i1x.zip"
d = Path(tempfile.mkdtemp(prefix="i1valzip_"))
zipfile.ZipFile(ZIP).extractall(d); sys.path.insert(0, str(d))
spec = importlib.util.spec_from_file_location("sol_i1", str(d / "solution.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m = mod.PredictionModel(); print("engine:", m.engine, getattr(m, "c_variant", ""), flush=True)
H = sorted(random.Random(42).sample(range(1873), 256)); T = 20000
Y = np.asarray(np.load(NEXT / "cache" / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NEXT / "cache" / "mask.npy", mmap_mode="r")[H]).astype(bool); M[:, :99] = False
VC = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
PT = np.asarray(np.load(R / "ftDBT_L3H320_H_20261108_012924/oof/ema_epoch02_pred.npy", mmap_mode="r")).astype(np.float32)
RAW = np.zeros((256, T, 2), np.float32); COR = np.zeros((256, T, 2), np.float32)
rd = NL.SeqReader(); bad_warm = 0; nonfinite = 0; t0 = time.time()
for i, g in enumerate(H):
    X = np.asarray(rd.read("valid", int(g))[0], np.float32)
    for t in range(T):
        need = t >= 99
        out = m.predict(NL.U.DataPoint(int(g), t, need, X[t]))
        if not need:
            bad_warm += out is not None
            continue
        RAW[i, t] = m.cout[:2]; COR[i, t] = out
        if not np.isfinite(out).all():
            nonfinite += 1
    if i % 32 == 31:
        el = time.time() - t0; print(f"  {i + 1}/256 {el / 60:.1f} min ({el / ((i + 1) * T) * 1e6:.1f} us/row)", flush=True)
np.save(OUT / "zip_raw_H.npy", RAW); np.save(OUT / "zip_cor_H.npy", COR)
print(f"warm-up non-None: {bad_warm}; non-finite required rows: {nonfinite}")
idx = [np.flatnonzero(M[i]) for i in range(256)]
def gather(A): return np.concatenate([A[i, idx[i]] for i in range(256)])
y = np.clip(gather(Y), -2, 2); w = np.abs(y); cls = np.concatenate([np.full(len(idx[i]), VC[i]) for i in range(256)])
def wp(q, sel=None):
    sel = np.ones(len(y), bool) if sel is None else sel; o = []
    for k in (0, 1):
        a, b, ww = q[sel, k], y[sel, k], w[sel, k]
        am, bm = (ww * a).sum() / ww.sum(), (ww * b).sum() / ww.sum()
        o.append((ww * (a - am) * (b - bm)).sum() / np.sqrt((ww * (a - am) ** 2).sum() * (ww * (b - bm) ** 2).sum()))
    return float(np.mean(o))
pt, raw, cor = np.clip(gather(PT), -2, 2), np.clip(gather(RAW), -2, 2), np.clip(gather(COR), -2, 2)
NFm = cls != 0
print(f"H all: torch {wp(pt):.6f} | zip raw (int8) {wp(raw):.6f} | zip corrected {wp(cor):.6f} ({wp(cor) - wp(raw):+.6f})")
print(f"H non-fine: raw {wp(raw, NFm):.6f} | corrected {wp(cor, NFm):.6f} ({wp(cor, NFm) - wp(raw, NFm):+.6f})")
# correction exactness vs the offline feature
z = np.load(OUT / "x_feats.npz"); xs = z["F"][:, 0]
C, FM, SD3 = mod.I1_C, mod.I1_FM, mod.I1_SD3
d_off = C * (np.tanh(xs / SD3) - FM)
d_zip0 = gather(COR)[:, 0] - gather(RAW)[:, 0]; d_zip1 = gather(RAW)[:, 1] - gather(COR)[:, 1]
inside = (np.abs(gather(RAW)) < 1.6).all(1)
print(f"correction zip vs offline (rows away from the +-2 clip, n={inside.sum():,}): max|diff| t0 {np.abs(d_zip0 - d_off)[inside].max():.2e}, "
      f"t1 {np.abs(d_zip1 - d_off)[inside].max():.2e}")
# per-row cost of the i1 update alone
X = np.asarray(rd.read("valid", int(H[0]))[0], np.float32); m._i1(X[0], 1)
tt = time.perf_counter()
for t in range(1, T):
    m._i1(X[t], 0)
print(f"_i1 cost: {(time.perf_counter() - tt) / (T - 1) * 1e6:.2f} us/row")
