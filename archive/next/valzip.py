"""Validate a submission zip against its torch run on n full H sequences (official DataPoint contract, row by row).
Checks: fresh unzip into a temp dir; warm-up rows (t < WARMUP) return None; every required row is finite; zip vs torch
EMA predictions (max |diff|, rows with |diff| > 0.01 = fp16 spikes); weighted Pearson zip vs torch on those sequences.
Memory rule (2026-11-05): use >= 16 sequences (2 hid fp16 spikes once).
usage: python valzip.py ZIP FT_RUN_DIR EPOCH [--n 16]"""
import argparse
import importlib.util
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("zip"); ap.add_argument("run"); ap.add_argument("epoch", type=int)
ap.add_argument("--n", type=int, default=16)
a = ap.parse_args()

d = Path(tempfile.mkdtemp(prefix="valzip_"))
with zipfile.ZipFile(a.zip) as z:
    z.extractall(d)
    print("zip members:", ", ".join(f"{i.filename} {i.file_size}" for i in z.infolist()))
sys.path.insert(0, str(d))
spec = importlib.util.spec_from_file_location("sol_valzip", str(d / "solution.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
m = mod.PredictionModel()
print("engine:", getattr(m, "engine", "?"))

H = list(NL.heldout_groups())
idx = list(range(min(a.n, len(H))))
Ptorch = np.asarray(T.load_src(Path(a.run), a.epoch, H), np.float32)[idx]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[[H[i] for i in idx]], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[[H[i] for i in idx]]).astype(bool)
reader = NL.SeqReader()
Pzip = np.zeros_like(Ptorch)
bad_none = bad_finite = 0
t0 = time.perf_counter(); rows = 0
for k, i in enumerate(idx):
    X = np.asarray(reader.read("valid", int(H[i]))[0], np.float32)
    for t in range(X.shape[0]):
        need = t >= NL.WARMUP
        out = m.predict(NL.U.DataPoint(int(H[i]), t, need, X[t]))
        rows += 1
        if not need:
            bad_none += out is not None
            continue
        o = np.asarray(out, np.float32).reshape(-1)
        if not np.all(np.isfinite(o)):
            bad_finite += 1
        Pzip[k, t] = o[:2]
    print(f"   seq {k + 1}/{len(idx)} (valid {H[i]}) done", flush=True)
el = time.perf_counter() - t0
req = np.zeros(Ptorch.shape[:2], bool); req[:, NL.WARMUP:] = True
diff = np.abs(Pzip - Ptorch)[req]
wz = NL.wp_from_moments(NL.seq_moments(Y, Pzip, M).sum(0))[0]
wt = NL.wp_from_moments(NL.seq_moments(Y, Ptorch, M).sum(0))[0]
print(f"rows {rows} in {el:.0f}s ({1e6 * el / rows:.1f} us/row incl. harness) | warm-up rows not None: {bad_none} | "
      f"non-finite required rows: {bad_finite}")
print(f"zip vs torch on required rows: max |diff| {diff.max():.2e}, mean {diff.mean():.2e}, rows > 0.01: "
      f"{int((np.abs(Pzip - Ptorch)[req].max(-1) > 0.01).sum())} of {int(req.sum())}")
print(f"WP on {len(idx)} H seqs: zip {wz:.6f} vs torch {wt:.6f} (diff {wz - wt:+.6f})")
ok = bad_none == 0 and bad_finite == 0 and diff.max() < 0.05 and abs(wz - wt) < 2e-4
print("VALZIP", "PASS" if ok else "FAIL")
