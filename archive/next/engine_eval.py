"""Accuracy of a C-engine build on H: load solution.py from an (unzipped) solution dir with a forced weight format
(SOLUTION_WFMT=i8|f16|f32), run every requested H sequence through the engine with eng_run (whole sequence per call,
no per-row Python), score WP vs the targets, and compare with the torch EMA predictions of the same checkpoint.
usage: python engine_eval.py SOL_DIR WFMT FT_RUN EPOCH [--n 256] [--out preds.npy]"""
import argparse
import importlib.util
import os
import sys
import time
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("sol"); ap.add_argument("wfmt", choices=["i8", "f16", "f32"]); ap.add_argument("run"); ap.add_argument("epoch", type=int)
ap.add_argument("--n", type=int, default=256); ap.add_argument("--out", default=None)
a = ap.parse_args()
os.environ["SOLUTION_WFMT"] = a.wfmt
os.environ["SOLUTION_ENGINE"] = "c"
sys.path.insert(0, a.sol)
spec = importlib.util.spec_from_file_location(f"sol_{a.wfmt}", str(Path(a.sol) / "solution.py"))
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
t0 = time.time()
m = mod.PredictionModel()
print(f"engine {m.engine} variant {m.c_variant} wfmt {getattr(m.c, 'wfmt', '?')} self-test err {m.self_test_err:.2e} "
      f"(build {time.time() - t0:.0f}s) | {' | '.join(m.log)[:300]}", flush=True)
import ctypes  # noqa: E402
H = list(NL.heldout_groups())[: a.n]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
Pt = np.asarray(T.load_src(Path(a.run), a.epoch, list(NL.heldout_groups())), np.float32)[: a.n]
reader = NL.SeqReader()
K = m.c.K
P = np.zeros((len(H), 20000, 2), np.float32)
tc = 0.0
for i, g in enumerate(H):
    X = np.ascontiguousarray(reader.read("valid", int(g), targets=False)[0], np.float32)
    out = np.zeros((len(X), 2 + 2 * K), np.float32)
    t1 = time.perf_counter()
    m.c.lib.eng_run(ctypes.c_void_p(m.c.h), X.ctypes.data, len(X), out.ctypes.data, 1)
    tc += time.perf_counter() - t1
    P[i] = out[:, :2]
    if (i + 1) % 32 == 0:
        print(f"   {i + 1}/{len(H)} seqs, engine {1e6 * tc / ((i + 1) * 20000):.1f} us/row (unpinned)", flush=True)
req = np.zeros(P.shape[:2], bool); req[:, NL.WARMUP:] = True
d = np.abs(P - Pt)[req]
wz = NL.wp_from_moments(NL.seq_moments(Y, P, M).sum(0))[0]
wt = NL.wp_from_moments(NL.seq_moments(Y, Pt, M).sum(0))[0]
print(f"{a.wfmt}: WP {wz:.6f} vs torch {wt:.6f} (diff {wz - wt:+.6f}) on {len(H)} H seqs | |engine - torch| on required rows: "
      f"mean {d.mean():.2e}, p99 {np.quantile(d, 0.99):.2e}, max {d.max():.2e}, rows > 0.05: {int((np.abs(P - Pt)[req].max(-1) > 0.05).sum())}")
if a.out:
    np.save(a.out, P)
