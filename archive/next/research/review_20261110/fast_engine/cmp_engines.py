"""Bit-identity of two unpacked solution dirs (same weights, different gru_engine.c) on real H sequences.
usage: python cmp_engines.py DIR_A DIR_B N_SEQ [START]   (CPU only; reads one parquet row group at a time)"""
import ctypes, importlib.util, os, random, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

REPO = Path(r"D:\wnn_connectome_starterpack")
spec = importlib.util.spec_from_file_location("wnn_utils_cmp", str(REPO / "utils.py"))
U = importlib.util.module_from_spec(spec); sys.modules["wnn_utils_cmp"] = U; spec.loader.exec_module(U)
FEATS = list(U.FEATURE_COLUMNS)
os.environ["SOLUTION_WFMT"] = "i8"; os.environ["SOLUTION_ENGINE"] = "c"

def load(d, tag):
    sys.path.insert(0, str(d))
    sp = importlib.util.spec_from_file_location(f"sol_{tag}", str(Path(d) / "solution.py"))
    mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    sys.path.pop(0)
    t0 = time.time(); m = mod.PredictionModel()
    print(f"{tag}: engine {m.engine} variant {m.c_variant} wfmt {getattr(m.c, 'wfmt', '?')} self-test {m.self_test_err:.2e} "
          f"build {time.time() - t0:.0f}s q4={getattr(mod, 'Q4_KINDS', '?')!r}", flush=True)
    return m

A, B, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
start = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ma, mb = load(A, "A"), load(B, "B")
H = sorted(random.Random(42).sample(range(1873), 256))[start:start + n]
pf = pq.ParquetFile(str(REPO / "datasets" / "valid.parquet"))
ta = tb = 0.0; worst = 0.0; neq = 0; rows = 0
for g in H:
    t = pf.read_row_group(int(g), columns=FEATS, use_threads=False)
    X = np.ascontiguousarray(np.column_stack([t[c].to_numpy() for c in FEATS]).astype(np.float32, copy=False))
    outs = []
    for m, which in ((ma, "a"), (mb, "b")):
        K = m.c.K
        out = np.zeros((len(X), 2 + 2 * K), np.float32)
        t1 = time.perf_counter()
        m.c.lib.eng_run(ctypes.c_void_p(m.c.h), X.ctypes.data, len(X), out.ctypes.data, 1)
        dt = time.perf_counter() - t1
        if which == "a": ta += dt
        else: tb += dt
        outs.append(out)
    rows += len(X)
    same = np.array_equal(outs[0].view(np.uint32), outs[1].view(np.uint32))
    d = float(np.nanmax(np.abs(outs[0] - outs[1])))
    worst = max(worst, d); neq += (not same)
    print(f"  valid {g}: bit-identical {same} max|d| {d:.1e} finite {bool(np.isfinite(outs[0][99:, :2]).all())}", flush=True)
print(f"RESULT {n} H seqs ({rows} rows): sequences not bit-identical {neq}, max|d| {worst:.1e} | engine us/row A {1e6 * ta / rows:.1f} B {1e6 * tb / rows:.1f} (unpinned) ratio {tb / ta:.3f}")
