"""Head-to-head per-row timing of submission zips (CPU, quiet machine): each zip unpacked to a fresh folder, its
PredictionModel built once (C compile excluded), then rows fed with the official DataPoint contract. Interleaved
A/B over several repetitions, process pinned to one P-core thread. Prints us/row per zip, the ratio to the
reference (first zip) and projected platform minutes (reference's measured platform time x ratio).
usage: python time_zips.py REF.zip REF_PLATFORM_MIN CAND.zip [CAND2.zip ...]"""
import importlib.util
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import psutil

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

ref_zip, ref_min, cands = Path(sys.argv[1]), float(sys.argv[2]), [Path(p) for p in sys.argv[3:]]
CORE = 2                                  # a P-core thread on this hybrid CPU (logical 0-15 = 8 P-cores x 2)
psutil.Process().cpu_affinity([CORE])
psutil.Process().nice(psutil.HIGH_PRIORITY_CLASS)
ROWS, REPS = 4000, 5
tmp = Path(tempfile.mkdtemp(prefix="timezips_"))
models = {}
for zp in [ref_zip] + cands:
    d = tmp / zp.stem
    with zipfile.ZipFile(zp) as z:
        z.extractall(d)
    sys.path.insert(0, str(d))
    spec = importlib.util.spec_from_file_location(f"sol_{len(models)}", str(d / "solution.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.path.pop(0)
    m = mod.PredictionModel()
    models[zp.name] = m
    print(f"{zp.name}: engine {getattr(m, 'engine', '?')}", flush=True)
H = list(NL.heldout_groups())
G = int(__import__("os").environ.get("TIME_GROUP", H[0]))     # TIME_GROUP: pick a sequence (marker rate)
X = np.asarray(NL.SeqReader().read("valid", G)[0], np.float32)[:ROWS]
print(f"timing rows: valid group {G}, a6 marker rows {100 * np.mean(np.abs(X[:, 110] + np.float32(5.19934)) < 1e-3):.1f}%")
times = {k: [] for k in models}
for rep in range(REPS):
    for k, m in (list(models.items()) if rep % 2 == 0 else list(models.items())[::-1]):
        sid = 100000 + rep * 10 + list(models).index(k)
        t0 = time.perf_counter()
        for t in range(ROWS):
            m.predict(NL.U.DataPoint(sid, t, t >= NL.WARMUP, X[t]))
        times[k].append(1e6 * (time.perf_counter() - t0) / ROWS)
ref = np.median(times[ref_zip.name])
print(f"\npinned to logical CPU {CORE}, {ROWS} rows x {REPS} interleaved reps (median us/row):")
for k, v in times.items():
    r = np.median(v) / ref
    print(f"  {k:48s} {np.median(v):7.1f} us/row (reps {', '.join(f'{x:.0f}' for x in v)}) | x{r:.2f} vs reference | "
          f"projected {ref_min * r:.1f} min (x1.0) .. {ref_min * r * 1.25:.1f} min (x1.25 margin)")
