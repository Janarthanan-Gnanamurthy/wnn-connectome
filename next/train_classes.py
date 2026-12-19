"""Tick-unit class (0..3 for NL.UNITS) of every TRAIN sequence -> folds/train_unit_class.npy (cached)."""
import sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402
out = NL.TOOLKIT / "folds" / "train_unit_class.npy"
pf = pq.ParquetFile(str(NL.TRAIN_PQ))
n = pf.num_row_groups
cls = np.empty(n, np.int8)
for g in range(n):
    t = pf.read_row_group(g, columns=NL.TARGET_COLUMNS)
    Y = np.column_stack([t[c].to_numpy() for c in NL.TARGET_COLUMNS])[: 5000 + NL.WARMUP]
    cls[g] = NL.unit_class_from_targets(Y)
    if g % 2000 == 0:
        print(f"{g}/{n}", flush=True)
np.save(out, cls)
print("classes:", np.bincount(cls[cls >= 0], minlength=4).tolist(), "unknown", int((cls < 0).sum()), "->", out)
