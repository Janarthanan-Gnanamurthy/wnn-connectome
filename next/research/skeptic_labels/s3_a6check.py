"""DIAGNOSTIC: is the proxy teacher's 'target-change' information really observable from inputs?
Compare y-derived change rows (used by labels/a1) with the a6 floor marker, on the 256 H sequences (streamed row groups).
Also recompute headline label-side stats (weighted autocorr / change-within-K share at K=25) with and without group 1652."""
import numpy as np, random, json
import pyarrow.parquet as pq
from pathlib import Path
OUT = Path(r"D:\wnn_connectome_starterpack\next\research\skeptic_labels")
C = Path(r"D:\wnn_connectome_starterpack\next\cache")
H = sorted(random.Random(42).sample(range(1873), 256))
pf = pq.ParquetFile(r"D:\wnn_connectome_starterpack\datasets\valid.parquet")
Yc = np.load(C / "y.npy", mmap_mode="r"); M = np.load(C / "mask.npy", mmap_mode="r")
tp = fp = fn = 0; tp_raw = fn_raw = 0; floors = []
amin = None
recs = []
for g in H:
    t = pf.read_row_group(g, columns=["a6", "t0", "t1"])
    a6 = t.column("a6").to_numpy().astype(np.float64); y = np.stack([t.column("t0").to_numpy(), t.column("t1").to_numpy()], 1)
    assert np.allclose(np.nan_to_num(y), np.nan_to_num(np.asarray(Yc[g])), atol=1e-5)
    floors.append(a6.min())
    yc = np.clip(y, -2, 2)
    chg_raw = np.zeros(len(y), bool); chg_raw[1:] = np.any(y[1:] != y[:-1], 1)
    chg = np.zeros(len(y), bool); chg[1:] = np.any(yc[1:] != yc[:-1], 1)
    mark = np.isclose(a6, -5.19934, atol=1e-4)
    tp += (chg & mark).sum(); fp += (~chg & mark).sum(); fn += (chg & ~mark).sum()
    tp_raw += (chg_raw & mark).sum(); fn_raw += (chg_raw & ~mark).sum()
    recs.append((g, int(chg.sum()), int(mark.sum()), int((chg & mark).sum())))
print("a6 min over H seqs: min %.6f max %.6f" % (min(floors), max(floors)))
print("clipped-y change rows vs a6 marker: TP %d FP %d FN %d  precision %.4f recall %.4f" % (tp, fp, fn, tp / (tp + fp), tp / (tp + fn)))
print("raw-y change rows recall %.4f" % (tp_raw / (tp_raw + fn_raw)))
worst = sorted(recs, key=lambda r: -(abs(r[1] - r[3]) + abs(r[2] - r[3])))[:5]
print("worst seqs (g, n_chg, n_mark, n_both):", worst)
json.dump(dict(tp=int(tp), fp=int(fp), fn=int(fn), worst=worst), open(OUT / "s3_a6check.json", "w"))
