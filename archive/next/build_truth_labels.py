"""Truth-injected pretraining labels (2026-11-09, user: "improve the true targets ... and add look-ahead / causal teacher
labels to it"). Teacher label L = 0.5 * clip(causal) + 0.5 * clip(look-ahead) (the 0.66505 model's label:
labels/trainBig2_causal_mean.npy + labels/trainLA_LAe2e_la.npy). y = clip(true target, +-2). Variants written as ONE
train label file each (fp16, (10607, 20000, 2)), used with train_distill --labels-causal <file> --w-la 0 --alpha 0:
  cls : per tick class  yt = a_c * y + (1 - a_c) * L,  a = 0.3 on u.241 and u.469 (big moves there are trend-like and
        predictable: direction AUC 0.95 / 0.93), 0 on coarse (unpredictable jumps) and fine (does not reach the LB)
  sgn : true direction, teacher size  yt = sign(y) * |L|  where y != 0, else L  (per target)
  s3a15 : gentle SMOOTHED truth  yt = 0.15 * G3(y) + 0.85 * L, G3 = two-sided Gaussian (sigma 3 rows) along the sequence
        of clip(y), per target (labels are training-only, so reading neighbouring rows is allowed)
(the all-class gentle mix 0.15 * y + 0.85 * L needs no file: --alpha 0.15 with the usual two label files)
usage: python build_truth_labels.py [--variants cls,sgn] [--max-seqs N]"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.ndimage import gaussian_filter1d

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--variants", default="cls,sgn"); ap.add_argument("--max-seqs", type=int, default=0)
a = ap.parse_args()
variants = a.variants.split(",")
C = np.load(NEXT / "labels" / "trainBig2_causal_mean.npy", mmap_mode="r")
LA = np.load(NEXT / "labels" / "trainLA_LAe2e_la.npy", mmap_mode="r")
tcls = np.load(NEXT / "folds" / "train_unit_class.npy")
n = C.shape[0] if not a.max_seqs else a.max_seqs
assert C.shape == LA.shape and len(tcls) >= n, (C.shape, LA.shape, tcls.shape)
A_CLS = np.array([0.0, 0.3, 0.3, 0.0], np.float32)                # fine, u.241, u.469, coarse
outs = {}
for v in variants:
    p = NEXT / "labels" / f"trainTX_{v}.npy"
    if p.exists():
        raise SystemExit(f"exists: {p}")
    outs[v] = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n, C.shape[1], 2))
pf = pq.ParquetFile(str(NL.TRAIN_PQ))
t0 = time.time()
stats = {v: {"corr_num": 0.0} for v in variants}
for g in range(n):
    tb = pf.read_row_group(g, columns=NL.TARGET_COLUMNS)
    y = np.clip(np.column_stack([tb[c].to_numpy() for c in NL.TARGET_COLUMNS]).astype(np.float32), -2, 2)
    L = 0.5 * np.clip(np.asarray(C[g], np.float32), -2, 2) + 0.5 * np.clip(np.asarray(LA[g], np.float32), -2, 2)
    if not np.isfinite(L).all():
        raise SystemExit(f"non-finite teacher label in train seq {g}")
    for v in variants:
        if v == "cls":
            al = A_CLS[tcls[g]]
            out = al * y + (1.0 - al) * L
        elif v == "sgn":
            out = np.where(np.abs(y) > 1e-6, np.sign(y) * np.abs(L), L)
        elif v == "s3a15":
            out = 0.15 * gaussian_filter1d(y, sigma=3.0, axis=0, mode="nearest") + 0.85 * L
        else:
            raise SystemExit(f"unknown variant {v}")
        outs[v][g] = out.astype(np.float16)
    if g % 1000 == 0:
        print(f"  {g}/{n} seqs, {time.time() - t0:.0f}s", flush=True)
for v, o in outs.items():
    o.flush()
    meta = dict(variant=v, n=n, base="0.5*clip(trainBig2_causal_mean) + 0.5*clip(trainLA_LAe2e_la)",
                rule={"cls": "a_c*clip(y)+(1-a_c)*L, a=[0,0.3,0.3,0] (fine,u241,u469,coarse)",
                      "sgn": "sign(y)*|L| where y!=0 else L",
                      "s3a15": "0.15*gauss_sigma3(clip(y)) + 0.85*L"}[v], built=time.strftime("%Y-%m-%d %H:%M"))
    (NEXT / "labels" / f"trainTX_{v}.json").write_text(json.dumps(meta, indent=1))
print(f"done {variants} in {time.time() - t0:.0f}s")
