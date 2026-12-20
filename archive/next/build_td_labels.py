"""Hold-restricted TD(lambda) soft labels (plan: next/research/flat_holds/plan.md, lit review C1).

Inside a target hold the label is a discounted average of later causal predictions of the SAME hold; at the row before
a target change it is anchored to today's label Z (never looks past the next change):
    G_t = Z_t                                   if the target changes at t+1 (or t is the last row)
    G_t = (1 - lam) * q_{t+1} + lam * G_{t+1}   otherwise
q = causal-teacher mean (labels/<causal>.npy), Z = (1 - w) * q + w * look-ahead label (labels/<la>.npy), w = 0.5.
Change flags come from the targets, per target column.

    python build_td_labels.py --lams 0.99 0.97              # train labels -> labels/trainTD_l99_la.npy, trainTD_l97_la.npy
    python build_td_labels.py --kind valid --lams 0.99 --causal labels/validC_causal_mean.npy --la <valid LA file> --check
Writes a softlabels-v1 sidecar (producers = causal teachers + the look-ahead teacher, same provenance as the inputs).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

HERE = Path(__file__).resolve().parent


def td_batch(q: np.ndarray, Z: np.ndarray, Y: np.ndarray, lams) -> list:
    """q, Z, Y: (B, L, 2) float32 -> list of G (B, L, 2) per lambda."""
    B, L, _ = Y.shape
    change_next = np.zeros(Y.shape, bool)                 # target changes at t+1
    change_next[:, :-1] = Y[:, 1:] != Y[:, :-1]
    change_next[:, -1] = True
    outs = []
    for lam in lams:
        G = np.empty_like(Z)
        G[:, L - 1] = Z[:, L - 1]
        a, b = np.float32(1.0 - lam), np.float32(lam)
        for t in range(L - 2, -1, -1):
            G[:, t] = np.where(change_next[:, t], Z[:, t], a * q[:, t + 1] + b * G[:, t + 1])
        outs.append(G)
    return outs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="train", choices=["train", "valid"])
    ap.add_argument("--causal", default="labels/trainC_causal_mean.npy")
    ap.add_argument("--la", default="labels/trainLA_LAe2e_la.npy")
    ap.add_argument("--w-la", type=float, default=0.5, help="weight of the look-ahead label in the anchor Z")
    ap.add_argument("--lams", type=float, nargs="+", default=[0.99, 0.97])
    ap.add_argument("--tag", default=None, help="default: <kind>TD")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-groups", type=int, default=0, help="smoke test: only the first N groups (others stay NaN)")
    a = ap.parse_args()
    tag = a.tag or f"{a.kind}TD"
    out_dir = HERE / "labels"
    cpath, lpath = (HERE / a.causal).resolve(), (HERE / a.la).resolve()
    C = np.load(cpath, mmap_mode="r")
    LA = np.load(lpath, mmap_mode="r")
    assert C.shape == LA.shape and C.shape[1:] == (NL.SEQ_LEN, 2), (C.shape, LA.shape)
    n = C.shape[0]
    cmeta = json.loads(cpath.with_suffix(".json").read_text(encoding="utf-8"))
    lmeta = json.loads(lpath.with_suffix(".json").read_text(encoding="utf-8"))
    cov = np.load(cpath.parent / cmeta["coverage"]).astype(bool) & np.load(lpath.parent / lmeta["coverage"]).astype(bool)

    import pyarrow.parquet as pq
    pf = pq.ParquetFile(str(NL.TRAIN_PQ if a.kind == "train" else NL.VALID_PQ))
    assert pf.num_row_groups == n, (pf.num_row_groups, n)
    names = {lam: f"{tag}_l{round(lam * 100):02d}" for lam in a.lams}
    outs = {lam: NL.assert_safe_output(out_dir / f"{names[lam]}_la.npy") for lam in a.lams}
    mm = {lam: np.lib.format.open_memmap(outs[lam], mode="w+", dtype=np.float16, shape=C.shape) for lam in a.lams}
    groups = np.arange(n if a.max_groups <= 0 else min(n, a.max_groups))
    done = np.zeros(n, bool)
    t0 = time.time()
    for i0 in range(0, len(groups), a.batch):
        gs = groups[i0:i0 + a.batch]
        Y = np.stack([np.column_stack([pf.read_row_group(int(g), columns=NL.TARGET_COLUMNS)[c].to_numpy()
                                       for c in NL.TARGET_COLUMNS]).astype(np.float32) for g in gs])
        q = np.asarray(C[gs], dtype=np.float32)
        Z = (1.0 - a.w_la) * q + a.w_la * np.asarray(LA[gs], dtype=np.float32)
        for lam, G in zip(a.lams, td_batch(q, Z, Y, a.lams)):
            mm[lam][gs] = G.astype(np.float16)
        done[gs] = cov[gs]
        el = time.time() - t0
        print(f"  {i0 + len(gs)}/{len(groups)} groups  {el:.0f}s  eta {el / (i0 + len(gs)) * (len(groups) - i0 - len(gs)):.0f}s",
              flush=True)
    if a.max_groups > 0:
        for lam in a.lams:
            mm[lam][len(groups):] = np.nan
    for lam in a.lams:
        mm[lam].flush()
        np.save(out_dir / f"{names[lam]}_done.npy", done)
        meta = dict(format="softlabels-v1", kind=a.kind, n=n, shape=list(C.shape), dtype="float16", output="la",
                    coverage=f"{names[lam]}_done.npy",
                    producers=list(cmeta["producers"]) + list(lmeta["producers"]), group_producers="all",
                    cross_fitted=None,
                    note="hold-restricted TD(lambda) label: G_t = Z_t at the row before a target change, else "
                         "(1-lam) q_{t+1} + lam G_{t+1}; q = causal mean, Z = (1-w) q + w LA",
                    td=dict(lam=lam, w_la=a.w_la, causal=str(cpath), causal_md5=NL.md5_file(cpath), la=str(lpath),
                            la_md5=NL.md5_file(lpath), created=time.strftime("%Y-%m-%dT%H:%M:%S"),
                            groups_built=int(len(groups))))
        outs[lam].with_suffix(".json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"wrote {outs[lam]}  (coverage {done.sum()}/{n})")


if __name__ == "__main__":
    main()
