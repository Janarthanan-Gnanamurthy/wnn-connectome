"""Regularisation round A report (pod_regA.sh): per lane the pretrain H curve, the fine-tune e1-3 (total / non-fine /
coarse H) vs the LB-best pod fine-tune at the same epoch (ftDBT_L3H320_H; e2 = LB 0.66505), with the robust stats of
cw_report.py (drop best 3, share helped). The all-valid pretrain comparison is produced separately by eval_all_valid.py.
usage: python regA_report.py "tag:epochs" ...   (default A1_crop:7 A2_do25e10:10 A3_cropdo10:10)"""
import json
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

R = NEXT / "runs"
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
ALL, NF, CO = np.arange(len(H)), np.flatnonzero(vc != 0), np.flatnonzero(vc == 3)
SPECS = sys.argv[1:] or ["A1_crop:7", "A2_do25e10:10", "A3_cropdo10:10"]


def latest(p):
    c = sorted(R.glob(p + "_2*")); return c[-1] if c else None


def mom(run, ep):
    if run is None:
        return None
    f = run / "oof" / f"ema_epoch{ep:02d}_pred.npy"
    return NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M) if f.exists() else None


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def curve(run):
    if run is None or not (run / "metrics.jsonl").exists():
        return "missing"
    return " ".join(f"{json.loads(l)['wp']:.4f}" for l in (run / "metrics.jsonl").read_text().splitlines())


def row(A, B):
    per = " ".join(f"{wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c in range(4))
    loo = np.array([wp(A, NF) - wp(B, NF) - (NL.wp_from_moments(A[NF].sum(0) - A[i])[0] -
                                             NL.wp_from_moments(B[NF].sum(0) - B[i])[0]) for i in NF])
    k = np.ones(len(NF), bool); k[np.argsort(-loo)[:3]] = False
    return (f"total {wp(A, ALL) - wp(B, ALL):+.4f} | NON-FINE {wp(A, NF) - wp(B, NF):+.4f} "
            f"(drop best 3 {wp(A, NF[k]) - wp(B, NF[k]):+.4f}, helped {100 * (loo > 0).mean():.0f}%) | {per}")


pod = latest("ftDBT_L3H320_H")
POD = {e: mom(pod, e) for e in (1, 2, 3)}
pre_ref = latest("DBT_L3H320_s42")
print(f"reference pretrain DBT_L3H320_s42 H curve: {curve(pre_ref)}")
print(f"reference ft (pod) e1-3 non-fine H: " + " ".join(f"{wp(POD[e], NF):.5f}" for e in (1, 2, 3) if POD[e] is not None))
print("per-class columns: fine u.241 u.469 coarse\n")
for spec in SPECS:
    tag, ep = spec.split(":")[0], int(spec.split(":")[1])
    pre, ft = latest(f"DRA_{tag}_s42"), latest(f"ftDRA_{tag}_H")
    print(f"== {tag} ({ep}-epoch pretrain)  pre [{pre.name if pre else 'MISSING'}]  ft [{ft.name if ft else 'MISSING'}]")
    print(f"   pretrain H curve: {curve(pre)}")
    for e in (1, 2, 3):
        A = mom(ft, e)
        if A is None:
            continue
        print(f"   ft e{e} H {wp(A, ALL):.5f}  non-fine {wp(A, NF):.5f}  coarse {wp(A, CO):.5f}")
        if POD[e] is not None:
            print(f"      vs LB-best ft e{e}: {row(A, POD[e])}")
    print()
