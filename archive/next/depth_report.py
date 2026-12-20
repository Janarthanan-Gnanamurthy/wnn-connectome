"""Depth / length round (pod_depth.sh) on H. Informational only: H has not ranked these models (3x256 tied on H, +0.0013 on LB),
so the upload decision is the leaderboard. Pre-registered packaging (no H selection): fine-tune EMA epoch 2 of each lane,
the epoch the LB-0.66366 3x256 used.
References: REF3 = ftD256L3_H e2 (LB 0.66366, current best), REF2 = ftD256_H e3 (LB 0.66235).
Lanes: L3e12 = 3x256 with a 12-epoch pretrain; L4 = 4x256, 7-epoch pretrain. Both: R fine-tune lr 1e-4, 6-epoch schedule."""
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
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
unch = np.array([not cat[g]["chained"] for g in H])
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
CN = ["fine", "u.241", "u.469", "coarse"]


def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def robust(A, B):
    idx = np.arange(len(H))
    tot = wp(A, idx) - wp(B, idx)
    loo = np.array([tot - (NL.wp_from_moments(A.sum(0) - A[i])[0] - NL.wp_from_moments(B.sum(0) - B[i])[0]) for i in idx])
    k1 = np.ones(len(idx), bool); k1[np.argsort(-loo)[:3]] = False
    return dict(gain=tot, drop_best3=wp(A, idx[k1]) - wp(B, idx[k1]), helped=float((loo > 0).mean()))


cache = {}


def mom(run, ep):
    key = (str(run), ep)
    if key not in cache:
        cache[key] = NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M)
    return cache[key]


def curve(run):
    if run is None or not (run / "metrics.jsonl").exists():
        return "missing"
    return " ".join(f"{json.loads(l)['wp']:.4f}" for l in (run / "metrics.jsonl").read_text().splitlines())


REF3 = (R / "ftD256L3_H_20261027_220529", 2)
REF2 = (R / "ftD256_H_20261027_040359", 3)
PRE3 = R / "D256L3_s42_20261027_200905"
lanes = {"L3e12": (latest("D256L3e12_s42"), 12, latest("ftD256L3e12_H")), "L4": (latest("D256L4_s42"), 7, latest("ftD256L4_H"))}

print("H by epoch (all 256 H seqs):")
print(f"   3x256 7-ep pretrain (LB model's)  {curve(PRE3)}")
print(f"   3x256 fine-tune (LB 0.66366)      {curve(REF3[0])}")
for tag, (pre, ep, ft) in lanes.items():
    print(f"   {tag:5s} pretrain ({ep} ep)            {curve(pre)}")
    print(f"   {tag:5s} fine-tune                    {curve(ft)}")

print("\npretrain final epoch vs the 3x256 7-ep pretrain (all H / unchained H):")
B = mom(PRE3, 7)
for tag, (pre, ep, ft) in lanes.items():
    if pre is None or not (pre / "oof" / f"ema_epoch{ep:02d}_pred.npy").exists():
        print(f"   {tag}: missing"); continue
    A = mom(pre, ep)
    print(f"   {tag} e{ep}: {wp(A, np.arange(len(H))):.5f} ({wp(A, np.arange(len(H))) - wp(B, np.arange(len(H))):+.4f}) | "
          f"unchained {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}")

for rname, (rrun, rep) in (("REF3 3x256 ft e2 (LB 0.66366)", REF3), ("REF2 2x256 ft e3 (LB 0.66235)", REF2)):
    print(f"\n== vs {rname}")
    B = mom(rrun, rep)
    for tag, (pre, ep, ft) in lanes.items():
        for e in (2, 3):
            if ft is None or not (ft / "oof" / f"ema_epoch{e:02d}_pred.npy").exists():
                print(f"   {tag} ft e{e}: missing"); continue
            A = mom(ft, e); r = robust(A, B)
            per = " ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN))
            pk = "  <- packaged (pre-registered)" if e == 2 else ""
            print(f"   {tag:5s} ft e{e}: {wp(A, np.arange(len(H))):.5f} | gain {r['gain']:+.4f}, unchained "
                  f"{wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}, drop best 3 {r['drop_best3']:+.4f}, "
                  f"helped {100 * r['helped']:.0f}% | {per}{pk}")
print("\nReminder: sub-0.003 H differences are noise here (3x256 was +0.0000 on H, +0.0013 on LB); upload both e2 zips.")
