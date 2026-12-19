"""Step 1b report (pod_bigt.sh): new causal labels (trainBig2: mean of the 3x256 and 4x256 pretrains) vs the old ones
(mean of four 2x128), everything else identical. Informational: H has not ranked models that later differed on the LB;
pre-registered packaging = fine-tune EMA epoch 2 of each lane, int8 engine3.
usage: python bigt_report.py [lane tags, default L4H256 L3H320]; runs DBT_<tag>_s42 / ftDBT_<tag>_H, each against its
same-size old-label twin (when one exists) and against the LB-best 4x256 (ftD256L4_H e2, LB 0.66435)."""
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
ALL = np.arange(len(H))


def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None


def wp(Ms, idx=ALL): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def mom(run, ep): return NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M)


def curve(run):
    if run is None or not (run / "metrics.jsonl").exists():
        return "missing"
    return " ".join(f"{json.loads(l)['wp']:.4f}" for l in (run / "metrics.jsonl").read_text().splitlines())


def compare(label, A, B):
    tot = wp(A) - wp(B)
    loo = np.array([tot - (NL.wp_from_moments(A.sum(0) - A[i])[0] - NL.wp_from_moments(B.sum(0) - B[i])[0]) for i in ALL])
    k = np.ones(len(H), bool); k[np.argsort(-loo)[:3]] = False
    per = " ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN))
    print(f"   {label}: {wp(A):.5f} vs {wp(B):.5f} | gain {tot:+.4f}, unchained {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}, "
          f"drop best 3 {wp(A, ALL[k]) - wp(B, ALL[k]):+.4f}, helped {100 * (loo > 0).mean():.0f}% | {per}")


TWIN = {"L4H256": (R / "D256L4_s42_20261107_212944", R / "ftD256L4_H_20261107_221455"),   # same size, old labels (LB 0.66435)
        "L3H256": (R / "D256L3_s42_20261027_200905", R / "ftD256L3_H_20261027_220529")}   # LB 0.66366
BEST = (R / "D256L4_s42_20261107_212944", R / "ftD256L4_H_20261107_221455")               # current LB-best 4x256
for tag in (sys.argv[1:] or ["L4H256", "L3H320"]):
    npre, nft = latest(f"DBT_{tag}_s42"), latest(f"ftDBT_{tag}_H")
    refs = [("same-size old-label twin", TWIN[tag])] if tag in TWIN else []
    refs.append(("LB-best 4x256 (old labels)", BEST))
    seen = set()
    for rname, (opre, oft) in refs:
        if (opre, oft) in seen:
            continue
        seen.add((opre, oft))
        print(f"\n== {tag} (new labels) vs {rname}")
        print(f"   pretrain H by epoch  new {curve(npre)}\n                        old {curve(opre)}")
        print(f"   fine-tune H by epoch new {curve(nft)}\n                        old {curve(oft)}")
        if npre is not None and (npre / "oof" / "ema_epoch07_pred.npy").exists():
            compare("pretrain e7        ", mom(npre, 7), mom(opre, 7))
        for e in (2, 3):
            if nft is not None and (nft / "oof" / f"ema_epoch{e:02d}_pred.npy").exists():
                compare(f"fine-tune e{e}{' (packaged)' if e == 2 else '           '}", mom(nft, e), mom(oft, e))
print("\nReminder: sub-0.003 H differences are noise (3x256 was +0.0000 on H, +0.0013 on LB); the LB decides.")
