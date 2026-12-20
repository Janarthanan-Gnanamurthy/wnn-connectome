"""TD(lambda) at 3x320 report (pod_td.sh): each lane vs the LB-best 3x320 (same recipe, look-ahead LAe2e; LB 0.66505).
  TD97 = look-ahead half replaced by hold-restricted TD(0.97) labels; TDMIX = 0.5 LAe2e + 0.5 TD97.
Informational: H differences below ~0.003 are noise (though 3x320 was +0.0007 on H and on LB). Packaging = ft epoch 2."""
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


BPRE, BFT = latest("DBT_L3H320_s42"), latest("ftDBT_L3H320_H")
for tag in ("TD97", "TDMIX", "W384T"):
    npre, nft = latest(f"DTD_{tag}_s42"), latest(f"ftDTD_{tag}_H")
    print(f"\n== {tag} vs the LB-best 3x320 (LAe2e look-ahead)")
    print(f"   pretrain H by epoch  new {curve(npre)}\n                        best {curve(BPRE)}")
    print(f"   fine-tune H by epoch new {curve(nft)}\n                        best {curve(BFT)}")
    if npre is not None and (npre / "oof" / "ema_epoch07_pred.npy").exists():
        compare("pretrain e7        ", mom(npre, 7), mom(BPRE, 7))
    for e in (2, 3):
        if nft is not None and (nft / "oof" / f"ema_epoch{e:02d}_pred.npy").exists():
            compare(f"fine-tune e{e}{' (packaged)' if e == 2 else '           '}", mom(nft, e), mom(BFT, 2 if e == 2 else 3))
print("\nReminder: sub-0.003 H differences are noise; the LB decides.")
