"""Does fine-tuning on R leak into H through time-chained sequences? (H inference + CPU)
H sequences whose chain component (folds_K5_chain2026 links: last row -> first row) contains an R sequence are
'chained to R' (their time neighbours were fine-tuned on). Compare H on chained vs unchained sequences for models
with and without the R fine-tune; the pretrain-only models (never saw R) give the baseline difference.
Difference-in-differences with a paired bootstrap over sequences."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

RUNS = NEXT / "runs"
H = NL.heldout_groups()
n = len(H)
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
F = json.loads((NEXT / "folds" / "folds_K5_chain2026.json").read_text())
parent = list(range(F["n"]))


def find(a):
    while parent[a] != a:
        parent[a] = parent[parent[a]]
        a = parent[a]
    return a


for a_, b_ in F["links"]:
    parent[find(a_)] = find(b_)
Hs = set(H)
comp_has_R = {}
for g in range(F["n"]):
    if g not in Hs:
        comp_has_R[find(g)] = True
chained = np.array([comp_has_R.get(find(g), False) for g in H])
cls = NL.valid_classes()[H]
print(f"H: {n} seqs, {chained.sum()} chained to an R sequence, {(~chained).sum()} not. Coarse-tick share: "
      f"chained {100 * (cls[chained] == 3).mean():.0f}%, unchained {100 * (cls[~chained] == 3).mean():.0f}%")


def pre_preds(ckpt):
    m, _, _ = NL.load_checkpoint(ckpt, weights="ema", device="cuda")
    P, _, _ = NL.predict_groups(m, NL.SeqReader(), H, batch=32, device="cuda")
    return P


MODELS = {
    "D256 pretrain e7 (no R)": pre_preds(RUNS / "D256_s42_20261027_032829" / "checkpoints" / "epoch007.pt"),
    "D1 pretrain e5 (no R)": pre_preds(RUNS / "D1_s42_LAe2e_20261027_011125" / "checkpoints" / "epoch005.pt"),
    "LB-best = D256 + R fine-tune e3 (LB 0.66235)": T.load_src(*T.LBBEST["src"][0], H),
    "D1 + R fine-tune e6 (LB 0.65980)": T.load_src(RUNS / "ftD1_H_hard_20261027_015623", 6, H),
    "CH2000 = D256 + R fine-tune chunk 2000 e6 (LB ~0.6595)": T.load_src(sorted(RUNS.glob("ftD256_H_chunk2000_2*"))[-1], 6, H),
}
Ms = {k: NL.seq_moments(Y, np.asarray(v, np.float32), M) for k, v in MODELS.items()}


def wp_sub(Mx, sel):
    return NL.wp_from_moments(Mx[sel].sum(0))[0]


print(f"\n{'model':55s} {'all H':>7s} {'chained':>8s} {'unchained':>10s} {'chained - unchained':>20s}")
for k, Mx in Ms.items():
    a, c, u = wp_sub(Mx, np.ones(n, bool)), wp_sub(Mx, chained), wp_sub(Mx, ~chained)
    print(f"{k:55s} {a:7.4f} {c:8.4f} {u:10.4f} {c - u:+20.4f}")

rng = np.random.default_rng(0)
idx_c, idx_u = np.flatnonzero(chained), np.flatnonzero(~chained)


def did(Mf, Mp, B=4000):
    out = []
    for _ in range(B):
        ic = rng.choice(idx_c, len(idx_c))
        iu = rng.choice(idx_u, len(idx_u))
        f = NL.wp_from_moments(Mf[ic].sum(0))[0] - NL.wp_from_moments(Mf[iu].sum(0))[0]
        p = NL.wp_from_moments(Mp[ic].sum(0))[0] - NL.wp_from_moments(Mp[iu].sum(0))[0]
        out.append(f - p)
    out = np.array(out)
    return out.mean(), np.percentile(out, [2.5, 97.5])


print("\nextra advantage of chained sequences after the R fine-tune (fine-tuned gap minus its pretrain's gap):")
for ft, pre in (("LB-best = D256 + R fine-tune e3 (LB 0.66235)", "D256 pretrain e7 (no R)"),
                ("CH2000 = D256 + R fine-tune chunk 2000 e6 (LB ~0.6595)", "D256 pretrain e7 (no R)"),
                ("D1 + R fine-tune e6 (LB 0.65980)", "D1 pretrain e5 (no R)")):
    m_, ci = did(Ms[ft], Ms[pre])
    print(f"   {ft:55s} {m_:+.4f}  CI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]")
print("\nfine-tune gain (fine-tuned minus pretrain) on each subset:")
for ft, pre in (("LB-best = D256 + R fine-tune e3 (LB 0.66235)", "D256 pretrain e7 (no R)"),
                ("CH2000 = D256 + R fine-tune chunk 2000 e6 (LB ~0.6595)", "D256 pretrain e7 (no R)"),
                ("D1 + R fine-tune e6 (LB 0.65980)", "D1 pretrain e5 (no R)")):
    print(f"   {ft:55s} chained {wp_sub(Ms[ft], chained) - wp_sub(Ms[pre], chained):+.4f}   unchained "
          f"{wp_sub(Ms[ft], ~chained) - wp_sub(Ms[pre], ~chained):+.4f}")
