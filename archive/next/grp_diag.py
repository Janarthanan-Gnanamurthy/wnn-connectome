"""Caveat checks for G2 (per-class heads from pretraining), H, inference + CPU.
C3 routing stability: class-head accuracy and confidence by row position.
C4 fragility: per-sequence leave-one-out contributions to G2's gain over D1 (all H and fine ticks).
C5 do the heads really differ? spread of the 4 head outputs on the same rows, per true class."""
import sys
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import coarse as CO  # noqa: E402

R = NEXT / "runs"
H = list(NL.heldout_groups())
vc = NL.valid_classes()[H]
g2 = sorted(R.glob("ftGRP_pre_H_2*"))[-1]
model, _, _ = CO.load_coarse_checkpoint(g2 / "checkpoints" / "epoch006.pt", weights="ema", device="cuda")
model.eval()
T_ = NL.SEQ_LEN
acc_by = {b: [0, 0] for b in ("99-200", "200-500", "500-1000", "1000-5000", "5000+")}
conf_by = {b: [] for b in acc_by}
spread = {c: [] for c in range(4)}
i0 = 0
with torch.no_grad():
    for b in NL.BatchLoader(NL.SeqReader(), [("valid", int(g)) for g in H], 32, shuffle_seed=None, prefetch=1):
        B = b["X"].shape[0]
        feats = NL.model_inputs(torch.from_numpy(b["X"]).to("cuda"), model.input_variant, exact_ema=NL.ema_exact_np(b["X"]))
        hs = model.zero_hidden(B, "cuda")
        P, YK = [], []
        for s in range(0, T_, 1000):
            h, hs = model.backbone(feats[:, s:s + 1000], hs)
            P.append(torch.softmax(model.head_class(h).float(), -1).cpu().numpy())
            YK.append(torch.stack([hd(h).float() for hd in model.group_heads], -2).cpu().numpy())
        P = np.concatenate(P, 1)
        YK = np.concatenate(YK, 1)
        cls = vc[i0:i0 + B]
        for nm, (lo, hi) in zip(acc_by, ((99, 200), (200, 500), (500, 1000), (1000, 5000), (5000, T_))):
            pr = P[:, lo:hi]
            acc_by[nm][0] += int((pr.argmax(-1) == cls[:, None]).sum())
            acc_by[nm][1] += pr.shape[0] * pr.shape[1]
            conf_by[nm].append(np.take_along_axis(pr, cls[:, None, None].repeat(pr.shape[1], 1), -1).mean())
        S = np.asarray(b["S"])
        for j in range(B):
            rows = np.flatnonzero(S[j])[::5]
            spread[int(cls[j])].append(np.abs(YK[j, rows] - YK[j, rows].mean(1, keepdims=True)).mean())
        i0 += B
print("C3 routing: class-head accuracy / mean probability of the true class, by row position")
for nm in acc_by:
    print(f"   rows {nm:10s} accuracy {100 * acc_by[nm][0] / acc_by[nm][1]:6.2f}%  P(true class) {np.mean(conf_by[nm]):.3f}")
print("\nC5 average |head_c - mean of the 4 heads| on scored rows (how different the heads are), by true class")
for c, nm in enumerate(["fine", "0.241", "0.469", "coarse"]):
    print(f"   {nm:7s} {np.mean(spread[c]):.3f}")

Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
Pg = np.asarray(T.load_src(g2, 6, H), np.float32)
Pd = np.asarray(T.load_src(R / "ftD1_H_hard_20261027_015623", 6, H), np.float32)
Mg, Md = NL.seq_moments(Y, Pg, M), NL.seq_moments(Y, Pd, M)
print("\nC4 fragility: leave-one-out contribution of each sequence to G2's gain over D1")
for nm, sel in (("all H", np.ones(len(H), bool)), ("fine ticks", vc == 0)):
    idx = np.flatnonzero(sel)
    tot = NL.wp_from_moments(Mg[idx].sum(0))[0] - NL.wp_from_moments(Md[idx].sum(0))[0]
    loo = np.array([tot - (NL.wp_from_moments(Mg[idx].sum(0) - Mg[i])[0] - NL.wp_from_moments(Md[idx].sum(0) - Md[i])[0])
                    for i in idx])
    o = np.argsort(-loo)
    keep = np.ones(len(idx), bool); keep[o[:3]] = False
    rest = NL.wp_from_moments(Mg[idx[keep]].sum(0))[0] - NL.wp_from_moments(Md[idx[keep]].sum(0))[0]
    pos = (loo > 0).mean()
    print(f"   {nm:10s} gain {tot:+.4f}; top 3 sequences {[int(H[idx[i]]) for i in o[:3]]} carry {100 * loo[o[:3]].sum() / tot:.0f}%; "
          f"without them {rest:+.4f}; {100 * pos:.0f}% of sequences contribute positively")
