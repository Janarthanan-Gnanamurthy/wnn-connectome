"""Block round 2 report (pod_blk2.sh). Selection rule from analyze_gap.py: the LB has risen when TRAIN FIT (training loss
vs the TRUE targets, final pretrain epoch) improved while H held; it fell when fit improved but H dropped (overfit).
  LGD2 = 3x384 lrgate, pretrain dropout 0.2 (round 1 LG384: fit 0.5016 but H 0.6749 -> overfit)
  RSI1 = 3x384 resscale, scale init 1.0 (round 1 RS384: fit 0.5085 -> underfit)
Each vs the LB-best 3x320 (fit 0.5038, H pre 0.6766, ft e2 0.68034) and vs its round-1 version."""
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


def metrics(run):
    return [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()] if run and (run / "metrics.jsonl").exists() else []


def compare(label, A, B):
    tot = wp(A) - wp(B)
    loo = np.array([tot - (NL.wp_from_moments(A.sum(0) - A[i])[0] - NL.wp_from_moments(B.sum(0) - B[i])[0]) for i in ALL])
    k = np.ones(len(H), bool); k[np.argsort(-loo)[:3]] = False
    per = " ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN))
    print(f"   {label}: {wp(A):.5f} vs {wp(B):.5f} | gain {tot:+.4f}, unchained {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}, "
          f"drop best 3 {wp(A, ALL[k]) - wp(B, ALL[k]):+.4f}, helped {100 * (loo > 0).mean():.0f}% | {per}")


print("TRAIN FIT vs H (final pretrain epoch; train fit = training loss vs TRUE targets, lower = better fit)")
print(f"   {'model':34s} {'train fit (corr)':>16s} {'H pre':>7s} {'H ft e2':>8s}   verdict by the rule")
best_fit = None
for name, pp, fp in (("3x320 highway (LB-best)", "DBT_L3H320_s42", "ftDBT_L3H320_H"),
                     ("round 1: 3x384 lrgate", "DBLK_LG384_s42", "ftDBLK_LG384_H"),
                     ("round 2: 3x384 lrgate dropout 0.2", "DBLK_LGD2_s42", "ftDBLK_LGD2_H"),
                     ("round 1: 3x384 resscale init 0.1", "DBLK_RS384_s42", "ftDBLK_RS384_H"),
                     ("round 2: 3x384 resscale init 1.0", "DBLK_RSI1_s42", "ftDBLK_RSI1_H")):
    pre, ft = latest(pp), latest(fp)
    mm = metrics(pre)
    if not mm:
        print(f"   {name:34s} missing"); continue
    fit, hp = mm[-1]["train_loss"].get("hard_corr", float("nan")), mm[-1]["wp"]
    fe = next((r["wp"] for r in metrics(ft) if r["epoch"] == 2), float("nan"))
    if best_fit is None:
        best_fit, best_h, verdict = fit, hp, "reference"
    else:
        better_fit, h_holds = fit < best_fit - 0.0005, hp >= best_h - 0.0005
        verdict = ("fits better, H holds -> LB candidate" if better_fit and h_holds else
                   "fits better but H drops -> overfit" if better_fit else
                   "fits no better -> no LB gain expected")
    print(f"   {name:34s} {fit:16.5f} {hp:7.4f} {fe:8.4f}   {verdict}")
    print(f"      train fit by epoch: " + " ".join(f"{r['train_loss'].get('hard_corr', float('nan')):.4f}" for r in mm) +
          " | H " + " ".join(f"{r['wp']:.4f}" for r in mm))

BPRE, BFT = latest("DBT_L3H320_s42"), latest("ftDBT_L3H320_H")
for tag in ("LGD2", "RSI1"):
    npre, nft = latest(f"DBLK_{tag}_s42"), latest(f"ftDBLK_{tag}_H")
    print(f"\n== {tag} vs the LB-best 3x320 highway")
    if npre is not None and (npre / "oof" / "ema_epoch07_pred.npy").exists():
        compare("pretrain e7        ", mom(npre, 7), mom(BPRE, 7))
    for e in (2, 3):
        if nft is not None and (nft / "oof" / f"ema_epoch{e:02d}_pred.npy").exists():
            compare(f"fine-tune e{e}{' (packaged)' if e == 2 else '           '}", mom(nft, e), mom(BFT, e))
print("\nReminder: H alone has been flat (~0.677) across every size; the LB tracked train fit with H holding.")
