"""Why do bigger / different models not beat the LB-best 3x320, and why does every pretrain stall near H 0.677?
(user request 2026-11-08, after the 3x384 resscale / lrgate round). CPU only: training logs + saved H predictions.

1. FIT vs GENERALISATION (final pretrain epoch, from metrics.jsonl): training loss against the soft labels ('level' =
   weighted MSE, 'corr' = 1 - chunk Pearson) and against the TRUE targets ('hard_level', 'hard_corr'), next to H.
   Same labels -> comparable losses. If bigger models reach lower training loss but not higher H -> they fit train
   better and it does not transfer (generalisation / period shift). If their loss is not lower -> capacity unused
   (the labels / optimisation cap them).
2. WHERE THE GAP SITS (fine-tune e2 and pretrain e7 vs the LB-best): per class, chained/unchained, and how much of
   the difference the top-k sequences carry (concentration).
3. PLATEAU: pretrain H vs parameter count for every 7-epoch recipe run."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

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


def params(run, ep):
    ck = run / "checkpoints" / f"epoch{ep:03d}.pt"
    if not ck.exists():
        return None
    sd = torch.load(str(ck), map_location="cpu", weights_only=False)["model_state_dict"]
    return sum(v.numel() for k, v in sd.items() if not k.startswith(("head_p", "head_delta")))


# (label, pretrain prefix, fine-tune prefix, labels-group, arch)
RUNS = [
    ("2x256 highway", "D256_s42", "ftD256_H", "old", "2x256 hw"),
    ("3x256 highway", "D256L3_s42", "ftD256L3_H", "old", "3x256 hw"),
    ("4x256 highway", "D256L4_s42", "ftD256L4_H", "old", "4x256 hw"),
    ("3x256 highway 12-epoch", "D256L3e12_s42", "ftD256L3e12_H", "old", "3x256 hw"),
    ("4x256 highway", "DBT_L4H256_s42", "ftDBT_L4H256_H", "new", "4x256 hw"),
    ("3x320 highway (LB-best)", "DBT_L3H320_s42", "ftDBT_L3H320_H", "new", "3x320 hw"),
    ("3x384 resscale", "DBLK_RS384_s42", "ftDBLK_RS384_H", "new", "3x384 rs"),
    ("3x384 lrgate", "DBLK_LG384_s42", "ftDBLK_LG384_H", "new", "3x384 lr"),
    ("3x320 highway TD97", "DTD_TD97_s42", "ftDTD_TD97_H", "new+TD", "3x320 hw"),
    ("3x384 plain TD97", "DTD_W384T_s42", "ftDTD_W384T_H", "new+TD", "3x384 pl"),
]
print("1. FIT vs GENERALISATION, final pretrain epoch (losses are epoch averages with dropout; comparable within a label group)")
print(f"   {'model':26s} {'labels':7s} {'params':>8s} | {'soft lvl':>8s} {'soft corr':>9s} | {'TRUE lvl':>8s} {'TRUE corr':>9s} | {'H pre':>7s} {'H ft e2':>8s}")
rows = []
for name, pp, fp, lab, arch in RUNS:
    pre, ft = latest(pp), latest(fp)
    mm = metrics(pre)
    if not mm:
        print(f"   {name:26s} {lab:7s} missing"); continue
    last = mm[-1]; tl = last["train_loss"]
    fm = metrics(ft)
    fte2 = next((r["wp"] for r in fm if r["epoch"] == 2), None)
    n = params(pre, last["epoch"])
    rows.append((name, lab, n, tl, last["wp"], fte2, pre, ft))
    print(f"   {name:26s} {lab:7s} {n / 1e6 if n else 0:7.2f}M | {tl['level']:8.5f} {tl['corr']:9.5f} | {tl.get('hard_level', float('nan')):8.5f} "
          f"{tl.get('hard_corr', float('nan')):9.5f} | {last['wp']:7.4f} {fte2 if fte2 else float('nan'):8.4f}")

print("\n   Training curves (TRUE-target corr loss by epoch, lower = fits train truth better):")
for name, lab, n, tl, hw, fe, pre, ft in rows:
    mm = metrics(pre)
    print(f"   {name:26s} " + " ".join(f"{r['train_loss'].get('hard_corr', float('nan')):.4f}" for r in mm) +
          "   | H " + " ".join(f"{r['wp']:.4f}" for r in mm))

print("\n2. WHERE THE GAP SITS vs the LB-best 3x320 (fine-tune e2, and pretrain e7)")
best_pre, best_ft = latest("DBT_L3H320_s42"), latest("ftDBT_L3H320_H")
Bf, Bp = mom(best_ft, 2), mom(best_pre, 7)
for name, pp, fp in (("3x384 resscale", "DBLK_RS384_s42", "ftDBLK_RS384_H"), ("3x384 lrgate", "DBLK_LG384_s42", "ftDBLK_LG384_H"),
                     ("3x320 TD97", "DTD_TD97_s42", "ftDTD_TD97_H"), ("4x256 new labels", "DBT_L4H256_s42", "ftDBT_L4H256_H")):
    pre, ft = latest(pp), latest(fp)
    for stage, run, ep, B in (("ft e2", ft, 2, Bf), ("pre e7", pre, 7, Bp)):
        if run is None or not (run / "oof" / f"ema_epoch{ep:02d}_pred.npy").exists():
            print(f"   {name:18s} {stage}: missing"); continue
        A = mom(run, ep)
        tot = wp(A) - wp(B)
        loo = np.array([tot - (NL.wp_from_moments(A.sum(0) - A[i])[0] - NL.wp_from_moments(B.sum(0) - B[i])[0]) for i in ALL])
        o = np.argsort(loo)                           # most-hurt first
        conc = " ".join(f"top{k} {loo[o[:k]].sum():+.4f}" for k in (5, 20))
        per = " ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN))
        print(f"   {name:18s} {stage}: {tot:+.4f} | unch {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f} "
              f"chained {wp(A, np.flatnonzero(~unch)) - wp(B, np.flatnonzero(~unch)):+.4f} | {per} | most-hurt seqs: {conc}, "
              f"helped {100 * (loo > 0).mean():.0f}%")

print("\n3. PLATEAU: pretrain H (final epoch) vs size, 7-epoch recipe")
for name, lab, n, tl, hw, fe, pre, ft in sorted(rows, key=lambda r: r[2] or 0):
    print(f"   {n / 1e6 if n else 0:6.2f}M  {name:26s} {lab:7s} H {hw:.4f}")
