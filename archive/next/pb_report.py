"""Pure batch-Pearson pretrain (PB) vs matched D1-recipe controls, two seeds, robust statistics on H.
Variants: PB pretrain + the standard D1 fine-tune (primary: only the pretrain loss changed) and PB pretrain +
batch-Pearson fine-tune (secondary). Controls: seed 42 = D1 (ftD1_H_hard), seed 43 = D2 (pod run of the D1 recipe; the local C43 control was stopped).
Pre-registered pass (same as G3): mean pooled gain >= +0.003 AND mean drop-best-3 > 0 AND mean share helped > 50%.
Also: pretrain epoch-5 scores, and prediction scale (does the anchor keep the output in the usual range?)."""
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


def preds(run, ep=6):
    return None if run is None else np.asarray(T.load_src(run, ep, H), np.float32)


def wp(Ms, idx): return NL.wp_from_moments(Ms[idx].sum(0))[0]


def robust(A, B, sel):
    idx = np.flatnonzero(sel)
    tot = wp(A, idx) - wp(B, idx)
    loo = np.array([tot - (NL.wp_from_moments(A[idx].sum(0) - A[i])[0] - NL.wp_from_moments(B[idx].sum(0) - B[i])[0]) for i in idx])
    o = np.argsort(-loo)
    k1 = np.ones(len(idx), bool); k1[o[:3]] = False
    k2 = np.ones(len(idx), bool); k2[o[-3:]] = False
    return dict(gain=tot, drop_best3=wp(A, idx[k1]) - wp(B, idx[k1]), drop_worst3=wp(A, idx[k2]) - wp(B, idx[k2]),
                helped=float((loo > 0).mean()))


def pre_ep5(run):
    if run is None or not (run / "metrics.jsonl").exists():
        return None
    for line in (run / "metrics.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("epoch") == 5:
            return r["wp"]
    return None


print("pretrain, epoch 5 (all H):")
for nm, a, b in (("seed 42", latest("PB42"), R / "D1_s42_LAe2e_20261027_011125"), ("seed 43", latest("PB43"), R / "D2_s43_20261027_032829")):
    pa, pb = pre_ep5(a), pre_ep5(b)
    if pa is None or pb is None:
        print(f"   {nm}: missing"); continue
    print(f"   {nm}: batch-Pearson {pa:.4f} vs control {pb:.4f} ({pa - pb:+.4f})")

ctrl = {"seed 42": R / "ftD1_H_hard_20261027_015623", "seed 43": R / "ftD2_H_20261027_035214"}   # C43 stopped by user 17:13
cache = {}


def mom(run):
    if run not in cache:
        P = preds(run)
        cache[run] = None if P is None else (NL.seq_moments(Y, P, M), P)
    return cache[run]


print("\nprediction scale on H scored rows (|y|-weighted rms; share clipped at +-2):")
for nm, run in (("control s42", ctrl["seed 42"]), ("control s43", ctrl["seed 43"]), ("PB s42 std-ft", latest("ftPB42_H")),
                ("PB s42 PB-ft", latest("ftPB42p_H")), ("PB s43 std-ft", latest("ftPB43_H")), ("PB s43 PB-ft", latest("ftPB43p_H"))):
    r = mom(run) if run is not None else None
    if r is None:
        continue
    P = r[1][M]; yy = np.clip(Y[M], -2, 2); w = np.abs(yy)
    rms = np.sqrt((w * P ** 2).sum(0) / w.sum(0))
    print(f"   {nm:14s} rms t0 {rms[0]:.3f} t1 {rms[1]:.3f} | clipped {100 * (np.abs(P) > 2).mean():.3f}%")

allsel = np.ones(len(H), bool)
for vname, pref in (("PB pretrain + standard fine-tune (primary)", "ftPB4{}_H"), ("PB pretrain + PB fine-tune", "ftPB4{}p_H")):
    print(f"\n== {vname}")
    rows = []
    for seed, nm in ((2, "seed 42"), (3, "seed 43")):
        a, b = latest(pref.format(seed)), ctrl[nm]
        ra, rb = (mom(a) if a else None), (mom(b) if b else None)
        if ra is None or rb is None:
            print(f"{nm}: missing ({a}, {b})"); continue
        A, B = ra[0], rb[0]
        r = robust(A, B, allsel); rows.append(r)
        per = " | ".join(f"{cn} {wp(A, np.flatnonzero(vc == c)) - wp(B, np.flatnonzero(vc == c)):+.4f}" for c, cn in enumerate(CN))
        print(f"{nm}: PB {wp(A, np.flatnonzero(allsel)):.4f} vs control {wp(B, np.flatnonzero(allsel)):.4f} | gain {r['gain']:+.4f}, "
              f"drop best 3 {r['drop_best3']:+.4f}, drop worst 3 {r['drop_worst3']:+.4f}, seqs helped {100 * r['helped']:.0f}%")
        print(f"   by class: {per} | unchained H {wp(A, np.flatnonzero(unch)) - wp(B, np.flatnonzero(unch)):+.4f}")
    if len(rows) == 2:
        mg = np.mean([r["gain"] for r in rows]); md = np.mean([r["drop_best3"] for r in rows]); mh = np.mean([r["helped"] for r in rows])
        ok = mg >= 0.003 and md > 0 and mh > 0.5
        print(f"mean over seeds: gain {mg:+.4f}, drop best 3 {md:+.4f}, seqs helped {100 * mh:.0f}% -> {'PASS' if ok else 'FAIL'} "
              f"(needs gain >= +0.003, drop best 3 > 0, helped > 50%)")
c42, c43 = mom(ctrl["seed 42"]), (mom(ctrl["seed 43"]) if ctrl["seed 43"] else None)
if c43 is not None:
    r = robust(c43[0], c42[0], allsel)
    print(f"\nseed noise (control s43 vs s42): gain {r['gain']:+.4f}, drop best 3 {r['drop_best3']:+.4f}, helped {100 * r['helped']:.0f}%")
