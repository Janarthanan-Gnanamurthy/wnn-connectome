"""Round 3 report (pod_lat.sh): bigger look-ahead teacher (3x256 CoLA, labels/trainLA_LAT3_la.npy) under 3x320 students.
  A = new look-ahead + gen-2 causal (trainBig3), B = new look-ahead + gen-1 causal (trainBig2).
Both against the LB-best 3x320 (DBT_L3H320 / ftDBT_L3H320_H e2, LB 0.66505: old look-ahead LAe2e + trainBig2), so
B - best isolates the look-ahead change and A - B the causal generation. Informational; packaging = ft epoch 2 (pre-registered)."""
import json
import re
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


print("look-ahead teachers (epoch teacher H WP from the training logs):")
for nm, pat in (("LAe2e 2x128 (current labels)", "LAe2e_s44_*"), ("LAT3 3x256 (new labels)", "LAT3_s44_*")):
    runs = sorted(R.glob(pat))
    txt = (runs[-1] / "log.txt").read_text(encoding="utf-8", errors="replace") if runs and (runs[-1] / "log.txt").exists() else ""
    ws = re.findall(r"epoch (\d+) teacher eval .*?teacher WP ([0-9.]+)", txt)
    print(f"   {nm:30s} " + (" ".join(f"e{e} {w[:6]}" for e, w in ws) if ws else "missing"))

BEST = (latest("DBT_L3H320_s42"), latest("ftDBT_L3H320_H"))
for tag, desc in (("A", "new look-ahead + gen-2 causal"), ("B", "new look-ahead + gen-1 causal")):
    npre, nft = latest(f"DLAT_{tag}_s42"), latest(f"ftDLAT_{tag}_H")
    print(f"\n== lane {tag} ({desc}) vs LB-best 3x320 (old look-ahead, gen-1 causal; LB 0.66505)")
    print(f"   pretrain H by epoch  new {curve(npre)}\n                        old {curve(BEST[0])}")
    print(f"   fine-tune H by epoch new {curve(nft)}\n                        old {curve(BEST[1])}")
    if npre is not None and (npre / "oof" / "ema_epoch07_pred.npy").exists():
        compare("pretrain e7        ", mom(npre, 7), mom(BEST[0], 7))
    for e in (2, 3):
        if nft is not None and (nft / "oof" / f"ema_epoch{e:02d}_pred.npy").exists():
            compare(f"fine-tune e{e}{' (packaged)' if e == 2 else '           '}", mom(nft, e), mom(BEST[1], e))
a, b = latest("ftDLAT_A_H"), latest("ftDLAT_B_H")
if a and b and (a / "oof" / "ema_epoch02_pred.npy").exists() and (b / "oof" / "ema_epoch02_pred.npy").exists():
    print("\n== A vs B (gen-2 vs gen-1 causal, same new look-ahead)")
    compare("fine-tune e2       ", mom(a, 2), mom(b, 2))
print("\nReminder: sub-0.003 H differences are noise; 3x320 was +0.0007 on H and +0.0007 on LB. The LB decides.")
