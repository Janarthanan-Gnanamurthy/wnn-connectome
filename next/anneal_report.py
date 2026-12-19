"""Teacher-annealing round report (pod_anneal.sh, 2026-11-11). Paired comparisons of each lane against ITS control
on the all-valid pretrain moments written by eval_all_valid.py, plus the fine-tune H curves of the pulled runs.
  every 3x320 lane (A1 / A5 / A1d) vs L3H320_big2 (the LB-best pretrain); a 3x384 lane vs W384_ctrl (DRA_W384).
GATE (DESIGN of the round): all-valid NON-FINE pretrain delta >= +0.0010 vs the control -> fine-tune e2 is packaged.
usage: python anneal_report.py <allvalid_anneal dir>"""
import json
import re
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

CLASS_NAMES = ["fine", "u241", "u469", "coarse"]
CONTROLS = {"L3H320_big2": "ftDBT_L3H320_H_2*", "W384_ctrl": "ftDRA_W384_H_2*"}
GATE = 0.0010

d = Path(sys.argv[1])
res = json.load(open(d / "results.json"))["results"]
# lanes = every non-control tag; its note is "anneal tag:hidden:dropout:alpha_end" -> control of the same width
PAIRS = []
for t, r in res.items():
    if t in CONTROLS:
        continue
    m = re.search(r":(\d+):", r.get("note", ""))
    PAIRS.append((t, "W384_ctrl" if m and m.group(1) == "384" else "L3H320_big2"))
FT = dict(CONTROLS, **{t: f"ftANN_{t}_H_2*" for t, _ in PAIRS})
mom = {t: np.load(d / f"{t}_moments.npy") for t in res}
n = next(iter(mom.values())).shape[0]
cls = np.load(NEXT / "folds" / "valid_unit_class.npy")[:n]
nonfine = cls != 0


def wp(M, sel):
    return float(NL.wp_from_moments(M[sel].sum(0))[0])


def ft_curve(tag):
    hits = sorted((NEXT / "runs").glob(FT[tag]))
    if not hits:
        return "(no fine-tune run found)"
    txt = (hits[-1] / "log.txt").read_text(encoding="utf-8", errors="replace")
    ep = re.findall(r"epoch (\d+) eval.*?WP ([0-9.]+)", txt)
    return " ".join(f"e{e} {w}" for e, w in ep) + f"  [{hits[-1].name}]"


print(f"All-valid pretrain ({n} seqs). Gate: non-fine delta >= +{GATE:.4f} vs the lane's control.\n")
print(f"{'tag':12s} {'all':>7s} {'nonfine':>8s} " + " ".join(f"{c:>7s}" for c in CLASS_NAMES))
for t in res:
    M = mom[t]
    print(f"{t:12s} {wp(M, np.ones(n, bool)):7.4f} {wp(M, nonfine):8.4f} "
          + " ".join(f"{wp(M, cls == k):7.4f}" for k in range(4)))
print()
for a, b in PAIRS:
    if a not in mom or b not in mom:
        print(f"{a} vs {b}: missing ({'no ' + a if a not in mom else 'no ' + b})")
        continue
    r = NL.paired_bootstrap(mom[a][nonfine], mom[b][nonfine], 1000)
    ra = NL.paired_bootstrap(mom[a], mom[b], 1000)
    lo, hi = r["ci95"]
    verdict = "PASS" if r["delta"] >= GATE else "FAIL"
    per = " ".join(f"{CLASS_NAMES[k]} {wp(mom[a], cls == k) - wp(mom[b], cls == k):+.4f}" for k in range(4))
    print(f"{a} vs {b}: NON-FINE {r['delta']:+.4f} [{lo:+.4f},{hi:+.4f}] P>0 {r['p_gt0']:.2f} -> {verdict} | "
          f"all {ra['delta']:+.4f} | {per}")
print("\nNext-lane rule (user 2026-11-11: run A1d first, then A5 or A1 based on its result):")
for t, ctl in PAIRS:
    if re.search(r"_e\d$", t) or not all(f"{t}_e{e}" in mom for e in (3, 5)):
        continue
    nf = {e: wp(mom[f"{t}_e{e}"] if e != 7 else mom[t], nonfine) for e in (3, 5, 7)}
    dlt = NL.paired_bootstrap(mom[t][nonfine], mom[ctl][nonfine], 1000)["delta"]
    curve = " ".join(f"e{e} {v:.4f}" for e, v in nf.items())
    if dlt >= GATE:
        rec = f"PASS -> package {t} ft e2; next lane A1 (same ramp, dropout 0.1) as a second candidate"
    elif max(nf[3], nf[5]) > nf[7] + 0.0005:
        rec = "late all-truth phase HURTS (mid-ramp checkpoint beats the end) -> next lane A5 (ramp ends at 0.5)"
    elif dlt < -0.002:
        rec = "annealing to full truth hurts overall -> A5 is the last try (or stop)"
    else:
        rec = "no late overfit, but short of the gate -> next lane A1 (dropout 0.1: the extra dropout may hold it back)"
    print(f"  {t}: non-fine {curve} | e7 vs {ctl} {dlt:+.4f} -> {rec}")
print("\nFine-tune on R, H WP per epoch (packaging uses e2):")
for t in [c for c in CONTROLS if c in res] + [a for a, _ in PAIRS]:
    print(f"  {t:12s} {ft_curve(t)}")
