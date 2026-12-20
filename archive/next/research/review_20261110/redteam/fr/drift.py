"""final_round: how fast is rank 105 being overtaken? Uses only the saved public leaderboard JSON (text data)."""
import json, sys, io
from collections import Counter
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
fn = sys.argv[1]
d = json.load(open(fn, encoding="utf-8"))["leaderboard"]
rows = [x for x in d if x.get("best_score") is not None]
print("keys", sorted(rows[0].keys()))
US = 0.66505
above = [x for x in rows if x["best_score"] > US + 1e-9]
print("entries above us", len(above))
tkey = "best_submission_time" if "best_submission_time" in rows[0] else None
print("time key", tkey)
if tkey:
    c = Counter((x[tkey] or "")[:10] for x in above)
    cum = 0
    for day in sorted(c):
        cum += c[day]
        print(f"  best set on {day}: {c[day]:3d}  (cum {cum})")
    # our best was uploaded 2026-11-08 ~02:12 UTC. Entries above us whose best is OLDER than that were certainly above us then.
    old = sum(1 for x in above if (x[tkey] or "") < "2026-11-08T03")
    print("above us with best older than 2026-11-08 03:00:", old, "-> our rank on Nov 8 was between", old + 1, "and", len(above) + 1)
    for cut in ("2026-11-09T00", "2026-11-10T00"):
        o = sum(1 for x in above if (x[tkey] or "") < cut)
        print(f"above us with best older than {cut}: {o}")
    # band just below us: how many entries within 0.001 / 0.002 below us were active in the last 48 h (candidates to pass us)
    for w in (0.0005, 0.001, 0.002, 0.003):
        band = [x for x in rows if US - w <= x["best_score"] <= US]
        act = [x for x in band if (x[tkey] or "") >= "2026-11-08T14"]
        print(f"  band [{US-w:.4f},{US:.4f}]: {len(band)} entries, {len(act)} set their best in the last 48 h")
    # score needed for rank 50 / 100 if every entry active in the last 48h gains g more by Nov 15
    import numpy as np
    s = np.array([x["best_score"] for x in rows]); act = np.array([(x[tkey] or "") >= "2026-11-08T14" for x in rows])
    for g in (0.0, 0.0005, 0.001, 0.0015):
        s2 = np.sort(np.where(act, s + g, s))[::-1]
        print(f"  if entries active in the last 48 h gain +{g:.4f}: #10 {s2[9]:.5f} #50 {s2[49]:.5f} #100 {s2[99]:.5f}; rank of 0.66505 = {1+int((s2>US).sum())}; of 0.6660 = {1+int((s2>0.6660).sum())}; of 0.6670 = {1+int((s2>0.6670).sum())}")
ns = [x.get("n_submissions") or 0 for x in above]
import statistics
print("n_subs of entries above us: median", statistics.median(ns), "share with >= 100:", sum(n >= 100 for n in ns) / len(ns), "share with <= 20:", sum(n <= 20 for n in ns) / len(ns))
