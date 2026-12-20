"""final_round: (a) earlier Wunder public boards: what score gap do the reported public->final moves span?
(b) Monte-Carlo reshuffle of the live wnn33 public board under idiosyncratic public->private noise."""
import json, sys, io, math
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
W = "C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/a1a52c62-22af-4dbb-9e72-79c288834909/scratchpad/p1/web/"
def board(fn):
    d = json.load(open(W + fn, encoding="utf-8"))["leaderboard"]
    r = [(x["best_score"], x.get("n_submissions") or 0, x["name"]) for x in d if x.get("best_score") is not None]
    r.sort(key=lambda t: -t[0]); return r
for fn in ["lb_wnn-lob.json", "lb_wnn1.json"]:
    b = board(fn); s = np.array([x[0] for x in b])
    print("==", fn, "rows", len(b))
    print("  public score at rank:", {k: round(float(s[k - 1]), 5) for k in (1, 2, 3, 4, 5, 8, 10, 12, 16, 20, 30, 50) if k <= len(s)})
    for a, c in [(3, 12), (4, 16), (2, 4), (1, 8), (8, 20), (20, 50)]:
        if c <= len(s): print(f"  gap #{a} - #{c}: {s[a-1]-s[c-1]:.5f}  ({100*(s[a-1]-s[c-1])/s[0]:.2f}% of the top score)")
b = board("lb_wnn33_all.json"); s = np.array([x[0] for x in b]); ns = np.array([x[1] for x in b])
US = 0.66505; iu = int(np.argmin(np.abs(s - US))); print("\n== wnn33 rows", len(s), "our index", iu + 1, s[iu], "n_subs", ns[iu])
print("  score at rank:", {k: round(float(s[k - 1]), 5) for k in (1, 8, 10, 20, 30, 50, 75, 100, 105, 150, 200, 300)})
for lo, hi in [(0.6640, 0.6650), (0.6650, 0.6660), (0.6660, 0.6670), (0.6670, 0.6680), (0.6680, 0.6690), (0.6690, 0.6700), (0.6630, 0.6640), (0.6620, 0.6630)]:
    print(f"  entries in [{lo:.4f},{hi:.4f}): {int(((s >= lo) & (s < hi)).sum())}")
print("  relative gain needed to pass k entries above us:", {k: round(float(s[iu - k] - US), 5) for k in (5, 10, 20, 30, 50, 75, 95, 97)})
print("  relative loss that drops us k places:", {k: round(float(US - s[iu + k]), 5) for k in (5, 10, 20, 30, 50, 100)})
print("  median n_subs: top10 %d top50 %d top105 %d ranks 100-200 %d" % (np.median(ns[:10]), np.median(ns[:50]), np.median(ns[:105]), np.median(ns[100:200])))
rng = np.random.default_rng(1); NS = 20000
others = np.delete(s, iu); n_o = np.delete(ns, iu)
def sim(sig, delta=0.0, opt=0.0, fail=0.0, sig_us=None, label=""):
    """private_i = public_i - opt*sqrt(2 ln(max(n_i,2)))*[capped] + N(0,sig); ours = US + delta + N(0,sig_us); fail = P(an entry above 0.655 errors / times out)."""
    if sig_us is None: sig_us = sig
    ranks = np.empty(NS, int)
    pen = opt * np.sqrt(2 * np.log(np.maximum(n_o, 2)))
    top = others > 0.6400            # entries that can matter
    o = others[top]; p = pen[top]
    for k in range(0, NS, 2000):
        e = rng.normal(0, sig, size=(2000, o.size)) if sig > 0 else 0.0
        priv = o[None, :] - p[None, :] + e
        if fail > 0: priv = np.where(rng.random((2000, o.size)) < fail, -1.0, priv)
        mine = US + delta - opt * math.sqrt(2 * math.log(26)) + (rng.normal(0, sig_us, size=2000) if sig_us > 0 else 0.0)
        ranks[k:k + 2000] = 1 + (priv > mine[:, None]).sum(1)
    q = np.percentile(ranks, [5, 25, 50, 75, 95])
    print(f"  {label:44s} median {int(q[2]):4d}  IQR {int(q[1]):4d}-{int(q[3]):4d}  5-95% {int(q[0]):4d}-{int(q[4]):4d} | P(<=50) {np.mean(ranks<=50):.3f} P(<=20) {np.mean(ranks<=20):.4f} P(<=10) {np.mean(ranks<=10):.5f} P(<=8) {np.mean(ranks<=8):.5f} P(>150) {np.mean(ranks>150):.3f}")
print("\n-- pure idiosyncratic noise, same sd for everyone (sd of ONE entry's own public->private change)")
for sg in (0.0003, 0.0005, 0.001, 0.0015, 0.002, 0.003, 0.005):
    sim(sg, label=f"sigma {sg}")
print("\n-- our own shift delta relative to the field, field noise sigma 0.001")
for d in (-0.002, -0.001, 0.0005, 0.001, 0.002, 0.003, 0.005):
    sim(0.001, delta=d, label=f"sigma 0.001, delta {d:+.4f}")
print("\n-- selection optimism: each entry loses opt*sqrt(2 ln n_subs) (we lose opt*sqrt(2 ln 26)); sigma 0.001")
for op in (0.0001, 0.0002, 0.0004):
    sim(0.001, opt=op, label=f"sigma 0.001, opt {op}")
print("\n-- a share of other entries fails on the Final (timeout / error); sigma 0.001")
for f in (0.05, 0.10, 0.20, 0.35, 0.50):
    sim(0.001, fail=f, label=f"sigma 0.001, fail {f:.2f}")
print("\n-- combined favourable case: delta +0.001, opt 0.0002, fail 0.10")
for sg in (0.001, 0.002):
    sim(sg, delta=0.001, opt=0.0002, fail=0.10, label=f"sigma {sg} favourable")
print("\n-- unfavourable: WE fail is handled outside (rank = last). delta -0.001 (our model is the more public-fitted one)")
sim(0.001, delta=-0.001, label="sigma 0.001, delta -0.001")
