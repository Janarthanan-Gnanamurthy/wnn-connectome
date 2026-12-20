"""Fit the i1 move-only correction on all of H and write a corrected copy of the LB-best zip (inference-only change).
x  = cumulative i1 mid move, scaled by i1's EMA|d mid| (span 1024, adjust=False, +1e-6), since i0's mid last changed
f  = tanh(x / (3 sd)); correction d = C (f - FM); t0 += d, t1 -= d; clip +-2.  C = 0.5 x the full-H least-squares slope."""
import io, json, random, re, shutil, sys, zipfile, hashlib
from pathlib import Path
import numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
NEXT = Path(__file__).resolve().parent; R = NEXT / "runs"; OUT = R / "i1_probe_20261111"
SRC_ZIP = NEXT / "ready_zips" / "solc_BT_L3H320_ft2_e3i8.zip"
DST_ZIP = NEXT / "ready_zips" / "solc_BT_L3H320_ft2_e3i8_i1x.zip"
z = np.load(OUT / "x_feats.npz"); F, Pp, Yy, Sq, Cl = z["F"], z["P"], z["Y"], z["S"], z["C"]
W = np.abs(Yy); Rr = Yy - Pp; NF = Cl != 0; half = Sq % 2 == 0
xs = F[:, 0]
sd = float(np.sqrt(np.average(xs ** 2, weights=W.mean(1))))
f = np.tanh(xs / (3 * sd))
def fit(sel):
    r = (Rr[sel, 0] - Rr[sel, 1]) / 2; w = (W[sel, 0] + W[sel, 1]) / 2 + 1e-3
    fm = (w * f[sel]).sum() / w.sum(); rm = (w * r).sum() / w.sum()
    return float((w * (f[sel] - fm) * (r - rm)).sum() / (w * (f[sel] - fm) ** 2).sum()), float(fm)
b, fm = fit(np.ones(len(f), bool)); C = 0.5 * b
bh1, _ = fit(half); bh2, _ = fit(~half)
def wcorr(a, bb, w):
    am, bm = (w * a).sum() / w.sum(), (w * bb).sum() / w.sum()
    return (w * (a - am) * (bb - bm)).sum() / np.sqrt((w * (a - am) ** 2).sum() * (w * (bb - bm) ** 2).sum())
def wp(q, sel=None):
    sel = np.ones(len(Yy), bool) if sel is None else sel
    return float(np.mean([wcorr(q[sel, k], Yy[sel, k], W[sel, k]) for k in (0, 1)]))
d = C * (f - fm); q = np.clip(Pp + np.stack([d, -d], 1), -2, 2)
H = sorted(random.Random(42).sample(range(1873), 256))
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
unch = np.array([not cat[g]["chained"] for g in H])[Sq]
# cross-fitted (half -> other half) version, for the unchained split
qx = Pp.copy()
for tr, te in ((half, ~half), (~half, half)):
    bt, fmt = fit(tr); dd = 0.5 * bt * (f[te] - fmt); qx[te, 0] += dd; qx[te, 1] -= dd
qx = np.clip(qx, -2, 2)
print(f"sd {sd!r}  slope full-H {b:+.6f} (halves {bh1:+.6f} / {bh2:+.6f})  FM {fm!r}  C = 0.5*slope = {C!r}")
print(f"|d| max {np.abs(d).max():.4f}, mean {np.abs(d).mean():.5f}")
print(f"in-sample (full-H fit): all {wp(q) - wp(Pp):+.5f} NF {wp(q, NF) - wp(Pp, NF):+.5f}")
print(f"cross-fit: all {wp(qx) - wp(Pp):+.5f} NF {wp(qx, NF) - wp(Pp, NF):+.5f} | unchained seqs ({len(set(Sq[unch]))}) "
      f"{wp(qx, unch) - wp(Pp, unch):+.5f} | chained {wp(qx, ~unch) - wp(Pp, ~unch):+.5f}")

# ---- patch solution.py ----------------------------------------------------------------------------------------
src = zipfile.ZipFile(SRC_ZIP); sol = src.read("solution.py").decode("utf-8")
consts = (f"# ---- i1 correction (2026-11-11, i1_fit_build.py): move-only linear term on the second instrument ----------\n"
          f"I1_ALPHA = 2.0 / 1025.0          # EMA span 1024 of |d mid i1| (pandas ewm adjust=False)\n"
          f"I1_SD3 = {3 * sd!r}\n"
          f"I1_C = {C!r}\n"
          f"I1_FM = {fm!r}\n"
          f"I1_ON = os.environ.get('SOLUTION_I1', '1') != '0'\n")
anchor = "SELFTEST_TOL = 1e-3\n"
assert sol.count(anchor) == 1
sol = sol.replace(anchor, consts + anchor)
sol = sol.replace("from math import erf\n", "from math import erf, tanh, isfinite\n")
helper = '''
    def _i1(self, x, reset):
        """Update the i1 state on EVERY row (warm-up included); return the move correction d (t0 += d, t1 -= d)."""
        m0 = (x.item(0) + x.item(11)) / 2
        m1 = (x.item(52) + x.item(63)) / 2
        if reset:
            self.i1_m0, self.i1_m1, self.i1_s, self.i1_x = m0, m1, 0.0, 0.0
            return 0.0
        dm0 = m0 - self.i1_m0; dm1 = m1 - self.i1_m1
        self.i1_m0, self.i1_m1 = m0, m1
        self.i1_s = (1.0 - I1_ALPHA) * self.i1_s + I1_ALPHA * abs(dm1)
        if dm0 != 0.0:
            self.i1_x = 0.0
        else:
            self.i1_x += dm1 / (self.i1_s + 1e-6)
        if not (isfinite(self.i1_x) and isfinite(self.i1_s)):
            self.i1_m0, self.i1_m1, self.i1_s, self.i1_x = m0, m1, 0.0, 0.0
            return 0.0
        return I1_C * (tanh(self.i1_x / I1_SD3) - I1_FM)

    def predict(self, dp):'''
old_pred = '''
    def predict(self, dp):'''
assert sol.count(old_pred) == 1
sol = sol.replace(old_pred, helper)
old_c = '''        self._step(self._h, self._xp, self._op, reset)
        if not dp.need_prediction:
            return None
        return self.cout[:2].copy()                    # always a fresh float32 array of shape (2,)'''
new_c = '''        self._step(self._h, self._xp, self._op, reset)
        d = self._i1(self.xbuf, reset)
        if not dp.need_prediction:
            return None
        p = self.cout[:2].copy()                       # always a fresh float32 array of shape (2,)
        if I1_ON and d != 0.0:
            p[0] = min(2.0, max(-2.0, p[0] + d))
            p[1] = min(2.0, max(-2.0, p[1] - d))
        return p'''
assert sol.count(old_c) == 1; sol = sol.replace(old_c, new_c)
old_o = '''        o = self.ort.step(dp.state, reset)
        if not dp.need_prediction:
            return None'''
new_o = '''        o = self.ort.step(dp.state, reset)
        d = self._i1(np.asarray(dp.state, np.float32), 1 if reset else 0)
        if not dp.need_prediction:
            return None'''
assert sol.count(old_o) == 1; sol = sol.replace(old_o, new_o)
old_o2 = '''        if ENGINE_SIGNATURE and dp.step_in_seq % 64 == 0:'''
new_o2 = '''        if I1_ON and d != 0.0:
            p = p.copy()
            p[0] = min(2.0, max(-2.0, p[0] + d))
            p[1] = min(2.0, max(-2.0, p[1] - d))
        if ENGINE_SIGNATURE and dp.step_in_seq % 64 == 0:'''
assert sol.count(old_o2) == 1; sol = sol.replace(old_o2, new_o2)
compile(sol, "solution.py", "exec")
with zipfile.ZipFile(DST_ZIP, "w", zipfile.ZIP_DEFLATED) as dst:
    for info in src.infolist():
        data = sol.encode("utf-8") if info.filename == "solution.py" else src.read(info.filename)
        if info.filename == "BUILD_INFO.txt":
            data += (f"\ni1 correction added 2026-11-11 by i1_fit_build.py: sd={sd!r} C={C!r} FM={fm!r} "
                     f"(env SOLUTION_I1=0 disables)\n").encode()
        dst.writestr(info, data)
print("wrote", DST_ZIP, hashlib.md5(DST_ZIP.read_bytes()).hexdigest())
