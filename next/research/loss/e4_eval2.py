import numpy as np, sys
sys.argv=["x"]
src = open("e4_eval.py").read().split("LAMS = [")[0]
exec(src)
for nm in ["base+slowEMA", "base+cummean", "base+rates+absdev", "all"]:
    F = FS[nm]
    row = []
    for lam in [0.01, 0.1, 1, 10]:
        be = np.stack([ridge(GR.sum(0)[t], gR.sum(0)[t], lam, F) for t in range(2)])
        mo = seqmo(be); row.append("lam%g:%+.5f(no1652 %+.5f)" % (lam, wpm(mo.sum(0)) - wpm(mo_p.sum(0)), wpm(mo[keep].sum(0)) - wpm(mo_p[keep].sum(0))))
    print(nm, " ".join(row))
