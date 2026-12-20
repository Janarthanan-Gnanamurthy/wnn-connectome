"""LOSS E2d: shared readout trained on ALL rows with |y| weights times a per-class factor f_c that matches the
metric's class mix (f_c = scored-weight share / all-row-weight share, estimated on R). Compare W1, PI, classmix, W2."""
import numpy as np, sys, os
sys.argv = ["x"]
exec(open("e2c_eval.py").read().split("MIX = {")[0])   # reuse loaders/helpers (no fitting)
cnt = Z["cnt"]; k = SCH.index("abs")
for lam in [0.1, 1.0]:
    out = {}
    for nm in ["W1", "classmix", "PI", "PI_classmix", "W2"]:
        betas = np.zeros((4, 2, D))
        for t in range(2):
            sc = cnt[:, t, 2 * k]; al = cnt[:, t, 2 * k] + cnt[:, t, 2 * k + 1]
            f = (sc / sc.sum()) / (al / al.sum())
            if nm == "W1":
                Gs = (G[:, t, 2 * k] + G[:, t, 2 * k + 1]).sum(0); gs = (g[:, t, 2 * k] + g[:, t, 2 * k + 1]).sum(0)
            elif nm == "classmix":
                Gs = np.einsum("c,cij->ij", f, G[:, t, 2 * k] + G[:, t, 2 * k + 1]); gs = np.einsum("c,ci->i", f, g[:, t, 2 * k] + g[:, t, 2 * k + 1])
            elif nm == "PI":
                Gs = G[:, t, 2 * NS].sum(0); gs = g[:, t, 2 * NS].sum(0)
            elif nm == "PI_classmix":
                pc = cnt[:, t, 2 * NS]; f2 = (sc / sc.sum()) / (pc / pc.sum())
                Gs = np.einsum("c,cij->ij", f2, G[:, t, 2 * NS]); gs = np.einsum("c,ci->i", f2, g[:, t, 2 * NS])
            else:
                Gs = G[:, t, 2 * k].sum(0); gs = g[:, t, 2 * k].sum(0)
            betas[:, t] = ridge(Gs, gs, lam)
        out[nm] = moments(betas)
        if lam == 0.1 and nm == "W1":
            print("class factors f_c (t0):", np.round(f, 3))
    for nm, mo in out.items():
        bb = boot(mo, out["W1"]); bo = boot(mo, m_orig)
        print("lam %g %-12s H=%.5f vs W1 d=%+.5f [%+.4f,%+.4f] no1652 %+.5f | vs orig %+.5f (no1652 %+.5f) cls=%s" % (lam, nm, wp(mo.sum(0))[0], bb["d"], bb["lo"], bb["hi"], bb["d_no1652"], bo["d"], bo["d_no1652"], np.round(classwise(mo), 4)))
