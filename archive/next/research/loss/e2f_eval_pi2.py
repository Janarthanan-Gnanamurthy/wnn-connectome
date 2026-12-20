"""LOSS E2f: evaluate readouts trained with |y|*pi2 (stronger causal propensity) vs W1 / PI(pi1) / W2 on H."""
import numpy as np, sys
sys.argv = ["x"]
exec(open("e2c_eval.py").read().split("MIX = {")[0])
E = np.load("e2e_grams.npz"); G2, g2 = E["G"], E["g"]
k = SCH.index("abs")
for lam in [0.1, 1.0]:
    for mode in ["shared", "perclass"]:
        out = {}
        for nm in ["W1", "PI1", "PI2", "PI2sq", "W3", "W2"]:
            betas = np.zeros((4, 2, D))
            for t in range(2):
                if nm == "W1": Gc, gc = G[:, t, 2 * k] + G[:, t, 2 * k + 1], g[:, t, 2 * k] + g[:, t, 2 * k + 1]
                elif nm == "W3": Gc, gc = G[:, t, 2 * k] + 0.1 * G[:, t, 2 * k + 1], g[:, t, 2 * k] + 0.1 * g[:, t, 2 * k + 1]
                elif nm == "W2": Gc, gc = G[:, t, 2 * k], g[:, t, 2 * k]
                elif nm == "PI1": Gc, gc = G[:, t, 2 * NS], g[:, t, 2 * NS]
                elif nm == "PI2": Gc, gc = G2[:, t, 0], g2[:, t, 0]
                else: Gc, gc = G2[:, t, 1], g2[:, t, 1]
                if mode == "shared":
                    betas[:, t] = ridge(Gc.sum(0), gc.sum(0), lam)
                else:
                    for c in range(4): betas[c, t] = ridge(Gc[c], gc[c], lam)
            out[nm] = moments(betas)
        for nm, mo in out.items():
            bb = boot(mo, out["W1"]); bo = boot(mo, m_orig)
            print("lam %g %-8s %-6s H=%.5f vs W1 d=%+.5f [%+.4f,%+.4f] no1652 %+.5f [%+.4f,%+.4f] | vs orig %+.5f (no1652 %+.5f)" % (lam, mode, nm, wp(mo.sum(0))[0], bb["d"], bb["lo"], bb["hi"], bb["d_no1652"], bb["lo2"], bb["hi2"], bo["d"], bo["d_no1652"]))
