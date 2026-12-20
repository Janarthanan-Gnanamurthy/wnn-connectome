"""LOSS E4 eval: CV-ridge (5 folds of R) of y ~ [1,p0,p1,cls onehot] (+ slow causal summaries), score on H."""
import os, json
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
Z = np.load(os.path.join(OUT, "e4_grams.npz"))
GR, gR, sR, AH, bH, sH = Z["GR"], Z["gR"], Z["sR"], Z["AH"], Z["bH"], Z["sH"]
Dm = GR.shape[-1]
import random
H = sorted(random.Random(42).sample(range(1873), 256)); keep = np.array([h != 1652 for h in H])


def ridge(G, g, lam, F):
    Gf = G[np.ix_(F, F)]; gf = g[F]
    W = Gf[0, 0]; mu = Gf[0, 1:] / W; var = np.maximum(np.diag(Gf)[1:] / W - mu ** 2, 1e-12)
    Pn = np.zeros(len(F)); Pn[1:] = lam * W * var
    Pn[1:3] = 0.0 if len(F) > 7 else Pn[1:3]  # do not shrink the model's own predictions
    b = np.zeros(Dm); b[F] = np.linalg.lstsq(Gf + np.diag(Pn), gf, rcond=None)[0]
    return b


def wp6(W, Sy, Sp, Syy, Spp, Syp):
    return (Syp - Sy * Sp / W) / np.sqrt((Syy - Sy * Sy / W) * (Spp - Sp * Sp / W))


def pooled_wp(G, g, s, betas):
    return np.mean([wp6(G[t][0, 0], g[t][0], (G[t] @ betas[t])[0], s[t], betas[t] @ G[t] @ betas[t], g[t] @ betas[t]) for t in range(2)])


def seqmo(betas):
    out = np.zeros((256, 2, 6))
    for t in range(2):
        Av = AH[:, t] @ betas[t]
        out[:, t] = np.column_stack([AH[:, t, 0, 0], bH[:, t, 0], Av[:, 0], sH[:, t], Av @ betas[t], bH[:, t] @ betas[t]])
    return out


def wpm(mo):
    return wp6(*[mo[..., j] for j in range(6)]).mean(-1)


rng = np.random.default_rng(0); C = rng.multinomial(256, np.full(256, 1 / 256), size=2000).astype(float)
base = np.zeros((2, Dm)); base[0, 1] = 1; base[1, 2] = 1
mo_p = seqmo(base)
print("ckbest H WP (raw p) %.5f" % wpm(mo_p.sum(0)))
FS = {"base[1,p,oh]": list(range(7)), "base+slowEMA": list(range(7)) + list(range(7, 7 + 224)),
      "base+cummean": list(range(7)) + list(range(7 + 224, 7 + 336)), "base+rates+absdev": list(range(7)) + list(range(7 + 336, Dm)),
      "all": list(range(Dm))}
LAMS = [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100]
res = {}
for nm, F in FS.items():
    cv = []
    for lam in LAMS:
        Gs = GR.sum(0); gs = gR.sum(0); m = []
        tot = 0
        for k in range(5):
            Gt = Gs - GR[k]; gt = gs - gR[k]
            be = np.stack([ridge(Gt[t], gt[t], lam, F) for t in range(2)])
            tot += pooled_wp(GR[k], gR[k], sR[k], be)
        cv.append(tot / 5)
    lam = LAMS[int(np.argmax(cv))]
    be = np.stack([ridge(GR.sum(0)[t], gR.sum(0)[t], lam, F) for t in range(2)])
    mo = seqmo(be)
    d = wpm((C @ mo.reshape(256, -1)).reshape(-1, 2, 6)) - wpm((C @ mo_p.reshape(256, -1)).reshape(-1, 2, 6))
    res[nm] = dict(lam=lam, cv=cv, H=wpm(mo.sum(0)), d=wpm(mo.sum(0)) - wpm(mo_p.sum(0)), lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5),
                   d_no1652=wpm(mo[keep].sum(0)) - wpm(mo_p[keep].sum(0)))
    print("%-18s lam=%g cvWP=%.5f H=%.5f d=%+.5f [%+.4f,%+.4f] no1652 %+.5f" % (nm, lam, max(cv), res[nm]["H"], res[nm]["d"], res[nm]["lo"], res[nm]["hi"], res[nm]["d_no1652"]))
json.dump(res, open(os.path.join(OUT, "e4_results.json"), "w"), indent=1, default=float)
