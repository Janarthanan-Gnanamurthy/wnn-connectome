"""Blend-partner screen (2026-11-12): LB-best fine-tune (ftDBT_L3H320_H e2) blended 50/50 with each candidate's H e2
predictions; total / non-fine / coarse WP and the paired delta vs the LB-best alone, 1,000-draw sequence bootstrap.
The reference partner is HS2 (the 0.66551 public pair: H all +0.0014 / non-fine +0.0007). CPU only, laptop."""
import glob
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402


def latest(pat):
    c = sorted(glob.glob(str(NEXT / "runs" / f"{pat}_2*")))
    return Path(c[-1]) if c else None


ref = latest("ftDBT_L3H320_H")
cands = [("HS2 (current pair)", latest("ftDHS_HS2_H")), ("M1 metric-exact", latest("ftDMET_M1_H")),
         ("P75 routed truth", latest("ftDPT_P75_H")), ("P75 lr5e-5", latest("ftDPT_P75_lr5e5_H")),
         ("P75 lr3e-5", latest("ftDPT_P75_lr3e5_H"))]
G = np.load(ref / "oof/groups.npy")
cls = np.load(NEXT / "folds/valid_unit_class.npy")[G]
rd = NL.SeqReader()
Y, S = [], []
for g in G:
    _, y, s = rd.read("valid", int(g))
    Y.append(np.clip(y, -2, 2)); S.append(s)
Y = np.stack(Y).astype(np.float64); S = np.stack(S)


def moments(P):
    P = np.clip(P.astype(np.float64), -2, 2)
    out = np.zeros((len(G), 2, 6))
    for i in range(len(G)):
        y, p = Y[i][S[i]], P[i][S[i]]
        w = np.abs(y)
        for j in range(2):
            out[i, j] = [w[:, j].sum(), (w[:, j] * y[:, j]).sum(), (w[:, j] * p[:, j]).sum(), (w[:, j] * y[:, j] ** 2).sum(),
                         (w[:, j] * p[:, j] ** 2).sum(), (w[:, j] * y[:, j] * p[:, j]).sum()]
    return out


def wp(mo):
    r = []
    for j in range(2):
        w, wy, wp_, wyy, wpp, wyp = mo[:, j, :].sum(0)
        my, mp = wy / w, wp_ / w
        r.append((wyp / w - my * mp) / np.sqrt((wyy / w - my ** 2) * (wpp / w - mp ** 2)))
    return float(np.mean(r))


PA = np.load(ref / "oof/ema_epoch02_pred.npy")
mA = moments(PA)
rng = np.random.default_rng(0)
SC = [("all", np.ones(len(G), bool)), ("non-fine", cls != 0), ("coarse", cls == 3)]
print(f"LB-best ft e2 alone: " + "  ".join(f"{n} {wp(mA[s]):.5f}" for n, s in SC))
for name, d in cands:
    if d is None or not (d / "oof/ema_epoch02_pred.npy").exists():
        print(f"{name:20s} missing"); continue
    assert (np.load(d / "oof/groups.npy") == G).all(), d
    PB = np.load(d / "oof/ema_epoch02_pred.npy")
    mB = moments(0.5 * PA.astype(np.float64) + 0.5 * PB.astype(np.float64))
    eA = (np.clip(PA, -2, 2) - Y)[S]; eB = (np.clip(PB, -2, 2) - Y)[S]
    ecorr = np.mean([np.corrcoef(eA[:, j], eB[:, j])[0, 1] for j in range(2)])
    line = f"{name:20s} err-corr {ecorr:.4f} |"
    for n, s in SC:
        idx = np.flatnonzero(s)
        d0 = wp(mB[idx]) - wp(mA[idx])
        bs = []
        for _ in range(1000):
            b = idx[rng.integers(0, len(idx), len(idx))]
            bs.append(wp(mB[b]) - wp(mA[b]))
        bs = np.array(bs)
        line += f" {n} {d0:+.4f} [{np.quantile(bs, 0.025):+.4f},{np.quantile(bs, 0.975):+.4f}] P>0 {np.mean(bs > 0):.2f} |"
    print(line, flush=True)
