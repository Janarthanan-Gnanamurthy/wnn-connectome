"""Score models and equal-weight ensembles on the 256 held-out valid sequences (H), inference outputs only.

  python ens_eval.py epoch5=cache/epoch5.npy ckbest=cache/ckbest.npy m1=runs/m1_h192_s2_20261026_135613[:5]

A source is either a full-valid prediction cache (1873,20000,2) or a run dir; for a run dir the EMA eval
predictions of epoch N (default: last available) are read from oof/ema_epochNN_pred.npy with oof/groups.npy.
Each ensemble is reported twice: plain mean of raw outputs, and mean after dividing every member by its
weighted std on H (scale-matched; the scale can be folded into the C engine's per-member output weights).
Paired bootstrap over sequences against the first source (the reference, normally epoch5 = LB 0.65662).
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nextlib as NL  # noqa: E402


def load_source(spec: str, H: list) -> np.ndarray:
    path, _, ep = spec.partition(":") if not Path(spec).exists() else (spec, "", "")
    p = Path(path)
    if not p.is_absolute():
        p = HERE / p
    if p.is_dir():
        oof = p / "oof"
        groups = list(np.load(oof / "groups.npy"))
        if ep:
            f = oof / f"ema_epoch{int(ep):02d}_pred.npy"
        else:
            f = sorted(oof.glob("ema_epoch*_pred.npy"))[-1]
        P = np.load(f, mmap_mode="r")
        idx = [groups.index(g) for g in H]
        return np.asarray(P[idx], dtype=np.float32), f.name
    P = np.load(p, mmap_mode="r")
    return np.asarray(P[H], dtype=np.float32), p.name


def main():
    specs = [a.split("=", 1) for a in sys.argv[1:]]
    if len(specs) < 2:
        raise SystemExit(__doc__)
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    names, preds = [], {}
    for name, spec in specs:
        preds[name], src = load_source(spec, H)
        names.append(name)
        print(f"{name:>10s}: {spec} ({src})")

    sel = M
    w = np.abs(np.clip(Y[sel], -2, 2))                                   # (rows,2) metric weights
    scale = {}
    for n in names:
        p = preds[n][sel]
        mu = (w * p).sum(0) / w.sum(0)
        scale[n] = np.sqrt((w * (p - mu) ** 2).sum(0) / w.sum(0)).astype(np.float32)   # per target

    mom = {n: NL.seq_moments(Y, preds[n], M) for n in names}
    ref = names[0]
    print("\nsingle models on H (official global WP):")
    for n in names:
        b = NL.paired_bootstrap(mom[n], mom[ref])
        print(f"  {n:>10s}: WP {b['wp_a']:.5f}   vs {ref} {b['delta']:+.5f} CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]  "
              f"wstd t0/t1 {scale[n][0]:.3f}/{scale[n][1]:.3f}")

    print("\nweighted correlation of predictions on scored H rows (t0 / t1):")
    for a, b in itertools.combinations(names, 2):
        pa, pb = preds[a][sel], preds[b][sel]
        r = []
        for k in range(2):
            ww = w[:, k]
            ca, cb = pa[:, k] - (ww * pa[:, k]).sum() / ww.sum(), pb[:, k] - (ww * pb[:, k]).sum() / ww.sum()
            r.append((ww * ca * cb).sum() / np.sqrt((ww * ca * ca).sum() * (ww * cb * cb).sum()))
        print(f"  {a} ~ {b}: {r[0]:.4f} / {r[1]:.4f}")

    print(f"\nequal-weight ensembles (delta vs {ref}; and vs best member of the ensemble):")
    for k in range(2, len(names) + 1):
        for combo in itertools.combinations(names, k):
            for mode in ("raw", "scaled"):
                if mode == "raw":
                    P = np.mean([preds[n] for n in combo], axis=0)
                else:
                    P = np.mean([preds[n] / scale[n] for n in combo], axis=0)
                m = NL.seq_moments(Y, P, M)
                b = NL.paired_bootstrap(m, mom[ref])
                best = max(combo, key=lambda n: NL.wp_from_moments(mom[n].sum(0))[0])
                bb = NL.paired_bootstrap(m, mom[best])
                print(f"  {'+'.join(combo):>28s} {mode:>6s}: WP {b['wp_a']:.5f}  vs {ref} {b['delta']:+.5f} "
                      f"CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]  vs best({best}) {bb['delta']:+.5f} "
                      f"CI [{bb['ci95'][0]:+.4f}, {bb['ci95'][1]:+.4f}] p>0 {bb['p_gt0']:.2f}")


if __name__ == "__main__":
    main()
