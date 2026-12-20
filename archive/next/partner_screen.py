"""Blend-partner screen (CPU, inference outputs only): every fine-tuned run with saved H predictions is blended with
the LB-best (ftDBT_L3H320 ft e2) at fixed weights, scored on the 256 held-out sequences against the LB-best alone.
Headline = NON-FINE delta (the yardstick whose sign has matched the LB every time) + paired-bootstrap P>0.
Calibration point: HS2 (ftDHS_HS2 e2) = the pair that scored LB 0.66551 (+0.00046).
Epoch rule: e2 when present (the LB-best recipe), else the last saved epoch -> no per-candidate epoch picking on H.
usage: python partner_screen.py [--w 0.5,0.75] [--top 25]"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402

REF = HERE / "runs" / "ftDBT_L3H320_H_20261108_012924"


def preds(run: Path, H, ep=2):
    oof = run / "oof"
    groups = list(np.load(oof / "groups.npy"))
    if not set(H) <= set(groups):
        return None, None
    f = oof / f"ema_epoch{ep:02d}_pred.npy"
    if not f.exists():
        fs = sorted(oof.glob("ema_epoch*_pred.npy"))
        if not fs:
            return None, None
        f = fs[-1]
    P = np.load(f, mmap_mode="r")
    return np.asarray(P[[groups.index(g) for g in H]], np.float32), f.name[9:11]


def arch(run: Path) -> str:
    import ast
    import re
    try:
        m = re.search(r"\{[^{}]*'hidden_dim'[^{}]*\}", (run / "log.txt").read_text(errors="replace"))
        a = ast.literal_eval(m.group(0))
    except Exception:  # noqa: BLE001
        return "?"
    s = f"{a.get('n_layers', '?')}x{a.get('hidden_dim', '?')}"
    if a.get("slow_hidden"):
        s += f"+{a.get('slow_layers', '?')}x{a['slow_hidden']}s"
    if a.get("block", "highway") != "highway":
        s += f" {a['block']}"
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", default="0.5,0.75", help="LB-best weights to try (fixed grid, reported side by side)")
    ap.add_argument("--top", type=int, default=30)
    a = ap.parse_args()
    ws = [float(x) for x in a.w.split(",")]
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
    M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
    cls = np.load(HERE / "folds" / "valid_unit_class.npy")[H]
    nf = cls != 0
    P0, _ = preds(REF, H)
    m0 = NL.seq_moments(Y, P0, M)
    wp = lambda m, s=slice(None): NL.wp_from_moments(m[s].sum(0))[0]  # noqa: E731
    print(f"LB-best ft e2 on H: all {wp(m0):.5f} non-fine {wp(m0, nf):.5f} ({nf.sum()} seqs)\n", flush=True)
    rows = []
    for run in sorted(HERE.glob("runs/ft*_H_*")):
        if run.resolve() == REF.resolve() or "ABORTED" in run.name or not (run / "oof" / "groups.npy").exists():
            continue
        P1, ep = preds(run, H)
        if P1 is None:
            continue
        m1 = NL.seq_moments(Y, P1, M)
        r = dict(run=run.name, arch=arch(run), ep=ep, alone_all=wp(m1) - wp(m0), alone_nf=wp(m1, nf) - wp(m0, nf))
        for w in ws:
            mb = NL.seq_moments(Y, w * P0 + (1 - w) * P1, M)
            b = NL.paired_bootstrap(mb[nf], m0[nf], 1000)
            r[w] = (wp(mb) - wp(m0), b["delta"], b["p_gt0"], NL.paired_bootstrap(mb, m0, 1000)["p_gt0"])
        rows.append(r)
        print(f"  scored {run.name}", file=sys.stderr, flush=True)
    rows.sort(key=lambda r: -max(r[w][1] for w in ws))
    hdr = " | ".join(f"w={w:.2f}: all  nonfine P>0" for w in ws)
    print(f"{'run':44s} {'arch':10s} ep  alone all/nf      | {hdr}")
    for r in rows[: a.top]:
        cols = " | ".join(f"{r[w][0]:+.4f} {r[w][1]:+.4f} {r[w][2]:.2f}" for w in ws)
        print(f"{r['run'][:44]:44s} {r['arch']:10s} {r['ep']}  {r['alone_all']:+.4f}/{r['alone_nf']:+.4f} | {cols}")
    out = HERE / "runs" / "partner_screen.json"
    out.write_text(json.dumps([{k if isinstance(k, str) else f"w{k}": v for k, v in r.items()} for r in rows], indent=1))
    print(f"\n{len(rows)} candidates -> {out}")


if __name__ == "__main__":
    main()
