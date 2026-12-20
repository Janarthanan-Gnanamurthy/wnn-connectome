"""Re-score a trained Lattice Latch with other decision weights gamma (w(v) = |v|^gamma + floor), no training.
gamma is not learned: it sets how far toward big levels (peaks) the latch commits. For each gamma: the staircase on H
(EMA weights, output_mode 'stair'), official WP + look stats, saved as <run>/oof/stair_g<gamma>_epochXX_pred.npy.

    ../venv/Scripts/python.exe -B latch_gamma.py --ckpt runs/<run>/checkpoints/epoch003.pt [--gammas 1 2 3]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL      # noqa: E402
import latch as LT        # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--gammas", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    ck = Path(a.ckpt).resolve()
    run = ck.parent.parent
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    m, raw, meta = LT.load_latch_checkpoint(ck, weights="ema")
    ep = int(raw.get("epoch") or 0)
    m.to(device).eval()
    m.output_mode = "stair"
    H = NL.heldout_groups()
    reader = NL.SeqReader()
    cls = NL.valid_classes()[np.asarray(H)]
    mk = LT.markers_for(reader, H)
    out = []
    for g in a.gammas:
        t0 = time.time()
        m.set_latch_cfg(gamma=g)
        P, Y, M = NL.predict_groups(m, reader, H, batch=a.batch, chunk=1000, device=device)
        res = NL.wp_official(Y, P, M)
        look = LT.look_stats(P, Y, cls, mk)
        f = NL.assert_safe_output(run / "oof" / f"stair_g{g:g}_epoch{ep:02d}_pred.npy")
        np.save(f, P)
        s = look["all"]
        rec = dict(gamma=g, epoch=ep, wp=res["wp"], t0=res["t0"], t1=res["t1"], look=look, file=str(f),
                   seconds=round(time.time() - t0, 1))
        out.append(rec)
        print(f"{run.name} e{ep} gamma {g:g}: staircase WP {res['wp']:.4f} | flat {100 * s['flat']:.1f}% "
              f"jumps/1k {s['jumps_per_1k']:.1f} off-marker {s['offmarker_jumps_per_1k']:.1f} | peak exact "
              f"{s['peak_exact']:.3f} small exact {s['small_exact']:.3f} ({rec['seconds']:.0f}s)", flush=True)
    jf = NL.assert_safe_output(run / f"gamma_epoch{ep:02d}.json")
    jf.write_text(json.dumps(dict(ckpt=str(ck), md5=meta["md5"], results=out), indent=1, default=float))


if __name__ == "__main__":
    main()
