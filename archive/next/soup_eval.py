"""Inference only: weight soups (uniform average of EMA weights) of a fine-tune run's epoch checkpoints, scored on H.

  python soup_eval.py runs/ftD256_H_<ts> 3 2,3 2,3,4 3,4,5 2,3,4,5,6
Each argument after the run dir is one soup (comma list of epochs). Prints official WP on H and the paired bootstrap
against the first soup. With --save E1,E2,..: also writes the soup as a toolkit checkpoint runs/<run>/checkpoints/soup_<E>.pt
(the first epoch's checkpoint with model + EMA weights replaced by the soup) so export_ckpt.py can package it.
"""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402


def soup_state(run: Path, epochs):
    sds = []
    for e in epochs:
        m, _, _ = NL.load_checkpoint(run / "checkpoints" / f"epoch{e:03d}.pt", weights="ema", device="cpu")
        sds.append({k: v.detach().float().clone() for k, v in m.state_dict().items()})
    out = {}
    for k in sds[0]:
        if sds[0][k].is_floating_point():
            out[k] = sum(sd[k] for sd in sds) / len(sds)
        else:
            out[k] = sds[0][k]
    return out


def main():
    args = sys.argv[1:]
    save = None
    if "--save" in args:
        i = args.index("--save")
        save = [int(x) for x in args[i + 1].split(",")]
        del args[i:i + 2]
    run = Path(args[0])
    if not run.is_absolute():
        run = HERE / run
    soups = [[int(x) for x in s.split(",")] for s in args[1:]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = NL.heldout_groups()
    reader = NL.SeqReader()
    base, _, _ = NL.load_checkpoint(run / "checkpoints" / f"epoch{soups[0][0]:03d}.pt", weights="ema", device=dev)
    moms, Y, M = [], None, None
    for s in soups:
        model = copy.deepcopy(base)
        model.load_state_dict({k: v.to(dev) for k, v in soup_state(run, s).items()})
        P, Yp, Mp = NL.predict_groups(model, reader, H, batch=32, device=dev)
        if Y is None:
            Y, M = Yp, Mp
        r = NL.wp_official(Y, P, M)
        moms.append(NL.seq_moments(Y, P, M))
        b = NL.paired_bootstrap(moms[-1], moms[0])
        print(f"soup {','.join(map(str, s)):>12s}: H WP {r['wp']:.5f}  vs first {b['delta']:+.5f} "
              f"CI [{b['ci95'][0]:+.4f}, {b['ci95'][1]:+.4f}]", flush=True)
    if save:
        ck = torch.load(run / "checkpoints" / f"epoch{save[0]:03d}.pt", map_location="cpu", weights_only=False)
        sd = soup_state(run, save)
        out = run / "checkpoints" / f"soup_{'_'.join(map(str, save))}.pt"
        ck2 = copy.copy(ck)
        for key in ("model", "model_state_dict", "state_dict"):
            if key in ck2 and isinstance(ck2[key], dict):
                ck2[key] = {k: sd[k].clone() for k in ck2[key]}
        if "ema" in ck2 and isinstance(ck2["ema"], dict) and "shadow" in ck2["ema"]:
            names = [k for k in sd]
            sh = ck2["ema"]["shadow"]
            if isinstance(sh, list) and len(sh) == len([v for v in sd.values() if v.is_floating_point()]):
                ck2["ema"] = dict(ck2["ema"], shadow=[sd[k].clone() for k in names if sd[k].is_floating_point()])
        torch.save(ck2, out)
        print("saved", out, "keys", list(ck2.keys()))


if __name__ == "__main__":
    main()
