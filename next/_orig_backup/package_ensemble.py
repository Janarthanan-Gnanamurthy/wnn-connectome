"""Package K checkpoints (stream input, 2 layers, hidden % 64 == 0) into ONE C-engine solution whose prediction is
the member average (ORT fallback = member 0). Use --fp16 for K >= 2 (speed report: fp32 K=2 spills L2).
Optionally scores the package row-by-row on a few H sequences and compares with the average of the members'
torch predictions.

  python package_ensemble.py --ckpts runs/a/checkpoints/epoch006.pt runs/b/checkpoints/epoch006.pt --fp16
Writes runs/ensemble_<name>_<timestamp>/candidate_c(.zip). Inference only; does not submit anything.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
from ft_valid import ALIASES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"])
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--name", default="ens")
    ap.add_argument("--check-groups", type=int, default=1, help="H sequences to verify (0 = skip)")
    a = ap.parse_args()
    run = NL.RunDir(f"ensemble_{a.name}")
    models, Ws = [], []
    for c in a.ckpts:
        m, _, meta = NL.load_checkpoint(Path(ALIASES.get(c, c)), weights=a.weights)
        run.log(f"member {c}: md5 {meta['md5']} weights {meta['weights_used']} arch {meta['arch']}")
        models.append(m)
        Ws.append(NL.engine_weights_from_model(m))
    info = NL.package_c_engine_from_weights(Ws, run.path / "candidate_c", fp16=a.fp16)
    run.log(f"package {info}")
    if a.check_groups:
        reader = NL.SeqReader()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gs = NL.heldout_groups()[: a.check_groups]
        Pm = np.mean([NL.predict_groups(m.to(dev), reader, gs, batch=len(gs), device=dev, want_targets=False)[0]
                      for m in models], 0)
        for i, g in enumerate(gs):
            X, _, _ = reader.read("valid", g)
            Pc, eng = NL.run_solution_dir(run.path / "candidate_c", X, seq_ix=g)
            d = float(np.abs(Pc[NL.WARMUP:] - np.clip(Pm[i, NL.WARMUP:], -2, 2)).max())
            info.setdefault("check", []).append(dict(group=g, engine=eng, max_abs_vs_torch_mean=d))
            run.log(f"group {g}: engine {eng} max|C ensemble - torch member mean| = {d:.2e}")
    run.save_json("package_info.json", info)


if __name__ == "__main__":
    main()
