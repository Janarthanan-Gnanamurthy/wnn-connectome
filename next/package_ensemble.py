"""Package K checkpoints into ONE C-engine solution whose prediction is the weighted member average.

--engine engine2 (default): next/engine2/ -- members may mix input variants (stream | raw_std | multiscale), block
          types (highway | plain), norms, depth and hidden sizes; the shared feature bank is computed once per row.
          ORT fallback = the first --fallback-members members (default 1 = member 0: put the cheapest strong member
          first). Calibration (cal_alpha/beta stored in the checkpoint, e.g. epoch5) is applied by default.
--engine legacy: the platform-verified engine_pkg/ (stream / highway / 2 layers / same hidden only; equal weights;
          ORT fallback = member 0; calibration NOT applied, exactly as before).
Use --fp16 for K >= 2 (fp32 K=2 spills L2). Optionally scores the package row-by-row on a few H sequences and
compares it with the weighted average of the members' torch predictions (fp32, exact deployed features).

  python package_ensemble.py --ckpts epoch5 runs/m1/checkpoints/epoch005.pt runs/ms/checkpoints/epoch005.pt --fp16
  python package_ensemble.py --ckpts a.pt b.pt --fp16 --member-weights 0.5,0.25,0.25 --engine engine2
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
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"], help="EMA shadow or raw weights")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--name", default="ens")
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--engine", default="engine2", choices=["engine2", "legacy"])
    ap.add_argument("--member-weights", default=None, help="engine2: comma-separated output weights (default 1/K)")
    ap.add_argument("--calib", default="auto", choices=["auto", "ckpt", "none"],
                    help="auto = ckpt for engine2, none for legacy (legacy behaviour)")
    ap.add_argument("--fallback-members", type=int, default=1, help="engine2: members in the ORT fallback graph")
    ap.add_argument("--probe", type=int, default=0, help="engine2: zero-weight copies of member 0 (timing probes)")
    ap.add_argument("--check-groups", type=int, default=1, help="H sequences to verify (0 = skip)")
    a = ap.parse_args()
    calib = a.calib if a.calib != "auto" else ("ckpt" if a.engine == "engine2" else "none")
    run = NL.RunDir(f"ensemble_{a.name}", a.runs_root)
    models, cals, members, Ws = [], [], [], []
    for c in a.ckpts:
        m, _, meta = NL.load_checkpoint(Path(ALIASES.get(c, c)), weights=a.weights)
        al, be = (meta["cal_alpha"], meta["cal_beta"]) if calib == "ckpt" else ([1.0, 1.0], [0.0, 0.0])
        run.log(f"member {c}: md5 {meta['md5']} weights {meta['weights_used']} arch {meta['arch']} cal {al} {be}")
        models.append(m)
        cals.append((np.asarray(al, np.float32), np.asarray(be, np.float32)))
        if a.engine == "engine2":
            members.append(NL.engine2_member(m, al, be, desc=Path(ALIASES.get(c, c)).name))
        else:
            Ws.append(NL.engine_weights_from_model(m))
    K = len(models)
    wts = [float(x) for x in a.member_weights.split(",")] if a.member_weights else [1.0 / K] * K
    if len(wts) != K:
        raise SystemExit("--member-weights needs one value per checkpoint")
    if a.engine == "engine2":
        info = NL.package_engine2(members, run.path / "candidate_c", fp16=a.fp16, weights=wts,
                                  fallback=a.fallback_members, probe=a.probe, log=run.log)
        info = {k: v for k, v in info.items() if k != "cfgs"}
    else:
        if a.member_weights or a.probe or a.fallback_members != 1:
            raise SystemExit("--member-weights/--probe/--fallback-members need --engine engine2")
        info = NL.package_c_engine_from_weights(Ws, run.path / "candidate_c", fp16=a.fp16)
    info["calibration"] = calib
    run.log(f"package {info}")
    if a.check_groups:
        reader = NL.SeqReader()
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gs = NL.heldout_groups()[: a.check_groups]
        Pm = 0.0
        for m, (al, be), w in zip(models, cals, wts):
            P = NL.predict_groups(m.to(dev), reader, gs, batch=len(gs), device=dev, want_targets=False)[0]
            Pm = Pm + w * np.clip(P * al + be, -2, 2)
            m.cpu()
        for i, g in enumerate(gs):
            X, _, _ = reader.read("valid", g)
            Pc, eng = NL.run_solution_dir(run.path / "candidate_c", X, seq_ix=g)
            d = float(np.abs(Pc[NL.WARMUP:] - np.clip(Pm[i, NL.WARMUP:], -2, 2)).max())
            info.setdefault("check", []).append(dict(group=g, engine=eng, max_abs_vs_torch_weighted_mean=d))
            run.log(f"group {g}: engine {eng} max|C ensemble - torch weighted member mean| = {d:.2e}")
    run.save_json("package_info.json", info)


if __name__ == "__main__":
    main()
