"""Export any checkpoint (trainy / trainer_resume / toolkit format) to the step ONNX (CalibratedStepModel
interface, opset 14, no torch.lerp), an ORT package and C-engine packages, then verify parity on full
20k-row valid sequences:  torch fp32  vs  ONNX step (ORT)  vs  C package(s)  vs  ORT package  vs  a prediction cache.
Every variant (stream | raw_std | multiscale, highway | plain) is supported:
  candidate_c  : legacy, platform-verified engine_pkg/ (stream / highway / 2 layers only; --engine legacy|both)
  candidate_c2 : engine2/ (all variants; --engine engine2|both). Default --engine both.

  python export_ckpt.py --ckpt epoch5 --calib ckpt                # reproduces the 0.65662 export (alpha/beta of epoch5)
  python export_ckpt.py --ckpt runs/<run>/checkpoints/epoch006.pt --weights ema
Writes runs/export_<name>_<timestamp>/ ; never touches artifacts_* / submission_* paths.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
from ft_valid import ALIASES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"])
    ap.add_argument("--calib", default="ckpt", help="ckpt (stored cal_alpha/beta, else 1/0) | none | a0,a1,b0,b1")
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--parity-groups", default="H:2", help="H:n (first n held-out groups) or comma list")
    ap.add_argument("--parity-steps", type=int, default=20000)
    ap.add_argument("--cache", default="auto", help="auto | none | path to (1873,20000,2) raw-head cache")
    ap.add_argument("--ref-solution", default=None, help="optional reference solution dir to compare against")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--no-c", action="store_true")
    ap.add_argument("--engine", default="both", choices=["both", "engine2", "legacy"],
                    help="which C package(s) to build: legacy engine_pkg (stream/highway only), engine2, or both")
    a = ap.parse_args()
    NL.seed_everything(0)
    path = Path(ALIASES.get(a.ckpt, a.ckpt))
    model, ck, meta = NL.load_checkpoint(path, weights=a.weights)
    if a.calib == "ckpt":
        alpha, beta = meta["cal_alpha"], meta["cal_beta"]
    elif a.calib == "none":
        alpha, beta = [1.0, 1.0], [0.0, 0.0]
    else:
        v = [float(x) for x in a.calib.split(",")]
        alpha, beta = v[:2], v[2:]
    run = NL.RunDir(a.name or f"export_{a.ckpt if a.ckpt in ALIASES else path.stem}", a.runs_root)
    log = run.log
    log(f"ckpt {meta['path']} md5 {meta['md5']} weights {meta['weights_used']} alpha {alpha} beta {beta}")
    onnx_path = run.file("model.onnx")
    info = NL.export_step_onnx(model, onnx_path, alpha, beta)
    log(f"ONNX: {info['nodes']} nodes, ops {info['op_counts']}")
    ms = model.input_variant == "multiscale"
    ort_zip = NL.write_ort_package(onnx_path, run.path / "candidate_ort", model.hidden_dim, model.n_layers,
                                   alphas=model.ema_alphas if ms else None)
    c_info, c2_info = None, None
    if not a.no_c and a.engine in ("both", "engine2"):
        c2_info = NL.package_engine2([NL.engine2_member(model, alpha, beta, desc=path.name)], run.path / "candidate_c2",
                                     fp16=a.fp16_pkg)
        c2_info = {k: c2_info[k] for k in ("zip", "zip_bytes", "fp16", "md5", "packager")}
        log(f"engine2 package: {c2_info['zip']} ({c2_info['zip_bytes']} bytes)")
    if not a.no_c and a.engine in ("both", "legacy") and NL.legacy_c_compatible(model):
        Wm = NL.engine_weights_from_model(model, alpha, beta)
        c_info = NL.package_c_engine_from_weights([Wm], run.path / "candidate_c", fp16=a.fp16_pkg)
        log(f"C package: {c_info['zip']} ({c_info['zip_bytes']} bytes) via {c_info['packager']}")
        # cross-check: the speed agent's ONNX-name based extractor (make_solution.py route) must give the same arrays
        try:
            ref = NL.package_c_engine([onnx_path], run.path / "candidate_c_via_make_solution", fp16=a.fp16_pkg)
            z = np.load(run.path / "candidate_c_via_make_solution" / "weights.npz")
            diffs = {k.split("/", 1)[1]: float(np.abs(z[k] - Wm[k.split("/", 1)[1]]).max()) for k in z.files}
            c_info["make_solution_route"] = dict(zip=ref["zip"], max_abs_weight_diff=max(diffs.values()),
                                                 keys_equal=sorted(diffs) == sorted(Wm))
            log(f"weights.npz vs make_solution.py route: max |diff| {max(diffs.values()):.2e} keys equal {sorted(diffs) == sorted(Wm)}")
        except Exception as e:  # noqa: BLE001
            c_info["make_solution_route_error"] = repr(e)
            log(f"make_solution.py route failed: {e!r}")
    if a.parity_groups.startswith("H:"):
        groups = NL.heldout_groups()[: int(a.parity_groups[2:])]
    else:
        groups = [int(x) for x in a.parity_groups.split(",")]
    cache = None
    if a.cache == "auto":
        key = a.ckpt if a.ckpt in ALIASES else None
        cache = NL.find_base_cache(key) if key else None
    elif a.cache != "none":
        cache = Path(a.cache)
    reader = NL.SeqReader()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    T = a.parity_steps
    al, be = np.asarray(alpha, np.float32), np.asarray(beta, np.float32)
    Pt, Y, M = NL.predict_groups(model.to(dev), reader, groups, batch=len(groups), device=dev)
    Pt_cal = np.clip(Pt * al + be, -2, 2)
    sess = NL.ort_step_session(onnx_path)
    rep = dict(export=info, ort_zip=str(ort_zip), c_package=c_info, c2_package=c2_info, groups=groups, steps=T,
               alpha=alpha, beta=beta, arch=meta["arch"], cache=str(cache) if cache else None, per_group=[])
    accs = {k: NL.U.GlobalAccumulator() for k in ("torch", "onnx", "c_pkg", "c2_pkg", "ort_pkg", "ref")}
    for i, g in enumerate(groups):
        X, _, _ = reader.read("valid", g)
        X = X[:T]
        t0 = time.time()
        Po = NL.ort_run_sequence(sess, X, model.hidden_dim, model.n_layers,
                                 feats=NL.exact_features_np(model, X) if ms else None)
        t_onnx = time.time() - t0
        r = dict(group=g, onnx_seconds=round(t_onnx, 1))
        sl = slice(NL.WARMUP, T)
        r["onnx_vs_torch"] = float(np.abs(Po[sl] - Pt_cal[i, sl]).max())
        if cache is not None:
            C = np.asarray(np.load(cache, mmap_mode="r")[g, :T])
            r["onnx_vs_cache"] = float(np.abs(Po[sl] - np.clip(C[sl] * al + be, -2, 2)).max())
            r["torch_raw_vs_cache"] = float(np.abs(Pt[i, sl] - C[sl]).max())
        if c_info:
            t0 = time.time()
            Pc, eng = NL.run_solution_dir(run.path / "candidate_c", X, seq_ix=g)
            r["c_pkg_seconds"] = round(time.time() - t0, 1)
            r["c_engine"] = eng
            r["c_pkg_vs_onnx"] = float(np.abs(Pc[sl] - Po[sl]).max())
        if c2_info:
            t0 = time.time()
            Pc2, eng2 = NL.run_solution_dir(run.path / "candidate_c2", X, seq_ix=g)
            r["c2_pkg_seconds"] = round(time.time() - t0, 1)
            r["c2_engine"] = eng2
            r["c2_pkg_vs_onnx"] = float(np.abs(Pc2[sl] - Po[sl]).max())
            r["c2_pkg_vs_torch"] = float(np.abs(Pc2[sl] - Pt_cal[i, sl]).max())
        Pr, _ = NL.run_solution_dir(run.path / "candidate_ort", X, seq_ix=g)
        r["ort_pkg_vs_onnx"] = float(np.abs(Pr[sl] - Po[sl]).max())
        if a.ref_solution:
            Pref, _ = NL.run_solution_dir(Path(a.ref_solution), X, seq_ix=g)
            r["ref_solution_vs_onnx"] = float(np.abs(Pref[sl] - Po[sl]).max())
        if T == NL.SEQ_LEN:
            accs["torch"].add(Y[i], Pt_cal[i], M[i])
            accs["onnx"].add(Y[i], np.nan_to_num(Po), M[i])
            if c_info:
                accs["c_pkg"].add(Y[i], np.nan_to_num(Pc), M[i])
            if c2_info:
                accs["c2_pkg"].add(Y[i], np.nan_to_num(Pc2), M[i])
            accs["ort_pkg"].add(Y[i], np.nan_to_num(Pr), M[i])
            if a.ref_solution:
                accs["ref"].add(Y[i], np.nan_to_num(Pref), M[i])
        log(f"group {g}: {r}")
        rep["per_group"].append(r)
    if T == NL.SEQ_LEN:
        rep["wp_on_parity_groups"] = {k: v.result()["weighted_pearson"] for k, v in accs.items() if v.blocks_seen}
        log(f"WP on parity groups: {rep['wp_on_parity_groups']}")
    worst = max(r["onnx_vs_torch"] for r in rep["per_group"])
    rep["max_onnx_vs_torch"] = worst
    tol_c = 1e-3 if a.fp16_pkg else 1e-5
    rep["pass_1e-5"] = bool(worst <= 1e-5 and all(r.get("c_pkg_vs_onnx", 0) <= tol_c and r.get("c2_pkg_vs_onnx", 0) <= tol_c
                                                   for r in rep["per_group"]))
    run.save_json("parity.json", rep)
    log(f"parity pass (<=1e-5): {rep['pass_1e-5']}  -> {run.path}")


if __name__ == "__main__":
    main()
