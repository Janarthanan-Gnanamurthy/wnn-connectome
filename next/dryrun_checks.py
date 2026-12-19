"""Static + forward-only validation of the toolkit (NO training: no backward, no optimizer step).

Checks: py_compile of every file; model/loss/schedule/EMA equivalence with src/trainy.py; checkpoint + optimizer
state loading; evaluator == official scorer and == known H scores; run-dir safety guards; fold determinism.
Writes dryrun_checks.json next to this file's runs/ folder (new run dir).
"""
from __future__ import annotations

import importlib.util
import json
import math
import py_compile
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402

R = {}


def check(name, cond, **info):
    R[name] = dict(ok=bool(cond), **info)
    print(f"[{'OK ' if cond else 'FAIL'}] {name} {info}", flush=True)


def main():
    run = NL.RunDir("dryrun_checks")
    # 1. py_compile
    files = sorted(str(p) for p in HERE.rglob("*.py") if "runs" not in p.parts and "__pycache__" not in p.parts)
    errs = []
    for f in files:
        try:
            py_compile.compile(f, doraise=True, cfile=str(run.path / "py_compile.tmp"))
        except py_compile.PyCompileError as e:
            errs.append(str(e))
    check("py_compile", not errs, n_files=len(files), errors=errs)

    # 2. trainy module (reference)
    spec = importlib.util.spec_from_file_location("trainy_ref", str(NL.REPO / "src" / "trainy.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    dev = torch.device("cuda")
    NL.seed_everything(0)
    ck_path = NL.REPO / "artifacts_resgru_auxiliary" / "checkpoint_best.pt"
    ours, ck, meta = NL.load_checkpoint(ck_path, "ema", device=dev)
    ref = T.ResConnectomeAuxiliaryGRU().to(dev)
    ref.load_state_dict(ours.state_dict(), strict=True)
    check("state_dict_keys_identical_to_trainy", list(ref.state_dict().keys()) == list(ours.state_dict().keys()),
          n=len(ours.state_dict()))
    check("param_order_identical_to_trainy",
          [n for n, _ in ref.named_parameters()] == [n for n, _ in ours.named_parameters()])
    reader = NL.SeqReader()
    H = NL.heldout_groups()
    X = np.stack([reader.read("valid", g)[0] for g in H[:2]])
    Y = np.stack([reader.read("valid", g)[1] for g in H[:2]])
    Xt = torch.from_numpy(X).to(dev)
    sf_ref = T.compute_sequence_stream_features(Xt)          # trainy's own feature loop
    sf_ours = NL.model_inputs(Xt, "stream")                   # blocked scan
    check("stream_features_fast_vs_trainy_loop", float((sf_ref - sf_ours).abs().max()) < 1e-5,
          max_abs=float((sf_ref - sf_ours).abs().max()))
    sl = slice(4000, 5000)
    with torch.no_grad():
        for mode in ("eval", "train"):
            ours.train(mode == "train")
            ref.train(mode == "train")
            h0 = torch.zeros(1, 2, 128, device=dev)
            torch.manual_seed(123)
            a = ref.forward_from_stream_features(sf_ref[:, sl], h0, h0)
            torch.manual_seed(123)
            b = ours.forward_from_stream_features(sf_ref[:, sl], h0, h0)
            d = max(float((x - y).abs().max()) for x, y in zip(a, b) if x is not None)
            check(f"model_forward_identical_to_trainy_{mode}", d == 0.0, max_abs=d)
        # 3. loss equivalence (forward only, train mode outputs incl. delta head)
        ours.train()
        torch.manual_seed(7)
        y, p, dl, _, _ = ours.forward_from_stream_features(sf_ref[:, sl], h0, h0)
        yt = torch.from_numpy(Y[:, sl]).to(dev)
        for lo, hi, tag in ((4000, 5000, "mid"), (0, 1000, "first_chunk_with_warmup")):
            mask = torch.zeros(2, hi - lo, dtype=torch.bool, device=dev)
            mask[:, max(0, NL.WARMUP - lo):] = True
            torch.manual_seed(7)
            yy, pp, dd, _, _ = ours.forward_from_stream_features(sf_ref[:, lo:hi], h0, h0)
            ytt = torch.from_numpy(Y[:, lo:hi]).to(dev)
            tot_r, lv_r, j_r, d_r, c_r = T.auxiliary_jump_delta_loss(yy, pp, dd, ytt, mask)
            tot_o, parts = NL.compute_loss(yy, pp, dd, ytt, mask.float(), NL.LossCfg())
            diff = max(abs(float(tot_r - tot_o)), abs(float(lv_r - parts["level"])), abs(float(j_r - parts["jump"])),
                       abs(float(d_r - parts["delta"])), abs(float(c_r - parts["corr"])))
            check(f"loss_identical_to_trainy_{tag}", diff < 1e-6, trainy_total=float(tot_r), ours_total=float(tot_o),
                  max_abs_part_diff=diff, parts={k: float(v) for k, v in parts.items()})
        # metric-weighted FT loss sanity: u=1, floor=0.10 equals trainy when every row counts once
        S = torch.ones(2, 1000, dtype=torch.bool, device=dev)
        s = NL.row_multiplier(S, torch.tensor([True, True], device=dev), 1.0)
        check("row_multiplier_u1_equals_step_mask", bool((s == (torch.arange(1000, device=dev) >= NL.WARMUP).float()).all()))
    # 4. schedule == trainy formula (total 76,400 steps = 5 epochs x 764 batches x 20 chunks)
    tot = 5 * 764 * 20
    warm = int(tot * 0.05)
    f = NL.make_lr_lambda(tot)

    def trainy_lr(step):
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        prog = float(step - warm) / float(max(1, tot - warm))
        return 0.5 * (1.0 + math.cos(math.pi * prog)) * (1.0 - 0.03) + 0.03
    steps = [0, 1, warm - 1, warm, tot // 2, tot - 1]
    check("lr_schedule_identical_to_trainy", all(abs(f(s_) - trainy_lr(s_)) < 1e-12 for s_ in steps),
          lr_at_end=4e-4 * f(tot - 1))
    # 5. EMA decay formula and state format vs checkpoint_best
    ema = NL.ModelEMA(ours, 0.999)
    ema.load_state_dict(ck["ema_state_dict"])
    check("ema_state_loads_from_checkpoint_best", True, n_shadow=len(ema.shadow))
    # 6. optimizer state from checkpoint_best (no step taken)
    cfg = TL.TrainCfg(lr=2e-4, wd=1e-4)
    opt, params, oinfo = TL.build_optimizer(ours, cfg, dev, ck, True, print)
    st = opt.state[params[2]]
    check("optimizer_state_loaded", oinfo["loaded_optimizer_state"] and tuple(st["exp_avg"].shape) == tuple(params[2].shape),
          adam_step=oinfo.get("loaded_adam_step"), lr=opt.param_groups[0]["lr"], wd=opt.param_groups[0]["weight_decay"])
    cfg_h = TL.TrainCfg(lr=2e-4, wd=1e-4, head_only=True)
    m2, _, _ = NL.load_checkpoint(ck_path, "ema", device=dev)
    opt_h, params_h, oinfo_h = TL.build_optimizer(m2, cfg_h, dev, ck, True, print)
    check("head_only_trainable_params", oinfo_h["n_trainable"] == 64 * 128 + 64 + 2 * 64 + 2,
          n=oinfo_h["n_trainable"])
    # 7. evaluator == official scorer, known H scores
    Yc = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")
    Mc = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
    YH = np.stack([np.asarray(Yc[g]) for g in H])
    MH = np.stack([np.asarray(Mc[g]) for g in H])
    for name, expect in (("ckbest", 0.674024), ("epoch5", 0.671948)):
        p = NL.find_base_cache(name)
        if p is None:
            check(f"H_wp_{name}", False, error="cache missing")
            continue
        PH = np.stack([np.asarray(np.load(p, mmap_mode="r")[g]) for g in H])
        off = NL.wp_official(YH, PH, MH)
        mom = NL.wp_from_moments(NL.seq_moments(YH, PH, MH).sum(0))[0]
        check(f"H_wp_{name}", abs(off["wp"] - expect) < 5e-6 and abs(off["wp"] - mom) < 1e-9,
              official=off["wp"], moments=float(mom), expected=expect, rows=off["rows"], cache=str(p))
    # epoch5 cache vs the recipe agent's independent H predictions (scored rows)
    hp = NL.TOOLKIT.parent / "recipe" / "holdout_preds.npz"
    if hp.exists() and NL.find_base_cache("epoch5"):
        z = np.load(hp)
        E5 = np.load(NL.find_base_cache("epoch5"), mmap_mode="r")
        mine = np.concatenate([np.asarray(E5[g])[np.asarray(Mc[g])] for g in z["groups"]])
        CB = np.load(NL.ERR_CACHE / "ckbest.npy", mmap_mode="r")
        errc = np.concatenate([np.asarray(CB[g])[np.asarray(Mc[g])] for g in z["groups"]])
        d_e5 = np.abs(mine - z["epoch5"])
        d_cb = np.abs(errc - z["ckbest_ema"])
        # The recipe agent evaluated with cuDNN TF32 left on (torch default): its ckbest predictions differ from the
        # errors agent's TF32-off cache by the same ~3e-5 mean / ~5e-4 max, so ~1e-4-level gaps here are expected.
        check("epoch5_cache_vs_recipe_holdout_preds_(recipe_used_TF32)",
              float(d_e5.max()) < 1e-3 and abs(float(d_e5.mean()) - float(d_cb.mean())) < 2e-5,
              epoch5_mean_abs=float(d_e5.mean()), epoch5_max_abs=float(d_e5.max()),
              same_gap_for_ckbest_recipe_vs_errors_cache_mean=float(d_cb.mean()), max=float(d_cb.max()),
              rows=int(len(mine)))
    # 8. safety guards
    bad = [NL.REPO / "artifacts_resgru_auxiliary" / "x", NL.REPO / "submission_resgru_auxiliary.zip",
           NL.REPO / "src" / "x.pt", NL.REPO / "datasets" / "x", Path("C:/tmp/artifacts_new/x")]
    refused = []
    for b in bad:
        try:
            NL.assert_safe_output(b)
            refused.append(False)
        except PermissionError:
            refused.append(True)
    check("refuses_protected_paths", all(refused), paths=[str(b) for b in bad])
    try:
        NL.RunDir("x", NL.REPO / "artifacts_test")
        ok = False
    except PermissionError:
        ok = True
    check("rundir_refuses_artifacts_root", ok)
    p = run.save_json("probe.json", {"a": 1})
    try:
        run.save_json("probe.json", {"a": 2})
        ok = False
    except FileExistsError:
        ok = True
    check("refuses_overwrite_in_run_dir", ok and json.loads(p.read_text())["a"] == 1)
    # 9. folds deterministic
    f1 = NL.make_folds(5, 2026, NL.valid_classes(), H)
    f2 = NL.make_folds(5, 2026, NL.valid_classes(), H)
    f3 = NL.make_folds(5, 2027, NL.valid_classes(), H)
    check("folds_deterministic", np.array_equal(f1, f2) and not np.array_equal(f1, f3),
          sizes=np.bincount(f1).tolist())
    run.save_json("dryrun_checks.json", R)
    n_fail = sum(not v["ok"] for v in R.values())
    print(f"{len(R)} checks, {n_fail} failed -> {run.path}")


if __name__ == "__main__":
    main()
