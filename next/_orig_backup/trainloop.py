"""Shared TBPTT training loop for ft_valid.py and train_member.py (one optimizer step per chunk, hidden state
carried and detached between chunks, AMP fp16 + GradScaler, grad-clip, weight EMA, per-epoch EMA evaluation,
OOF saving, per-epoch checkpoints with optimizer+EMA state, export at the end).

Loop structure follows src/trainy.py:901-979. With --dry-run nothing is ever backpropagated: every chunk is run
forward-only under torch.no_grad(), and optimizer_step() refuses to run (FORWARD_ONLY guard).
"""
from __future__ import annotations

import copy
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

import nextlib as NL

FORWARD_ONLY = False      # set by --dry-run; optimizer_step() raises if True


@dataclass
class TrainCfg:
    epochs: int = 5
    batch: int = 16
    chunk: int = 1000
    lr: float = 4e-4
    wd: float = 1e-2
    betas: Tuple[float, float] = (0.9, 0.98)
    warmup_frac: float = 0.05
    lr_floor: float = 0.03
    sched: str = "cosine"
    clip: float = 1.0
    ema_decay: float = 0.999
    amp: bool = True
    seed: int = 42
    head_only: bool = False
    u: Optional[float] = None           # unscored-row weight for sequences with is_scored (None = uniform)
    prefetch: int = 2
    ram_cache_gb: float = 0.0
    eval_batch: int = 32
    save_oof: bool = True
    eval_raw: bool = False
    export: bool = True
    export_fp16_pkg: bool = False
    deterministic: bool = True
    log_every: int = 20
    max_batches: int = 0                # >0: stop each epoch after this many batches (smoke/dry runs)
    dry_run: bool = False


def optimizer_step(loss, opt, scaler, sched, params, clip):
    if FORWARD_ONLY:
        raise RuntimeError("FORWARD_ONLY guard: optimizer_step called during a dry run")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, clip)
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    if before <= scaler.get_scale():      # trainy.py:964-969: skip the LR step when the scaler backed off
        sched.step()


def build_optimizer(model, cfg: TrainCfg, device, init_ck: Optional[dict], load_opt: bool, log):
    """AdamW like trainy.py:840-846 (wd on all params). In head-only mode only head_direct is optimised.
    load_opt: load optimizer moments from a trainer_resume/next checkpoint (full fine-tune only)."""
    if cfg.head_only:
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("head_direct.")
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        for p in model.parameters():
            p.requires_grad = True
        params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.wd, betas=tuple(cfg.betas), eps=1e-8,
                            fused=(device.type == "cuda"))
    info = dict(n_trainable=sum(p.numel() for p in params), loaded_optimizer_state=False)
    if load_opt and init_ck is not None and "optimizer_state_dict" in init_ck and not cfg.head_only:
        sd = init_ck["optimizer_state_dict"]
        if len(sd["param_groups"][0]["params"]) != len(params):
            raise RuntimeError("optimizer state does not match the parameter list")
        opt.load_state_dict(sd)
        for g in opt.param_groups:            # hyper-parameters come from the CLI, moments from the checkpoint
            g["lr"] = cfg.lr
            g["initial_lr"] = cfg.lr
            g["weight_decay"] = cfg.wd
            g["betas"] = tuple(cfg.betas)
        info["loaded_optimizer_state"] = True
        st = next(iter(opt.state.values()))
        info["loaded_adam_step"] = float(st["step"]) if "step" in st else None
    for g in opt.param_groups:
        g.setdefault("initial_lr", g["lr"])
    log(f"optimizer: AdamW lr={cfg.lr} wd={cfg.wd} betas={cfg.betas} trainable={info['n_trainable']:,} "
        f"loaded_state={info['loaded_optimizer_state']}")
    return opt, params, info


def evaluate_and_save(run: NL.RunDir, model, ema: Optional[NL.ModelEMA], reader, eval_groups: Sequence[int],
                      epoch: int, cfg: TrainCfg, device, base_cache: Optional[Path], tag: str = "ema",
                      flags: Optional[dict] = None):
    """EMA-weight evaluation on eval_groups; saves OOF predictions; compares with a base-model cache."""
    m = copy.deepcopy(model)
    if ema is not None:
        ema.apply_to(m)
    m.to(device).eval()
    t0 = time.time()
    P, Y, M = NL.predict_groups(m, reader, eval_groups, batch=cfg.eval_batch, chunk=cfg.chunk, device=device)
    res = NL.wp_official(Y, P, M)
    rec = dict(epoch=epoch, weights=tag, eval_seconds=round(time.time() - t0, 1), n_eval=len(eval_groups), **res)
    H = set(NL.heldout_groups())
    gi = np.asarray(eval_groups)
    inH = np.array([g in H for g in gi])
    if base_cache is not None:
        base = np.load(base_cache, mmap_mode="r")
        B = np.stack([np.asarray(base[g]) for g in gi]).astype(np.float32)
        Ma, Mb = NL.seq_moments(Y, P, M), NL.seq_moments(Y, B, M)
        rec["vs_base"] = dict(base_cache=str(base_cache), all=NL.paired_bootstrap(Ma, Mb, 1000))
        if inH.any() and (~inH).any():
            rec["vs_base"]["H_part"] = NL.paired_bootstrap(Ma[inH], Mb[inH], 1000)
            rec["vs_base"]["R_part_contaminated_base"] = NL.paired_bootstrap(Ma[~inH], Mb[~inH], 1000)
    if flags:
        rec.update(flags)
    if cfg.save_oof:
        if epoch == 0 or not (run.path / "oof" / "groups.npy").exists():
            if not (run.path / "oof" / "groups.npy").exists():
                run.save_npy("oof/groups.npy", gi)
        run.save_npy(f"oof/{tag}_epoch{epoch:02d}_pred.npy", P)
    del m
    torch.cuda.empty_cache()
    return rec, P


def save_ckpt(run, epoch, global_step, model, ema, opt, sched, scaler, extra: dict):
    payload = dict(epoch=epoch, global_step=global_step, best_val_wp=extra.get("eval_wp"),
                   model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   ema_state_dict=ema.state_dict(), optimizer_state_dict=opt.state_dict(),
                   scheduler_state_dict=sched.state_dict(), scaler_state_dict=scaler.state_dict(),
                   arch=model.arch(), **{k: v for k, v in extra.items() if k != "eval_wp"})
    return run.save_torch(f"checkpoints/epoch{epoch:03d}.pt", payload)


def export_final(run: NL.RunDir, model, ema, reader, cfg: TrainCfg, device, probe_group: int, log,
                 alpha=(1.0, 1.0), beta=(0.0, 0.0), parity_steps: int = 2000):
    """Export the EMA model: export/model.onnx (CalibratedStepModel interface, opset 14) + ORT package +
    C-engine package (if compatible) and parity checks on `parity_steps` rows of one valid sequence."""
    m = copy.deepcopy(model).cpu().eval()
    if ema is not None:
        ema.apply_to(m)
    onnx_path = run.file("export/model.onnx")
    info = NL.export_step_onnx(m, onnx_path, alpha, beta)
    log(f"exported {onnx_path} ({info['nodes']} nodes)")
    X, _, _ = reader.read("valid", probe_group)
    X = X[:parity_steps]
    # torch (fp32, CPU) sequence forward with exact solution features
    with torch.no_grad():
        E = NL.ema_exact_np(X[None])
        feats = NL.model_inputs(torch.from_numpy(X[None]), m.input_variant, exact_ema=E)
        y, _, _, _ = m.forward_seq(feats, m.zero_hidden(1, "cpu"))
        y = torch.clamp(y * torch.tensor(alpha).float() + torch.tensor(beta).float(), -2, 2)[0].numpy()
    sess = NL.ort_step_session(onnx_path)
    yo = NL.ort_run_sequence(sess, X, m.hidden_dim, m.n_layers)
    info["parity_onnx_vs_torch_max_abs"] = float(np.abs(yo - y).max())
    log(f"parity ONNX-step vs torch over {len(X)} rows: max|d| = {info['parity_onnx_vs_torch_max_abs']:.2e}")
    pk = NL.write_ort_package(onnx_path, run.path / "export" / "candidate_ort", m.hidden_dim, m.n_layers)
    info["ort_zip"] = str(pk)
    if m.input_variant == "stream" and m.n_layers == 2 and m.hidden_dim % 64 == 0 and m.head_dim == 64:
        try:
            c = NL.package_c_engine_from_weights([NL.engine_weights_from_model(m, alpha, beta)],
                                                 run.path / "export" / "candidate_c", fp16=cfg.export_fp16_pkg)
            info["c_package"] = c
            yc, eng = NL.run_solution_dir(run.path / "export" / "candidate_c", X)
            info["c_engine_selected"] = eng
            info["parity_c_vs_onnx_max_abs"] = float(np.nanmax(np.abs(yc[NL.WARMUP:] - yo[NL.WARMUP:])))
            log(f"C package: engine={eng} parity vs ONNX max|d| = {info['parity_c_vs_onnx_max_abs']:.2e}")
        except Exception as e:  # noqa: BLE001
            info["c_package_error"] = repr(e)
            log(f"C packaging failed: {e!r}")
    run.save_json("export/export_info.json", info)
    return info


def fit(run: NL.RunDir, model, device, reader: NL.SeqReader, train_items: List[Tuple[str, int]],
        eval_groups: Sequence[int], loss_cfg: NL.LossCfg, cfg: TrainCfg, init_ck: Optional[dict],
        load_opt: bool, base_cache: Optional[Path], ckpt_extra: dict, resume_ck: Optional[dict] = None):
    global FORWARD_ONLY
    FORWARD_ONLY = cfg.dry_run
    log = run.log
    model.to(device)
    opt, params, oinfo = build_optimizer(model, cfg, device, init_ck, load_opt, log)
    n_batches = math.ceil(len(train_items) / cfg.batch)
    if cfg.max_batches:
        n_batches = min(n_batches, cfg.max_batches)
    chunks = NL.SEQ_LEN // cfg.chunk
    assert NL.SEQ_LEN % cfg.chunk == 0
    total_steps = cfg.epochs * n_batches * chunks
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(total_steps, cfg.warmup_frac, cfg.lr_floor, cfg.sched))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))
    ema = NL.ModelEMA(model, cfg.ema_decay)
    start_epoch, global_step = 1, 0
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"])
        ema.load_state_dict(resume_ck["ema_state_dict"])
        opt.load_state_dict(resume_ck["optimizer_state_dict"])
        sched.load_state_dict(resume_ck["scheduler_state_dict"])
        scaler.load_state_dict(resume_ck["scaler_state_dict"])
        start_epoch, global_step = int(resume_ck["epoch"]) + 1, int(resume_ck["global_step"])
        log(f"resumed at epoch {start_epoch} step {global_step}")
    start_digest = NL.params_digest(model)
    run.save_json("optimizer_info.json", dict(oinfo, total_steps=total_steps, batches_per_epoch=n_batches,
                                                chunks_per_seq=chunks))
    cache = NL.RamCache(cfg.ram_cache_gb) if cfg.ram_cache_gb > 0 else None
    step_ok = torch.zeros(NL.SEQ_LEN, dtype=torch.bool, device=device)
    step_ok[NL.WARMUP:] = True
    grad_ctx = torch.no_grad if cfg.dry_run else torch.enable_grad
    history = []
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        if cfg.head_only:
            model.eval()
            model.head_direct.train()
        loader = NL.BatchLoader(reader, train_items, cfg.batch, shuffle_seed=cfg.seed * 1000 + epoch,
                                prefetch=cfg.prefetch, cache=cache)
        t_ep = time.time()
        sums = dict(total=0.0, level=0.0, corr=0.0, jump=0.0, delta=0.0)
        nb = 0
        for b in loader:
            if cfg.max_batches and nb >= cfg.max_batches:
                break
            X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
            Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
            S = torch.from_numpy(b["S"]).to(device, non_blocking=True)
            has_s = torch.from_numpy(b["has_scored"]).to(device)
            Bn = X.shape[0]
            feats = NL.model_inputs(X, model.input_variant)
            s = NL.row_multiplier(S, has_s, cfg.u)
            aux_mask = step_ok[None, :].expand(Bn, -1)
            batch_wsum = None
            if loss_cfg.norm == "batch":
                batch_wsum = NL.level_weight(Y, s, loss_cfg.w_floor).sum(dim=(0, 1)) / chunks
            if cfg.dry_run and nb == 0:
                _check_weights(b, s, cfg, loss_cfg, log, run)
            hs = model.zero_hidden(Bn, device)
            bl = dict(total=0.0, level=0.0, corr=0.0, jump=0.0, delta=0.0)
            for c in range(chunks):
                sl = slice(c * cfg.chunk, (c + 1) * cfg.chunk)
                with grad_ctx():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(cfg.amp and device.type == "cuda")):
                        if cfg.head_only:
                            with torch.no_grad():
                                hfeat, nhs = model.backbone(feats[:, sl], hs)
                            y = model.head_direct(hfeat)
                            lc = copy.copy(loss_cfg)
                            lc.lambda_jump = lc.lambda_delta = 0.0
                            loss, parts = NL.compute_loss(y, None, None, Y[:, sl], s[:, sl], lc, batch_wsum)
                        else:
                            y, p_log, delta, nhs = model.forward_seq(feats[:, sl], hs)
                            loss, parts = NL.compute_loss(y, p_log, delta, Y[:, sl], s[:, sl], loss_cfg,
                                                          batch_wsum, aux_mask[:, sl])
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {nb} chunk {c}")
                    if not cfg.dry_run:
                        optimizer_step(loss, opt, scaler, sched, params, cfg.clip)
                        ema.update(global_step)
                        global_step += 1
                hs = [h.detach() for h in nhs]
                bl["total"] += float(loss)
                for k, v in parts.items():
                    bl[k] += float(v)
            for k in sums:
                sums[k] += bl[k] / chunks
            nb += 1
            if nb % cfg.log_every == 0 or nb == n_batches:
                el = time.time() - t_ep
                log(f"epoch {epoch}/{cfg.epochs} batch {nb}/{n_batches} loss {sums['total'] / nb:.5f} "
                    f"(level {sums['level'] / nb:.5f} corr {sums['corr'] / nb:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                    f"{el / nb:.2f}s/batch gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB")
            del X, Y, S, feats
        ep_time = time.time() - t_ep
        rec, _ = evaluate_and_save(run, model, ema, reader, eval_groups, epoch, cfg, device, base_cache,
                                   flags=ckpt_extra.get("eval_flags"))
        rec.update(train_loss={k: v / max(1, nb) for k, v in sums.items()}, train_seconds=round(ep_time, 1),
                   batches=nb, global_step=global_step, lr=sched.get_last_lr()[0], dry_run=cfg.dry_run)
        if cfg.eval_raw:
            rr, _ = evaluate_and_save(run, model, None, reader, eval_groups, epoch, cfg, device, base_cache, tag="raw")
            rec["raw_weights"] = {k: rr[k] for k in ("wp", "t0", "t1")}
        log(f"epoch {epoch} eval ({len(eval_groups)} seqs, EMA): WP {rec['wp']:.6f} (t0 {rec['t0']:.6f} t1 {rec['t1']:.6f})"
            + (f" | vs base d={rec['vs_base']['all']['delta']:+.5f} CI {rec['vs_base']['all']['ci95']}" if 'vs_base' in rec else ""))
        run.append_metrics(rec)
        history.append(rec)
        save_ckpt(run, epoch, global_step, model, ema, opt, sched, scaler,
                  dict(ckpt_extra, eval_wp=rec["wp"], metrics=rec, config=asdict(cfg), loss_cfg=asdict(loss_cfg)))
    if cfg.dry_run:
        end_digest = NL.params_digest(model)
        if end_digest != start_digest:
            raise RuntimeError("dry run changed the weights!")
        log(f"dry run: weights unchanged (digest {end_digest})")
    exp = None
    if cfg.export:
        exp = export_final(run, model, ema, reader, cfg, device, probe_group=int(eval_groups[0]), log=log)
    return history, exp, dict(start_digest=start_digest, end_digest=NL.params_digest(model))


def _check_weights(b, s, cfg: TrainCfg, loss_cfg: NL.LossCfg, log, run):
    """Dry-run check: recompute the per-row level weights independently in numpy."""
    Y, S, hs = b["Y"], b["S"], b["has_scored"]
    w_np = np.zeros(Y.shape, np.float64)
    for i in range(Y.shape[0]):
        if cfg.u is None or not hs[i]:
            mult = np.ones(NL.SEQ_LEN)
        else:
            mult = np.where(S[i], 1.0, cfg.u)
        mult[: NL.WARMUP] = 0.0
        w_np[i] = (np.abs(np.clip(Y[i], -2, 2)) + loss_cfg.w_floor) * mult[:, None]
    w_t = NL.level_weight(torch.from_numpy(Y), s.cpu(), loss_cfg.w_floor).double().numpy()
    err = float(np.abs(w_np - w_t).max())
    sc = S[:, NL.WARMUP:]
    rec = dict(max_abs_weight_err=err, warmup_weight_sum=float(w_t[:, : NL.WARMUP].sum()),
               frac_scored=float(sc.mean()), u=cfg.u, w_floor=loss_cfg.w_floor,
               scored_weight_share=float(w_t[:, NL.WARMUP:][sc].sum() / max(1e-9, w_t[:, NL.WARMUP:].sum())))
    log(f"weight check: {rec}")
    assert err < 1e-6 and rec["warmup_weight_sum"] == 0.0
    run.save_json("dryrun_weight_check.json", rec)
