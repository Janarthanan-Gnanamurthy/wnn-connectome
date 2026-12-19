"""CoLA training: train_member.py (from-scratch member) + a co-trained look-ahead teacher used ONLY in training.

The student is the unchanged NL.ResConnectomeAuxiliaryGRU; checkpoints are in the trainloop format (loadable by
ft_valid.py --init and export_ckpt.py, strict state_dict) and the final export is trainloop.export_final (student
only). The teacher (cola.CoTeacher, ~155k params) is saved separately as checkpoints/teacher_epochNNN.pt.
See cola.py for the model/loss; spec: research/arch2/final/plan.md sections 2-3.

Pairing with the control: the student is built exactly as in train_member.py; the teacher is built inside
torch.random.fork_rng(devices=[]) from seed+7777, so with the same --seed and flags the student's initial weights,
dropout masks and data order equal train_member.py's (check: --dry-run --alpha-final 1.0 gives the same first-batch
loss and the same initial params digest as train_member.py --dry-run).

Optimiser: AdamW, group 0 = student (lr/wd/betas as train_member), group 1 = teacher (lr --teacher-lr, same wd/betas),
one cosine schedule shape for both, grad clipping (--clip) applied SEPARATELY per group after one GradScaler unscale,
weight EMA on the student only. alpha (student soft-target mix) ramps 1 -> --alpha-final over --alpha-ramp-epochs
epochs of optimizer steps (in --dry-run, where no step is taken, the ramp follows a virtual per-chunk counter).
Logs / metrics.jsonl: 'loss (level .. corr ..)' and train_loss hold the HARD-label NL.compute_loss (comparable with
the control); the soft-target L_S is logged as 'soft L_S' / cola_train.student_soft_*; per epoch the optimizer-step
line reports GradScaler skips (by group with non-finite grads) and mean pre-clip grad norms over finite steps.

Arms:  A1 (default) --gamma 0 (stop-gradient)  |  A2 --gamma 0.5  |  A0 --reader-off (pure self-distillation)
Speed: in training the teacher (reader + head + L_T, forward and backward) is replayed from CUDA graphs
(cola.TeacherGraphRunner: captured before the first chunk for the full and the last batch size, each graph checked
against the eager teacher -- bitwise-equal outputs, gradients within fp16 GEMM rounding -- and graphs disabled if they
differ); --no-graph-teacher runs it eagerly. Dry runs and evaluation are always eager.
Examples:
  python train_cola.py --dry-run --no-include-valid --batch 32 --seed 42                 # forward-only check
  python train_cola.py --name A1_s42 --no-include-valid --batch 32 --seed 42 --fp16-pkg   # pilot arm A1
"""
from __future__ import annotations

import argparse
import copy
import math
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import cola as C              # noqa: E402
from train_member import LOSS_PRESETS, compute_input_stats   # noqa: E402

FORWARD_ONLY = False      # set by --dry-run; optimizer_step_cola() raises if True


# ------------------------------------------------------------------------------------------------ optimiser
def build_optimizer_cola(model, teacher, cfg: TL.TrainCfg, ccfg: C.ColaCfg, device, log):
    """AdamW with two param groups (student: as trainloop.build_optimizer; teacher: lr ccfg.teacher_lr)."""
    assert not cfg.head_only, "CoLA trains the full student"
    for p in list(model.parameters()) + list(teacher.parameters()):
        p.requires_grad = True
    s_params = list(model.parameters())
    t_params = list(teacher.parameters())
    opt = torch.optim.AdamW([dict(params=s_params, lr=cfg.lr), dict(params=t_params, lr=ccfg.teacher_lr)],
                            lr=cfg.lr, weight_decay=cfg.wd, betas=tuple(cfg.betas), eps=1e-8,
                            fused=(device.type == "cuda"))
    for g in opt.param_groups:
        g.setdefault("initial_lr", g["lr"])
    info = dict(n_trainable=sum(p.numel() for p in s_params), n_teacher=sum(p.numel() for p in t_params),
                loaded_optimizer_state=False, teacher_lr=ccfg.teacher_lr)
    log(f"optimizer: AdamW lr={cfg.lr} wd={cfg.wd} betas={cfg.betas} trainable={info['n_trainable']:,} "
        f"loaded_state=False | teacher group lr={ccfg.teacher_lr} params={info['n_teacher']:,}")
    return opt, (s_params, t_params), info


def clip_groups(param_lists, clip: float) -> List[float]:
    """clip_grad_norm_ applied separately to each parameter list; returns the pre-clip norms."""
    return [float(torch.nn.utils.clip_grad_norm_(ps, clip)) for ps in param_lists]


def optimizer_step_cola(loss, opt, scaler, sched, param_lists, clip) -> dict:
    """trainloop.optimizer_step with per-group clipping (unscale once, then clip each group).
    Returns dict(norms=pre-clip norm per group (of the unscaled grads), finite=[norm is finite per group],
    skipped=the GradScaler skipped this step (fp16 overflow: scale backed off, no AdamW step, no LR step)).
    One shared scaler / optimizer (spec): non-finite grads in EITHER group skip the step for both groups."""
    if FORWARD_ONLY:
        raise RuntimeError("FORWARD_ONLY guard: optimizer_step_cola called during a dry run")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norms = clip_groups(param_lists, clip)
    before = scaler.get_scale()
    scaler.step(opt)
    scaler.update()
    applied = before <= scaler.get_scale()
    if applied:
        sched.step()
    return dict(norms=norms, finite=[math.isfinite(n) for n in norms], skipped=not applied)


class StepStats:
    """Per-epoch optimizer-step accounting (group 0 = student, 1 = teacher): mean pre-clip grad norm per group over
    the steps where that group's norm is finite (a GradScaler overflow step has inf/nan unscaled grads, which would
    otherwise turn the mean into nan/inf), the number of skipped steps, and on which group(s) the non-finite grads
    were (a teacher-only overflow also skips the student's AdamW + LR step through the shared scaler)."""

    def __init__(self):
        self.steps = 0
        self.skipped = 0
        self.gn = [0.0, 0.0]
        self.n_finite = [0, 0]
        self.nonfinite = dict(student_only=0, teacher_only=0, both=0)

    def add(self, r: dict):
        self.steps += 1
        self.skipped += int(bool(r["skipped"]))
        for i, (v, ok) in enumerate(zip(r["norms"], r["finite"])):
            if ok:
                self.gn[i] += float(v)
                self.n_finite[i] += 1
        fs, ft = r["finite"]
        if not fs and not ft:
            self.nonfinite["both"] += 1
        elif not fs:
            self.nonfinite["student_only"] += 1
        elif not ft:
            self.nonfinite["teacher_only"] += 1

    def summary(self) -> dict:
        mean = [self.gn[i] / self.n_finite[i] if self.n_finite[i] else None for i in range(2)]
        return dict(mean_grad_norm_student=mean[0], mean_grad_norm_teacher=mean[1], optimizer_steps=self.steps,
                    steps_skipped=self.skipped, nonfinite_grad_steps=dict(self.nonfinite))

    def line(self) -> str:
        s = self.summary()
        f = lambda v: "n/a" if v is None else f"{v:.4f}"     # noqa: E731
        nf = s["nonfinite_grad_steps"]
        return (f"{s['optimizer_steps']} optimizer steps, {s['steps_skipped']} skipped by GradScaler (non-finite grads: "
                f"student-only {nf['student_only']}, teacher-only {nf['teacher_only']}, both {nf['both']}); mean "
                f"pre-clip grad norm (finite steps) student {f(s['mean_grad_norm_student'])} teacher "
                f"{f(s['mean_grad_norm_teacher'])}")


# per-chunk logged values: the trainloop keys (total/level/corr/jump/delta) hold the HARD-label NL.compute_loss values,
# exactly what the control (trainloop.fit) logs as 'loss (level .. corr ..)' and stores as train_loss; the soft-target
# student loss L_S (the one that carries the gradient) is logged separately as soft_*.
LOG_SOURCES = dict(total="hard_total", level="hard_level", corr="hard_corr", jump="jump", delta="delta",
                   soft_total="student", soft_level="level", soft_corr="corr",
                   teacher="teacher", teacher_level="teacher_level", teacher_corr="teacher_corr")
LOG_KEYS = tuple(LOG_SOURCES) + ("alpha",)


def chunk_log_values(parts: dict, alpha: float) -> dict:
    """cola_chunk_loss parts -> the per-chunk logged floats (LOG_KEYS)."""
    out = {k: float(parts[src]) for k, src in LOG_SOURCES.items()}
    out["alpha"] = float(alpha)
    return out


def student_optimizer_state(opt) -> dict:
    """Group-0 (student) slice of the 2-group optimizer state, shaped like a 1-group trainloop optimizer
    (param indices 0..n_student-1), so ft_valid.py --init can load the moments."""
    sd = opt.state_dict()
    g0 = copy.deepcopy(sd["param_groups"][0])
    assert g0["params"] == list(range(len(g0["params"])))
    return {"state": {i: sd["state"][i] for i in g0["params"] if i in sd["state"]}, "param_groups": [g0]}


def teacher_path_for(student_ckpt: Path) -> Path:
    p = Path(student_ckpt)
    return p.with_name("teacher_" + p.name)


def save_ckpt_cola(run: NL.RunDir, epoch, global_step, model, ema, teacher, opt, sched, scaler, ccfg: C.ColaCfg,
                   extra: dict) -> Tuple[Path, Path]:
    """Student checkpoint in the trainloop.save_ckpt format (+ the full 2-group optimizer state for resuming)
    and the teacher state in a separate file next to it."""
    payload = dict(epoch=epoch, global_step=global_step, best_val_wp=extra.get("eval_wp"),
                   model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
                   ema_state_dict=ema.state_dict(), optimizer_state_dict=student_optimizer_state(opt),
                   scheduler_state_dict=sched.state_dict(), scaler_state_dict=scaler.state_dict(),
                   arch=model.arch(), cola_optimizer_state_dict=opt.state_dict(), cola_cfg=asdict(ccfg),
                   teacher_file=f"teacher_epoch{epoch:03d}.pt",
                   **{k: v for k, v in extra.items() if k != "eval_wp"})
    sp = run.save_torch(f"checkpoints/epoch{epoch:03d}.pt", payload)
    tp = run.save_torch(f"checkpoints/teacher_epoch{epoch:03d}.pt",
                        dict(epoch=epoch, global_step=global_step, cola_cfg=asdict(ccfg), teacher_arch=teacher.arch(),
                             teacher_state_dict={k: v.detach().cpu() for k, v in teacher.state_dict().items()},
                             teacher_metrics={k: v for k, v in extra.get("metrics", {}).items()
                                              if k.startswith("teacher") or k.startswith("student_raw")}))
    return sp, tp


# ------------------------------------------------------------------------------------------------ fit
def fit_cola(run: NL.RunDir, model, teacher: C.CoTeacher, device, reader: NL.SeqReader,
             train_items: List[Tuple[str, int]], eval_groups: Sequence[int], loss_cfg: NL.LossCfg,
             cfg: TL.TrainCfg, ccfg: C.ColaCfg, base_cache: Optional[Path], ckpt_extra: dict,
             resume_ck: Optional[dict] = None, resume_teacher: Optional[dict] = None):
    """trainloop.fit with the chunk loss replaced by cola.cola_chunk_loss (L_S + L_T, one backward per chunk)."""
    global FORWARD_ONLY
    FORWARD_ONLY = cfg.dry_run
    TL.FORWARD_ONLY = cfg.dry_run
    assert loss_cfg.norm == "chunk", "CoLA supports --norm chunk only"
    assert not cfg.head_only
    log = run.log
    model.to(device)
    teacher.to(device)
    opt, plists, oinfo = build_optimizer_cola(model, teacher, cfg, ccfg, device, log)
    n_batches = math.ceil(len(train_items) / cfg.batch)
    if cfg.max_batches:
        n_batches = min(n_batches, cfg.max_batches)
    chunks = NL.SEQ_LEN // cfg.chunk
    assert NL.SEQ_LEN % cfg.chunk == 0
    total_steps = cfg.epochs * n_batches * chunks
    ramp_steps = int(round(ccfg.alpha_ramp_epochs * n_batches * chunks))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(total_steps, cfg.warmup_frac, cfg.lr_floor, cfg.sched))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))
    ema = NL.ModelEMA(model, cfg.ema_decay)          # student only
    start_epoch, global_step = 1, 0
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"])
        ema.load_state_dict(resume_ck["ema_state_dict"])
        opt.load_state_dict(resume_ck["cola_optimizer_state_dict"])
        sched.load_state_dict(resume_ck["scheduler_state_dict"])
        scaler.load_state_dict(resume_ck["scaler_state_dict"])
        teacher.load_state_dict(resume_teacher["teacher_state_dict"])
        start_epoch, global_step = int(resume_ck["epoch"]) + 1, int(resume_ck["global_step"])
        log(f"resumed at epoch {start_epoch} step {global_step} (student + teacher + 2-group optimizer)")
    runner = None
    if ccfg.graph_teacher and device.type == "cuda" and not cfg.dry_run:
        # capture before any eager teacher use (see cola.TeacherGraphRunner): full batches and the epoch's last batch
        runner = teacher.enable_graphs(loss_cfg, ccfg.teacher_lambda_corr, log=log)
        last = len(train_items) % cfg.batch
        z_dtype = C.probe_z_dtype(model, device, amp=cfg.amp, dtype=torch.float16)     # RNG + mode untouched
        log(f"teacher CUDA graphs: backbone output z dtype under autocast = {z_dtype}")
        if not runner.precapture([cfg.batch, last], cfg.chunk, device, amp=cfg.amp, dtype=torch.float16,
                                 h_dtype=z_dtype):
            log("WARNING: teacher CUDA graphs disabled -- the eager teacher is used")
    start_digest = NL.params_digest(model)
    t_start_digest = NL.params_digest(teacher)
    log(f"initial params digest: student {start_digest} teacher {t_start_digest} | arm {ccfg.arm} "
        f"alpha 1 -> {ccfg.alpha_final} over {ramp_steps} steps, gamma {ccfg.gamma}, reader_off {ccfg.reader_off}, "
        f"K {teacher.K}, teacher params {C.n_params(teacher):,}, teacher CUDA graphs {runner is not None}")
    run.save_json("optimizer_info.json", dict(oinfo, total_steps=total_steps, batches_per_epoch=n_batches,
                                                chunks_per_seq=chunks, alpha_ramp_steps=ramp_steps))
    cache = NL.RamCache(cfg.ram_cache_gb) if cfg.ram_cache_gb > 0 else None
    step_ok = torch.zeros(NL.SEQ_LEN, dtype=torch.bool, device=device)
    step_ok[NL.WARMUP:] = True
    grad_ctx = torch.no_grad if cfg.dry_run else torch.enable_grad
    keys = LOG_KEYS
    virtual_step = 0                  # dry run: alpha follows the chunk counter (no optimizer step is taken)
    history = []
    warned_miss = set()
    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        teacher.train()
        loader = NL.BatchLoader(reader, train_items, cfg.batch, shuffle_seed=cfg.seed * 1000 + epoch,
                                prefetch=cfg.prefetch, cache=cache)
        t_ep = time.time()
        sums = {k: 0.0 for k in keys}
        st = StepStats()
        nb = 0
        for b in loader:
            if cfg.max_batches and nb >= cfg.max_batches:
                break
            X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
            Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
            S = torch.from_numpy(b["S"]).to(device, non_blocking=True)
            has_s = torch.from_numpy(b["has_scored"]).to(device)
            Bn = X.shape[0]
            feats = NL.model_inputs_for(model, X)
            tx = C.teacher_inputs(model, X, feats)
            s = NL.row_multiplier(S, has_s, cfg.u)
            aux_mask = step_ok[None, :].expand(Bn, -1)
            if cfg.dry_run and nb == 0:
                TL._check_weights(b, s, cfg, loss_cfg, log, run)
            hs = model.zero_hidden(Bn, device)
            bl = {k: 0.0 for k in keys}
            for c in range(chunks):
                c0, c1 = c * cfg.chunk, (c + 1) * cfg.chunk
                alpha = C.alpha_at(virtual_step if cfg.dry_run else global_step, ramp_steps, ccfg.alpha_final)
                with grad_ctx():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(cfg.amp and device.type == "cuda")):
                        loss, parts, nhs, _ = C.cola_chunk_loss(model, teacher, feats, tx, Y, s, aux_mask, c0, c1, hs,
                                                                alpha, loss_cfg, ccfg.teacher_lambda_corr,
                                                                learn_beta=ccfg.learn_beta)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {nb} chunk {c}")
                    if not cfg.dry_run:
                        st.add(optimizer_step_cola(loss, opt, scaler, sched, plists, cfg.clip))
                        ema.update(global_step)
                        global_step += 1
                virtual_step += 1
                hs = [h.detach() for h in nhs]
                for k, v in chunk_log_values(parts, alpha).items():
                    bl[k] += v
                if runner is not None and runner.miss_keys - warned_miss:
                    new = runner.miss_keys - warned_miss
                    warned_miss |= new
                    log(f"WARNING: teacher CUDA graph missing for {sorted(new)} (graphs: "
                        f"{[str(k) for k in runner.graphs]}) -- these chunks run the eager teacher (slower, same math)")
            for k in sums:
                sums[k] += bl[k] / chunks
            nb += 1
            if nb % cfg.log_every == 0 or nb == n_batches:
                el = time.time() - t_ep
                log(f"epoch {epoch}/{cfg.epochs} batch {nb}/{n_batches} loss {sums['total'] / nb:.5f} "
                    f"(level {sums['level'] / nb:.5f} corr {sums['corr'] / nb:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                    f"{el / nb:.2f}s/batch gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB"
                    f" | soft L_S {sums['soft_total'] / nb:.5f} (level {sums['soft_level'] / nb:.5f} corr "
                    f"{sums['soft_corr'] / nb:.4f}) teacher {sums['teacher'] / nb:.5f} "
                    f"(level {sums['teacher_level'] / nb:.5f} corr {sums['teacher_corr'] / nb:.4f}) alpha {alpha:.3f}")
            del X, Y, S, feats, tx
        ep_time = time.time() - t_ep
        rec, _ = TL.evaluate_and_save(run, model, ema, reader, eval_groups, epoch, cfg, device, base_cache,
                                      flags=ckpt_extra.get("eval_flags"))
        tl = {k: v / max(1, nb) for k, v in sums.items()}
        # train_loss: the hard-label NL.compute_loss values (same meaning as the control's train_loss)
        rec.update(train_loss={k: tl[k] for k in ("total", "level", "corr", "jump", "delta")},
                   train_seconds=round(ep_time, 1), batches=nb, global_step=global_step, lr=sched.get_last_lr()[0],
                   dry_run=cfg.dry_run, cola_train=dict(student_soft_total=tl["soft_total"],
                                                        student_soft_level=tl["soft_level"],
                                                        student_soft_corr=tl["soft_corr"], teacher=tl["teacher"],
                                                        teacher_level=tl["teacher_level"],
                                                        teacher_corr=tl["teacher_corr"], mean_alpha=tl["alpha"],
                                                        alpha_end=alpha, teacher_lr=sched.get_last_lr()[1],
                                                        **st.summary(),
                                                        teacher_graph=(None if runner is None else dict(
                                                            calls=dict(runner.calls), n_graphs=len(runner.graphs),
                                                            disabled=runner.disabled, verified=runner.verified,
                                                            miss_keys=sorted(runner.miss_keys)))))
        if not cfg.dry_run:
            log(f"epoch {epoch} steps: {st.line()}")
        if runner is not None:
            log(f"epoch {epoch} teacher path: {runner.calls} ({len(runner.graphs)} CUDA graphs, disabled={runner.disabled})")
            runner.calls = dict(graphed=0, eager=0)
        if cfg.eval_raw:
            rr, _ = TL.evaluate_and_save(run, model, None, reader, eval_groups, epoch, cfg, device, base_cache, tag="raw")
            rec["raw_weights"] = {k: rr[k] for k in ("wp", "t0", "t1")}
        log(f"epoch {epoch} eval ({len(eval_groups)} seqs, EMA): WP {rec['wp']:.6f} (t0 {rec['t0']:.6f} t1 {rec['t1']:.6f})"
            + (f" | vs base d={rec['vs_base']['all']['delta']:+.5f} CI {rec['vs_base']['all']['ci95']}" if 'vs_base' in rec else ""))
        trec, PT = C.teacher_eval(model, teacher, reader, eval_groups, cfg.eval_batch, cfg.chunk, device)
        rec.update(trec)
        gap = trec["teacher_wp"] - rec["wp"]
        log(f"epoch {epoch} teacher eval ({len(eval_groups)} seqs, raw student z): teacher WP {trec['teacher_wp']:.6f} "
            f"(t0 {trec['teacher_t0']:.6f} t1 {trec['teacher_t1']:.6f}) | student raw WP {trec['student_raw_wp']:.6f} "
            f"| teacher - student(EMA) {gap:+.4f} ({trec['teacher_eval_seconds']}s)")
        if epoch >= 2 and gap < 0.08:
            log(f"WARNING: teacher WP {trec['teacher_wp']:.6f} < student WP {rec['wp']:.6f} + 0.08 at epoch {epoch} "
                f"-- the look-ahead teacher should be far ahead; this suggests a bug (plan.md epoch-2 kill rule)")
            rec["teacher_gap_warning"] = True
        if cfg.save_oof and epoch == cfg.epochs:
            run.save_npy(f"oof/teacher_epoch{epoch:02d}_pred_fp16.npy", PT.astype(np.float16))
        del PT
        run.append_metrics(rec)
        history.append(rec)
        save_ckpt_cola(run, epoch, global_step, model, ema, teacher, opt, sched, scaler, ccfg,
                       dict(ckpt_extra, eval_wp=rec["wp"], metrics=rec, config=asdict(cfg), loss_cfg=asdict(loss_cfg)))
    if cfg.dry_run:
        end_digest, t_end_digest = NL.params_digest(model), NL.params_digest(teacher)
        if end_digest != start_digest or t_end_digest != t_start_digest:
            raise RuntimeError("dry run changed the weights!")
        log(f"dry run: weights unchanged (digest {end_digest}, teacher {t_end_digest})")
    exp = None
    if cfg.export:
        exp = TL.export_final(run, model, ema, reader, cfg, device, probe_group=int(eval_groups[0]), log=log)
    return history, exp, dict(start_digest=start_digest, end_digest=NL.params_digest(model),
                              teacher_start_digest=t_start_digest, teacher_end_digest=NL.params_digest(teacher))


# ------------------------------------------------------------------------------------------------ CLI
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    # architecture (student; identical to train_member.py)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--input", default="stream", choices=list(NL.INPUT_VARIANTS))
    ap.add_argument("--ema-alphas", default=None,
                    help="multiscale: comma-separated EMA rates (default %s)" % ",".join(str(a) for a in NL.MS_DEFAULT_ALPHAS))
    ap.add_argument("--block", default="highway", choices=list(NL.BLOCK_TYPES))
    ap.add_argument("--no-in-norm", action="store_true")
    ap.add_argument("--no-out-norm", action="store_true")
    ap.add_argument("--std-seqs", type=int, default=64, help="raw_std: train sequences used for mean/std")
    ap.add_argument("--dropout", type=float, default=0.10)
    # data
    ap.add_argument("--no-include-valid", action="store_true", help="train on train.parquet only")
    ap.add_argument("--valid-scored-u", type=float, default=None,
                    help="weight rows of valid sequences by 1[scored] + u*1[unscored] (default: uniform as trainy)")
    ap.add_argument("--max-train-seqs", type=int, default=0, help="smoke runs only")
    # loss
    ap.add_argument("--loss", default="trainy", choices=sorted(LOSS_PRESETS))
    ap.add_argument("--w-floor", type=float, default=None)
    ap.add_argument("--lambda-corr", type=float, default=None)
    ap.add_argument("--lambda-jump", type=float, default=None)
    ap.add_argument("--lambda-delta", type=float, default=None)
    ap.add_argument("--norm", default=None, choices=["chunk"], help="CoLA supports per-chunk normalisation only")
    # optimisation (defaults = trainy / train_member)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk-len", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--clip", type=float, default=1.0, help="grad-norm clip, applied separately to each group")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--nondeterministic", action="store_true")
    # CoLA
    ap.add_argument("--alpha-final", type=float, default=0.5, help="student target mix after the ramp (1 = hard only)")
    ap.add_argument("--alpha-ramp-epochs", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=0.0, help="0: stop-gradient into the trunk (A1); >0: GradScale (A2)")
    ap.add_argument("--reader-off", action="store_true", help="A0: Up(R_t) = 0 (pure self-distillation control)")
    ap.add_argument("--teacher-lr", type=float, default=1e-3)
    ap.add_argument("--K", type=int, default=25, help="look-ahead rows t+1..t+K")
    ap.add_argument("--no-graph-teacher", action="store_true",
                    help="run the teacher eagerly instead of replaying CUDA graphs (graphs are verified vs eager)")
    ap.add_argument("--teacher-lambda-level", type=float, default=0.0,
                    help="look-ahead LEVEL head on the teacher (level.py lattice CE of the true level); 0 = off")
    ap.add_argument("--teacher-lambda-rank", type=float, default=0.0,
                    help="quantile-map teacher: L_T += lambda * NL.rank_loss(teacher, y) -- teacher runs eagerly")
    ap.add_argument("--learn-beta", type=float, default=0.0,
                    help="learnable teacher: L_T += beta * MSE(teacher, sg(student)) -- teacher runs eagerly")
    # io
    ap.add_argument("--base-cache", default="auto", help="auto (ckbest cache, compared on H) | none | path")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--resume", default=None,
                    help="train_cola student checkpoint to resume (teacher_<name> next to it; continues in a NEW run dir)")
    # dry run
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    a = ap.parse_args(argv)
    if not (0.0 <= a.alpha_final <= 1.0):
        ap.error("--alpha-final must be in [0, 1]")
    if a.gamma < 0:
        ap.error("--gamma must be >= 0")
    if a.reader_off and a.gamma > 0:
        ap.error("--reader-off is the A0 control (stop-gradient); do not combine with --gamma > 0")
    return a


def main(argv=None):
    a = parse(argv)
    lc = dict(LOSS_PRESETS[a.loss])
    for k, v in (("w_floor", a.w_floor), ("lambda_corr", a.lambda_corr), ("lambda_jump", a.lambda_jump),
                 ("lambda_delta", a.lambda_delta), ("norm", a.norm)):
        if v is not None:
            lc[k] = v
    lcfg = NL.LossCfg(**lc)
    ccfg = C.ColaCfg(alpha_final=a.alpha_final, alpha_ramp_epochs=a.alpha_ramp_epochs, gamma=a.gamma,
                     reader_off=a.reader_off, teacher_lr=a.teacher_lr, K=a.K,
                     graph_teacher=not a.no_graph_teacher and a.learn_beta <= 0 and a.teacher_lambda_rank <= 0 and a.teacher_lambda_level <= 0,
                     learn_beta=a.learn_beta, teacher_lambda_rank=a.teacher_lambda_rank)
    if a.ema_alphas is not None and a.input != "multiscale":
        raise SystemExit("--ema-alphas needs --input multiscale")
    alphas = [float(x) for x in a.ema_alphas.split(",")] if a.ema_alphas else None
    vtag = a.input + ("" if a.block == "highway" else f"_{a.block}") + ("_noout" if a.no_out_norm else "")
    name = a.name or f"cola_{ccfg.arm}_h{a.hidden}x{a.layers}_{vtag}_{a.loss}_s{a.seed}"
    if a.dry_run and "DRY" not in name:
        name += "_DRY"
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = NL.SeqReader()
    model = NL.ResConnectomeAuxiliaryGRU(hidden_dim=a.hidden, head_dim=a.head_dim, dropout=a.dropout,
                                         n_layers=a.layers, input_variant=a.input, use_in_norm=not a.no_in_norm,
                                         ema_alphas=alphas, block=a.block, use_out_norm=not a.no_out_norm)
    teacher = C.build_teacher(model, ccfg, a.seed)            # own seed, global RNG state untouched
    teacher.lambda_rank = ccfg.teacher_lambda_rank            # quantile-map teacher (0 = off; not part of the weights)
    if a.teacher_lambda_level > 0:                              # look-ahead level head (before the optimizer is built)
        teacher.enable_level_head(lambda_level=a.teacher_lambda_level)
        log(f"teacher level head on (lambda {a.teacher_lambda_level})")
    stats_info = None
    if a.input == "raw_std":
        mu, sd, gs = compute_input_stats(reader, 4 if a.dry_run else a.std_seqs, a.seed)
        with torch.no_grad():
            model.x_mean.copy_(torch.from_numpy(mu))
            model.x_std.copy_(torch.from_numpy(sd))
        stats_info = dict(groups=gs, mean_abs_mu=float(np.abs(mu).mean()), sd_range=[float(sd.min()), float(sd.max())])
        log(f"raw_std input stats from {len(gs)} train seqs: |mu| {stats_info['mean_abs_mu']:.3f} sd {stats_info['sd_range']}")
    n_par = sum(p.numel() for p in model.parameters())
    log(f"run dir {run.path} device {device} params {n_par:,} arch {model.arch()} loss {asdict(lcfg)}")
    log(f"CoLA {ccfg.arm}: {asdict(ccfg)} teacher {teacher.arch()} params {C.n_params(teacher):,} (training only)")

    H = NL.heldout_groups()
    items = [("train", g) for g in range(reader.n_groups("train"))]
    if not a.no_include_valid:
        items += [("valid", g) for g in range(NL.N_VALID) if g not in set(H)]
    if a.max_train_seqs:
        rng = random.Random(a.seed)
        items = rng.sample(items, a.max_train_seqs)
    eval_groups = list(H)
    if a.dry_run:      # as train_member.py: one train + one valid sequence
        tr = [it for it in items if it[0] == "train"][: max(1, a.dry_train_seqs - 1)]
        va = [it for it in items if it[0] == "valid"][:1]
        items = tr + va
        eval_groups = eval_groups[: a.dry_eval_seqs]
    run.save_json("split.json", dict(n_train_items=len(items), n_train=sum(k == "train" for k, _ in items),
                                     n_valid_in_train=sum(k == "valid" for k, _ in items), eval_groups=eval_groups,
                                     items=items if len(items) < 50 else None))
    base_cache = None
    if a.base_cache == "auto":
        base_cache = NL.find_base_cache("ckbest")
    elif a.base_cache != "none":
        base_cache = Path(a.base_cache)
    cfg = TL.TrainCfg(epochs=1 if a.dry_run else a.epochs, batch=min(a.batch, len(items)) if a.dry_run else a.batch,
                      chunk=a.chunk_len, lr=a.lr, wd=a.wd, warmup_frac=a.warmup_frac, lr_floor=a.lr_floor,
                      sched=a.sched, clip=a.clip, ema_decay=a.ema_decay, amp=not a.no_amp, seed=a.seed,
                      u=a.valid_scored_u, prefetch=a.prefetch, ram_cache_gb=a.ram_cache_gb, eval_batch=a.eval_batch,
                      export=not a.no_export, export_fp16_pkg=a.fp16_pkg, deterministic=not a.nondeterministic,
                      max_batches=1 if a.dry_run else 0, dry_run=a.dry_run)
    run.save_json("config.json", dict(argv=sys.argv if argv is None else argv, args=vars(a), train_cfg=asdict(cfg),
                                      loss_cfg=asdict(lcfg), cola_cfg=asdict(ccfg), teacher_arch=teacher.arch(),
                                      arch=model.arch(), input_stats=stats_info, repo=NL.REPO, base_cache=base_cache))
    resume_ck = resume_teacher = None
    if a.resume:
        resume_ck = torch.load(a.resume, map_location="cpu", weights_only=False)
        if "cola_optimizer_state_dict" not in resume_ck:
            raise SystemExit("--resume needs a train_cola.py checkpoint (cola_optimizer_state_dict missing)")
        resume_teacher = torch.load(teacher_path_for(Path(a.resume)), map_location="cpu", weights_only=False)
    extra = dict(script="train_cola.py", input_stats=stats_info, eval_flags=dict(eval_set="H", eval_in_sample=False))
    history, exp, dig = fit_cola(run, model, teacher, device, reader, items, eval_groups, lcfg, cfg, ccfg,
                                 base_cache=base_cache, ckpt_extra=extra, resume_ck=resume_ck,
                                 resume_teacher=resume_teacher)
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path))
    log("done")
    return run


if __name__ == "__main__":
    main()
