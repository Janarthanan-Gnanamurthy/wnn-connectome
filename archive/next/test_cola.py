"""P0 checks for cola.py / train_cola.py (CPU, small random tensors; no real data, no real training).

  python -B test_cola.py            (set COLA_TEST_DIR to choose where the check-5 checkpoint files are written;
                                     default: a temporary folder that is deleted afterwards)

 1. alpha = 1: the CoLA student loss equals NL.compute_loss to <= 1e-6 (direct + full TBPTT chunk loop); alpha < 1
    matches an independent float64 reference (soft targets, hard weights, hard aux).
 2. The student prediction is bit-identical with and without the teacher (train mode, dropout, 3 TBPTT chunks), the
    teacher build leaves the global RNG untouched, and d p_t / d x_{t+k} = 0 for all k >= 1 (autograd on the
    features + perturbation of raw x through the feature builder and the chunked loop).
 3. With z fixed the teacher output at row t has nonzero gradient w.r.t. rows t+1..t+25 (all 25 of them, incl.
    across chunk edges) and exactly zero gradient w.r.t. rows <= t, rows >= t+26 and the x-EMA columns.
 4. Chunk invariance: chunk-by-chunk teacher (right-edge reads, zero rows + valid=0 past the end) == whole
    sequence at once == a naive per-row reference, including the last 25 rows.
 5. The trainer's student checkpoint loads with strict=True into NL.ResConnectomeAuxiliaryGRU and via
    NL.load_checkpoint (raw + EMA); its optimizer state loads through trainloop.build_optimizer (the ft_valid
    --init path); the teacher file and the 2-group optimizer state load back (resume path).
 6. Gradient routing: gamma=0 -> zero trunk gradient from L_T and L_S + L_T gives the student exactly the L_S
    gradient; gamma=0.5 -> exactly 0.5x the unscaled trunk gradient; reader-off -> no reader gradient and
    m == head_T(sg(z)); the teacher gets no gradient from L_S.
 7. alpha schedule: 1 at step 0, alpha_final after the ramp, linear in between.
 8. Separate clipping: each group's grad norm after clipping <= 1.0 independently (and a small group is not
    shrunk by a large one); same LR schedule shape for both groups; the dry-run guard blocks optimizer steps.
 G. (GPU only, skipped without CUDA or with COLA_TEST_NO_GPU=1) the CUDA-graph teacher used in training matches the
    eager teacher (loss, L_S, L_T, m bitwise; every gradient bitwise or within 1e-3 relative) incl. after in-place
    parameter changes, for arms A1, A2 and A0.
"""
from __future__ import annotations

import math
import os
import shutil
import sys
import tempfile
from dataclasses import asdict, replace
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np            # noqa: E402
import torch                  # noqa: E402
import torch.nn as nn         # noqa: E402

import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import cola as C              # noqa: E402
import train_cola as TC       # noqa: E402

torch.set_num_threads(4)
B, N, CH, K = 2, 180, 60, 25           # 3 chunks of 60 rows
RESULTS = {}


def say(*a):
    print(*a, flush=True)


def make_data(seed=0, u=0.1, warm=10):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, N, 112, generator=g)
    feats = NL.model_inputs(X, "stream")
    Y = torch.randn(B, N, 2, generator=g) * 1.5 * (torch.rand(B, N, 2, generator=g) < 0.4)
    S = torch.rand(B, N, generator=g) < 0.6
    s = torch.where(S, torch.ones(B, N), torch.full((B, N), u))
    s[:, :warm] = 0.0
    aux = torch.zeros(B, N, dtype=torch.bool)
    aux[:, warm:] = True
    return X, feats, Y, s, aux


def make_models(seed=1, dropout=0.10, gamma=0.0, reader_off=False, up_std=0.0):
    torch.manual_seed(seed)
    model = NL.ResConnectomeAuxiliaryGRU(dropout=dropout)
    ccfg = C.ColaCfg(gamma=gamma, reader_off=reader_off)
    teacher = C.build_teacher(model, ccfg, seed)
    if up_std > 0:
        with torch.no_grad():
            g = torch.Generator().manual_seed(seed + 99)
            teacher.reader.up.weight.copy_(torch.randn(teacher.reader.up.weight.shape, generator=g) * up_std)
    return model, teacher, ccfg


def grads_of(mod):
    return {n: (p.grad.detach().clone() if p.grad is not None else None) for n, p in mod.named_parameters()}


def zero_grads(*mods):
    for m in mods:
        for p in m.parameters():
            p.grad = None


def is_trunk(name):
    return not name.startswith(("head_direct.", "head_p.", "head_delta."))


# ------------------------------------------------------------------------------------------------ 1
def check1():
    X, feats, Y, s, aux = make_data()
    g = torch.Generator().manual_seed(5)
    pred, pl, dl = (torch.randn(B, N, 2, generator=g) for _ in range(3))
    m = torch.randn(B, N, 2, generator=g) * 2.5
    worst = 0.0
    for name, lc in (("trainy", NL.LossCfg()), ("wmse_pearson", NL.LossCfg(lambda_jump=0, lambda_delta=0)),
                     ("wmse", NL.LossCfg(lambda_jump=0, lambda_delta=0, lambda_corr=0)),
                     ("floor0_corr0.3", NL.LossCfg(w_floor=0.0, lambda_corr=0.3))):
        ref, rp = NL.compute_loss(pred, pl, dl, Y, s, lc, None, aux)
        a, ap = C.compute_loss_soft(pred, pl, dl, Y, C.student_targets(Y, m, 1.0), s, lc, aux)
        # the general formula with alpha = 1 (1*yc + 0*clip(m)) as well
        yt = 1.0 * Y.clamp(-2, 2) + 0.0 * m.clamp(-2, 2)
        b, _ = C.compute_loss_soft(pred, pl, dl, Y, yt, s, lc, aux)
        c, cp = C.compute_loss_soft(pred, pl, dl, Y, None, s, lc, aux)          # y_tgt=None: hard target path
        d = max(abs(float(a - ref)), abs(float(b - ref)), abs(float(c - ref)), abs(float(cp["hard_total"] - ref)),
                abs(float(ap["hard_total"] - ref)), *(abs(float(ap[k] - rp[k])) for k in rp),
                *(abs(float(pp["hard_" + k] - rp[k])) for pp in (ap, cp) for k in ("level", "corr")))
        worst = max(worst, d)
        say(f"  [1] {name:15s} NL.compute_loss {float(ref):.9f}  soft(alpha=1) {float(a):.9f}  max|d| {d:.2e}")
        assert d <= 1e-6
    # full TBPTT loop (train mode, dropout, hidden carried): cola student loss vs control loss, chunk by chunk
    model, teacher, ccfg = make_models(up_std=0.1)
    model.train()
    lc = NL.LossCfg()
    torch.manual_seed(123)
    hs = model.zero_hidden(B, "cpu")
    ctrl = []
    with torch.no_grad():
        for c in range(N // CH):
            sl = slice(c * CH, (c + 1) * CH)
            y, p, d_, hs = model.forward_seq(feats[:, sl], hs)
            ctrl.append(float(NL.compute_loss(y, p, d_, Y[:, sl], s[:, sl], lc, None, aux[:, sl])[0]))
        torch.manual_seed(123)
        hs = model.zero_hidden(B, "cpu")
        cl = []
        for c in range(N // CH):
            loss, parts, hs, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, c * CH, (c + 1) * CH,
                                                      hs, 1.0, lc)
            cl.append(float(outs["ls"]))
            assert abs(float(parts["hard_total"]) - float(outs["ls"])) <= 1e-6
            assert abs(float(loss) - float(outs["ls"]) - float(outs["lt"])) <= 1e-5
    d = max(abs(a - b) for a, b in zip(ctrl, cl))
    worst = max(worst, d)
    say(f"  [1] TBPTT 3x60 train-mode: control {['%.7f' % v for v in ctrl]} cola {['%.7f' % v for v in cl]} max|d| {d:.2e}")
    assert d <= 1e-6
    # alpha < 1: independent float64 reference (target soft, all weights and aux on the hard label)
    alpha = 0.5
    yt = C.student_targets(Y, m, alpha)
    got, gp = C.compute_loss_soft(pred, pl, dl, Y, yt, s, lc, aux)
    P, Yh, Tt, Sm = (t.double().numpy() for t in (pred, Y, yt, s))
    yc = np.clip(Yh, -2, 2)
    ref_t = alpha * yc + (1 - alpha) * np.clip(m.double().numpy(), -2, 2)
    assert np.abs(ref_t - Tt).max() < 1e-6
    w = (np.abs(yc) + lc.w_floor) * Sm[..., None]
    lvl = 0.5 * sum((w[..., j] * (P[..., j] - ref_t[..., j]) ** 2).sum() / w[..., j].sum() for j in range(2))
    cr = []
    for j in range(2):
        wc = np.abs(yc[..., j]) * Sm
        mu_t, mu_p = (wc * ref_t[..., j]).sum() / wc.sum(), (wc * P[..., j]).sum() / wc.sum()
        a_, b_ = ref_t[..., j] - mu_t, P[..., j] - mu_p
        cr.append(1 - (wc * a_ * b_).sum() / math.sqrt((wc * a_ * a_).sum() * (wc * b_ * b_).sum()))
    corr = 0.5 * (cr[0] + cr[1])
    hard_ref, hp = NL.compute_loss(pred, pl, dl, Y, s, lc, None, aux)
    dh_ = abs(float(gp["hard_total"]) - float(hard_ref))
    assert dh_ < 1e-6, dh_
    ref_total = lvl + lc.lambda_corr * corr + lc.lambda_jump * float(hp["jump"]) + lc.lambda_delta * float(hp["delta"])
    dl_ = abs(float(gp["level"]) - lvl)
    dc_ = abs(float(gp["corr"]) - corr)
    dt_ = abs(float(got) - ref_total)
    say(f"  [1] alpha=0.5 vs float64 reference: level {float(gp['level']):.7f}/{lvl:.7f} corr {float(gp['corr']):.7f}/"
        f"{corr:.7f} total {float(got):.7f}/{ref_total:.7f} (|d| {dl_:.1e} {dc_:.1e} {dt_:.1e}); aux == hard aux: "
        f"{bool(gp['jump'] == hp['jump'] and gp['delta'] == hp['delta'])}; logged hard_total vs NL.compute_loss |d| {dh_:.1e}")
    assert dl_ < 1e-5 and dc_ < 1e-5 and dt_ < 1e-5
    assert torch.equal(gp["jump"], hp["jump"]) and torch.equal(gp["delta"], hp["delta"])
    # regression (review: train_loss held the soft L_S): the hard-label parts of the soft path == NL.compute_loss
    dhl = abs(float(gp["hard_level"]) - float(hp["level"]))
    dhc = abs(float(gp["hard_corr"]) - float(hp["corr"]))
    assert dhl < 1e-6 and dhc < 1e-6, (dhl, dhc)
    # ... and the trainer's logged values (train_loss / 'loss (level .. corr ..)') are those hard values, chunk by
    # chunk in a TBPTT loop at alpha = 0.5, while soft_* hold the L_S that carries the gradient
    model, teacher, ccfg = make_models(dropout=0.0, up_std=0.1)
    model.train()
    hs = model.zero_hidden(B, "cpu")
    dlog = 0.0
    with torch.no_grad():
        for c in range(N // CH):
            sl = slice(c * CH, (c + 1) * CH)
            yy, pp_, dd, _nh, _z = C.student_forward(model, feats[:, sl], hs)
            ref_l, ref_p = NL.compute_loss(yy, pp_, dd, Y[:, sl], s[:, sl], lc, None, aux[:, sl])
            loss, parts, hs, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, c * CH, (c + 1) * CH,
                                                      hs, 0.5, lc)
            v = TC.chunk_log_values(parts, 0.5)
            assert set(v) == set(TC.LOG_KEYS)
            dlog = max(dlog, abs(v["total"] - float(ref_l)), *(abs(v[k] - float(ref_p[k])) for k in ref_p))
            assert abs(v["soft_total"] - float(outs["ls"])) == 0.0 and abs(v["teacher"] - float(outs["lt"])) == 0.0
            assert abs(v["soft_total"] - v["total"]) > 1e-4          # alpha < 1: soft and hard differ
    assert dlog < 1e-6, dlog
    say(f"  [1] logged train_loss keys at alpha=0.5 == hard-label NL.compute_loss (max|d| {dlog:.1e}; hard_level "
        f"|d| {dhl:.1e}, hard_corr |d| {dhc:.1e}); soft L_S logged separately as soft_*")
    RESULTS[1] = f"max|L_S(alpha=1) - NL.compute_loss| = {worst:.2e}; logged train_loss = hard NL.compute_loss ({dlog:.1e})"


# ------------------------------------------------------------------------------------------------ 2
def check2():
    # (a) RNG isolation of the teacher build
    torch.manual_seed(42)
    _ = NL.ResConnectomeAuxiliaryGRU()
    st_cpu = torch.random.get_rng_state().clone()
    st_cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    t1 = C.build_teacher(_, C.ColaCfg(), 42)
    assert torch.equal(st_cpu, torch.random.get_rng_state()), "teacher build moved the CPU RNG"
    if st_cuda is not None:
        assert all(torch.equal(a, b) for a, b in zip(st_cuda, torch.cuda.get_rng_state_all())), "CUDA RNG moved"
    t2 = C.build_teacher(_, C.ColaCfg(), 42)
    assert NL.params_digest(t1) == NL.params_digest(t2)
    torch.manual_seed(42)
    ref = NL.ResConnectomeAuxiliaryGRU()
    nxt_ref = torch.rand(3)
    torch.manual_seed(42)
    stu = NL.ResConnectomeAuxiliaryGRU()
    C.build_teacher(stu, C.ColaCfg(), 42)
    nxt = torch.rand(3)
    assert NL.params_digest(ref) == NL.params_digest(stu) and torch.equal(nxt_ref, nxt)
    say(f"  [2] teacher build: CPU RNG state unchanged, CUDA RNG unchanged ({st_cuda is not None}), student digest "
        f"{NL.params_digest(stu)} == control, next draw identical")
    # (b) student predictions with and without the teacher (train mode, dropout, 3 TBPTT chunks)
    X, feats, Y, s, aux = make_data()
    for gamma in (0.0, 0.5):
        model, teacher, _c = make_models(gamma=gamma, up_std=0.1)
        model.train()
        lc = NL.LossCfg()
        with torch.no_grad():
            torch.manual_seed(7)
            hs = model.zero_hidden(B, "cpu")
            ctrl = []
            for c in range(N // CH):
                y, _p, _d, hs = model.forward_seq(feats[:, c * CH:(c + 1) * CH], hs)
                ctrl.append(y)
            torch.manual_seed(7)
            hs = model.zero_hidden(B, "cpu")
            for c in range(N // CH):
                _l, _pp, hs, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, c * CH, (c + 1) * CH,
                                                      hs, 0.5, lc)
                assert torch.equal(outs["y"], ctrl[c]), f"student prediction differs in chunk {c} (gamma {gamma})"
    say("  [2] student y bit-identical with/without teacher over 3 train-mode chunks (gamma 0 and 0.5)")
    # (c) autograd: d p_t / d feats_{t+k} == 0 for k >= 1 (whole sequence as one chunk, teacher in the graph)
    model, teacher, _c = make_models(up_std=0.1)
    model.eval()
    lc = NL.LossCfg()
    out = []
    for t in (0, 59, 60, 100, 154, 178):
        f = feats.clone().requires_grad_(True)
        _l, _pp, _h, outs = C.cola_chunk_loss(model, teacher, f, f, Y, s, aux, 0, N, model.zero_hidden(B, "cpu"),
                                              0.5, lc)
        outs["y"][:, t].sum().backward()
        g = f.grad.abs().sum(dim=(0, 2))
        fut = float(g[t + 1:].abs().max()) if t + 1 < N else 0.0
        assert fut == 0.0, (t, fut)
        assert float(g[t]) > 0
        out.append((t, fut, float(g[: t + 1].sum())))
    say(f"  [2] autograd max|d p_t/d feats_(t+k>=1)| per t: {[(t, fz) for t, fz, _ in out]} (past grads > 0)")
    # (d) perturb raw x at t+k, rebuild features (NL.model_inputs), chunked loop: rows <= t unchanged bit for bit
    t = 59
    res = {}
    with torch.no_grad():
        def run(Xp):
            fp = NL.model_inputs(Xp, "stream")
            hs = model.zero_hidden(B, "cpu")
            ys = []
            for c in range(N // CH):
                _l, _pp, hs, outs = C.cola_chunk_loss(model, teacher, fp, fp, Y, s, aux, c * CH, (c + 1) * CH, hs,
                                                      0.5, lc)
                ys.append(outs["y"])
            return torch.cat(ys, 1)
        y0 = run(X)
        for k in (1, 2, 25, 26, 60):
            X2 = X.clone()
            X2[:, t + k] += 1.0
            y2 = run(X2)
            res[k] = (float((y2[:, : t + 1] - y0[:, : t + 1]).abs().max()), float((y2[:, t + k] - y0[:, t + k]).abs().max()))
            assert res[k][0] == 0.0 and res[k][1] > 0
    say(f"  [2] raw-x perturbation at t+k (t={t}): max|dp| rows<=t / row t+k: "
        + ", ".join(f"k={k}: {a:.1e}/{b:.1e}" for k, (a, b) in res.items()))
    RESULTS[2] = "bit-identical student y; d p_t/d x_(t+k>=1) == 0 exactly (autograd + perturbation)"


# ------------------------------------------------------------------------------------------------ 3
def check3():
    model, teacher, _c = make_models(up_std=0.1)
    g = torch.Generator().manual_seed(3)
    z = torch.randn(B, N, 128, generator=g)
    tx0 = torch.randn(B, N, 336, generator=g)
    rows = {}
    for t in (0, 30, 59, 60, 119, 150, 154, 155, 170, 179):
        c0 = (t // CH) * CH
        c1 = c0 + CH
        tx = tx0.clone().requires_grad_(True)
        m = teacher(z[:, c0:c1], tx, c0, c1)
        m[:, t - c0].sum().backward()
        gr = tx.grad if tx.grad is not None else torch.zeros_like(tx)
        per_row = gr[..., :224].abs().sum(dim=(0, 2))
        assert float(gr[..., 224:].abs().max()) == 0.0, "teacher reads the x-EMA columns"
        inside = list(range(t + 1, min(t + K, N - 1) + 1))
        outside = [r for r in range(N) if r not in inside]
        nz_in = int((per_row[inside] > 0).sum()) if inside else 0
        max_out = float(per_row[outside].max()) if outside else 0.0
        assert nz_in == len(inside), (t, nz_in, len(inside))
        assert max_out == 0.0, (t, max_out)
        rows[t] = (nz_in, max_out)
    say("  [3] t: (#nonzero rows in t+1..t+25 within the sequence, max|grad| elsewhere) -> "
        + ", ".join(f"{t}: {a}/{b:.0e}" for t, (a, b) in rows.items()))
    RESULTS[3] = "teacher row t depends on exactly rows t+1..t+25 (all 25 nonzero, incl. across chunk edges); 0 elsewhere"


# ------------------------------------------------------------------------------------------------ 4
def check4():
    model, teacher, _c = make_models(up_std=0.1)
    g = torch.Generator().manual_seed(4)
    z = torch.randn(B, N, 128, generator=g)
    tx = torch.randn(B, N, 336, generator=g)
    with torch.no_grad():
        full = teacher(z, tx, 0, N)
        chunked = torch.cat([teacher(z[:, c0:c0 + CH], tx, c0, c0 + CH) for c0 in range(0, N, CH)], 1)
        uneven = torch.cat([teacher(z[:, a:b], tx, a, b) for a, b in ((0, 17), (17, 100), (100, 161), (161, 180))], 1)
        naive = []
        for t in range(N):
            U = torch.zeros(B, K, 225)
            for k in range(1, K + 1):
                r = t + k
                if r < N:
                    U[:, k - 1, :224] = tx[:, r, :224]
                    U[:, k - 1, 224] = 1.0
            naive.append(teacher.head(z[:, t:t + 1] + teacher.reader(U)))
        naive = torch.cat(naive, 1)
    d_cf = float((chunked - full).abs().max())
    d_uf = float((uneven - full).abs().max())
    d_nf = float((naive - full).abs().max())
    d_last = float((chunked[:, -K:] - naive[:, -K:]).abs().max())
    edge = [59, 119]
    d_edge = float((chunked[:, edge] - naive[:, edge]).abs().max())
    say(f"  [4] max|chunked(3x60) - whole| {d_cf:.2e}, |uneven chunks - whole| {d_uf:.2e}, |naive per-row - whole| "
        f"{d_nf:.2e}, last 25 rows |chunked - naive| {d_last:.2e}, chunk-edge rows 59/119 |chunked - naive| {d_edge:.2e}")
    assert max(d_cf, d_uf, d_nf, d_last, d_edge) < 1e-5
    # the window itself: exact rows and valid flags (pure indexing, must be exact)
    U = teacher.window(tx, 120, 180)
    assert U.shape == (B, 60 + K - 1, 225)
    assert torch.equal(U[:, :59, :224], tx[:, 121:180, :224]) and bool((U[:, :59, 224] == 1).all())
    assert bool((U[:, 59:] == 0).all())
    U = teacher.window(tx, 0, 60)
    assert torch.equal(U[:, :, :224], tx[:, 1:85, :224]) and bool((U[:, :, 224] == 1).all())
    # the matmul formulation of the dilated convs == F.conv1d (the sketch's formulation), with random Up
    with torch.no_grad():
        Uw = teacher.window(tx, 60, 120)
        d_conv = float((teacher.reader(Uw) - teacher.reader.forward_conv_reference(Uw)).abs().max())
    say(f"  [4] reader matmul form vs F.conv1d reference: max|d| {d_conv:.2e}")
    assert d_conv < 1e-5
    RESULTS[4] = (f"chunked == whole == naive (max|d| {max(d_cf, d_uf, d_nf):.1e}); windows exact; valid=0 padding "
                  f"past the end; matmul reader == conv1d reader ({d_conv:.1e})")


# ------------------------------------------------------------------------------------------------ 5
def _tiny_train(model, teacher, ccfg, steps=2, seed=0):
    """a couple of CPU optimizer steps on random tensors (only to obtain non-empty optimizer / EMA state)."""
    cfg = TL.TrainCfg(epochs=1, batch=B, chunk=CH, amp=False)
    dev = torch.device("cpu")
    log = lambda *a: None   # noqa: E731
    opt, plists, _ = TC.build_optimizer_cola(model, teacher, cfg, ccfg, dev, log)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(10, cfg.warmup_frac, cfg.lr_floor, cfg.sched))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ema = NL.ModelEMA(model, cfg.ema_decay)
    X, feats, Y, s, aux = make_data(seed)
    model.train()
    hs = model.zero_hidden(B, "cpu")
    norms = []
    for c in range(steps):
        c0 = (c % (N // CH)) * CH
        opt.zero_grad(set_to_none=True)
        loss, parts, nhs, _ = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, c0, c0 + CH, hs, 0.75,
                                                NL.LossCfg())
        norms.append(TC.optimizer_step_cola(loss, opt, scaler, sched, plists, cfg.clip)["norms"])
        ema.update(c)
        hs = [h.detach() for h in nhs]
    return cfg, opt, plists, sched, scaler, ema, norms


def check5(outdir: Path):
    model, teacher, ccfg = make_models(up_std=0.0)
    cfg, opt, plists, sched, scaler, ema, _ = _tiny_train(model, teacher, ccfg)
    run = NL.RunDir("cola_test5", outdir)
    run.log("test_cola check 5")
    sp, tp = TC.save_ckpt_cola(run, 1, 2, model, ema, teacher, opt, sched, scaler, ccfg,
                               dict(script="test_cola.py", eval_wp=0.5, metrics=dict(wp=0.5, teacher_wp=0.6),
                                    config=asdict(cfg), loss_cfg=asdict(NL.LossCfg())))
    ck = torch.load(sp, map_location="cpu", weights_only=False)
    fresh = NL.ResConnectomeAuxiliaryGRU(**{k: v for k, v in ck["arch"].items()})
    assert set(ck["model_state_dict"]) == set(fresh.state_dict()), "state_dict keys differ from the student class"
    fresh.load_state_dict(ck["model_state_dict"], strict=True)
    assert NL.params_digest(fresh) == NL.params_digest(model)
    m_raw, _ck, meta_raw = NL.load_checkpoint(sp, weights="raw")
    m_ema, _ck, meta_ema = NL.load_checkpoint(sp, weights="ema")
    assert NL.params_digest(m_raw) == NL.params_digest(model)
    ema_model = NL.ResConnectomeAuxiliaryGRU()
    ema.apply_to(ema_model)
    assert NL.params_digest(m_ema) == NL.params_digest(ema_model)
    assert NL.params_digest(m_ema) != NL.params_digest(model)
    # ft_valid.py --init path: trainloop.build_optimizer(load_opt=True) on the student-only optimizer state
    m_ft, ck_ft, _m = NL.load_checkpoint(sp, weights="auto")
    opt_ft, _p, info_ft = TL.build_optimizer(m_ft, TL.TrainCfg(lr=2e-4), torch.device("cpu"), ck_ft, True, lambda *a: None)
    assert info_ft["loaded_optimizer_state"] and info_ft["loaded_adam_step"] == 2.0
    for p_new, p_old in zip(m_ft.parameters(), model.parameters()):
        assert torch.equal(opt_ft.state[p_new]["exp_avg"], opt.state[p_old]["exp_avg"])
    # teacher file + resume (2-group optimizer)
    tk = torch.load(tp, map_location="cpu", weights_only=False)
    t2 = C.CoTeacher(**{k: v for k, v in tk["teacher_arch"].items() if k != "dilations"})
    t2.load_state_dict(tk["teacher_state_dict"], strict=True)
    assert NL.params_digest(t2) == NL.params_digest(teacher)
    assert TC.teacher_path_for(sp) == tp
    m3 = NL.ResConnectomeAuxiliaryGRU()
    t3 = C.build_teacher(m3, ccfg, 1)
    opt3, _pl, _i = TC.build_optimizer_cola(m3, t3, cfg, ccfg, torch.device("cpu"), lambda *a: None)
    opt3.load_state_dict(ck["cola_optimizer_state_dict"])
    assert len(opt3.param_groups) == 2 and opt3.param_groups[1]["lr"] == opt.param_groups[1]["lr"]
    say(f"  [5] {sp.name}: {len(ck['model_state_dict'])} tensors, strict load OK; NL.load_checkpoint raw "
        f"({meta_raw['format']}, {meta_raw['weights_used']}) + EMA ({meta_ema['weights_used']}) OK; "
        f"trainloop.build_optimizer(load_opt) adam step {info_ft['loaded_adam_step']}; teacher file {tp.name} strict "
        f"load OK; 2-group optimizer state reloads")
    RESULTS[5] = f"strict load OK ({len(ck['model_state_dict'])} tensors), load_checkpoint raw+EMA OK, ft_valid optimizer path OK"


# ------------------------------------------------------------------------------------------------ 6
def check6():
    X, feats, Y, s, aux = make_data()
    lc = NL.LossCfg()

    def one(model, teacher, which):
        zero_grads(model, teacher)
        loss, parts, _h, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, 60, 120,
                                                  model.zero_hidden(B, "cpu"), 0.5, lc)
        {"lt": outs["lt"], "ls": outs["ls"], "total": loss}[which].backward()
        return grads_of(model), grads_of(teacher), outs

    # gamma = 0 (A1)
    model, teacher, _c = make_models(dropout=0.0, gamma=0.0, up_std=0.1)
    model.train()
    gs, gt, _ = one(model, teacher, "lt")
    trunk_from_lt = max((float(g.abs().max()) if g is not None else 0.0) for g in gs.values())
    assert trunk_from_lt == 0.0
    assert all(g is not None and float(g.abs().max()) > 0 for n, g in gt.items()), "teacher params without gradient"
    gs_ls, gt_ls, _ = one(model, teacher, "ls")
    assert all(g is None for g in gt_ls.values()), "teacher received gradient from L_S"
    gs_tot, _gt, _ = one(model, teacher, "total")
    same = all((a is None and b is None) or torch.equal(a, b) for a, b in zip(gs_ls.values(), gs_tot.values()))
    assert same, "student gradient of L_S + L_T != gradient of L_S under stop-gradient"
    # gamma = 0.5 (A2): trunk gradient from L_T == 0.5 x the unscaled one; student heads get none
    model, teacher, _c = make_models(dropout=0.0, gamma=0.5, up_std=0.1)
    model.train()
    gs_half, _gt, _ = one(model, teacher, "lt")
    zero_grads(model, teacher)
    y, p, d, _nh, z = C.student_forward(model, feats[:, 60:120], model.zero_hidden(B, "cpu"))
    m_ref = teacher.head(z + teacher.future(feats, 60, 120))          # no gradient routing at all
    C.teacher_loss(m_ref, Y[:, 60:120], s[:, 60:120], lc)[0].backward()
    gs_full = grads_of(model)
    worst, nz = 0.0, 0
    for n in gs_full:
        a, b = gs_half[n], gs_full[n]
        if not is_trunk(n):
            assert a is None and b is None, n
            continue
        worst = max(worst, float((a - 0.5 * b).abs().max()))
        nz += int(float(b.abs().max()) > 0)
    assert worst <= 1e-7 and nz > 10, (worst, nz)
    # reader off (A0)
    model, teacher, _c = make_models(dropout=0.0, gamma=0.0, reader_off=True, up_std=0.1)
    model.train()
    gs_r, gt_r, outs = one(model, teacher, "lt")
    rd = [g for n, g in gt_r.items() if n.startswith("reader.")]
    assert all(g is None for g in rd), "reader got gradient with --reader-off"
    assert all(gt_r[n] is not None for n in gt_r if n.startswith("head."))
    with torch.no_grad():
        assert torch.equal(outs["m"], teacher.head(outs["z"].detach()))
    # the training path (forward_with_loss, eager core) == teacher.forward + teacher_loss
    model, teacher, _c = make_models(dropout=0.0, gamma=0.5, up_std=0.1)
    with torch.no_grad():
        _y, _p, _d, _nh, z = C.student_forward(model, feats[:, 60:120], model.zero_hidden(B, "cpu"))
        m1, lt1, lv1, lc1 = teacher.forward_with_loss(z, feats, 60, 120, Y[:, 60:120], s[:, 60:120], lc)
        m2 = teacher(z, feats, 60, 120)
        lt2, tp2 = C.teacher_loss(m2, Y[:, 60:120], s[:, 60:120], lc)
    assert torch.equal(m1, m2) and torch.equal(lt1, lt2) and torch.equal(lv1, tp2["level"]) and torch.equal(lc1, tp2["corr"])
    say(f"  [6] gamma=0: max|trunk grad from L_T| {trunk_from_lt:.1e}, teacher grads from L_S: none, "
        f"grad(L_S+L_T) == grad(L_S) on the student: {same}; gamma=0.5: max|g - 0.5*g_unscaled| {worst:.1e} over "
        f"{nz} nonzero trunk tensors, student heads untouched; reader-off: {len(rd)} reader tensors without grad, "
        f"m == head_T(sg(z)) exactly; forward_with_loss == forward + teacher_loss exactly")
    RESULTS[6] = f"A1 trunk grad from L_T = 0; A2 = 0.5x exactly (max|d| {worst:.1e}); A0 reader grads None, m == head_T(sg z)"


# ------------------------------------------------------------------------------------------------ 7
def check7():
    R, af = 400, 0.5
    vals = [C.alpha_at(t, R, af) for t in range(0, 2 * R)]
    assert vals[0] == 1.0 and vals[R] == af and vals[-1] == af and C.alpha_at(10 ** 7, R, af) == af
    diffs = np.diff(vals[: R + 1])
    assert np.allclose(diffs, -(1 - af) / R, atol=1e-12)
    assert C.alpha_at(R // 2, R, af) == 0.75 and C.alpha_at(R // 4, R, 0.3) == 1.0 - 0.7 * 0.25
    assert C.alpha_at(0, 0, 0.5) == 0.5 and C.alpha_at(0, R, 1.0) == 1.0 and C.alpha_at(R, R, 0.3) == 0.3
    # trainer formula: ramp over alpha_ramp_epochs * batches * chunks optimizer steps
    nb, ch = 332, 20
    ramp = int(round(1.0 * nb * ch))
    say(f"  [7] alpha(0)={vals[0]} alpha({R // 2})={vals[R // 2]} alpha({R})={vals[R]} alpha({2 * R - 1})={vals[-1]}; "
        f"constant slope {diffs.mean():.6f} (= -{(1 - af) / R:.6f}); pilot ramp = {ramp} steps (1 epoch of 332x20)")
    RESULTS[7] = "1 at step 0, alpha_final after the ramp, linear in between"


# ------------------------------------------------------------------------------------------------ 8
def check8():
    # (a) clip_groups on synthetic gradients: a big group is clipped to 1, a small group is NOT shrunk
    g = torch.Generator().manual_seed(8)
    A = [nn.Parameter(torch.zeros(50)) for _ in range(3)]
    Bp = [nn.Parameter(torch.zeros(20)) for _ in range(2)]
    for p in A:
        p.grad = torch.randn(50, generator=g) * 20
    for p in Bp:
        p.grad = torch.randn(20, generator=g) * 0.03
    nb_before = float(torch.norm(torch.stack([p.grad.norm() for p in Bp])))
    pre_syn = TC.clip_groups([A, Bp], 1.0)
    na = float(torch.norm(torch.stack([p.grad.norm() for p in A])))
    nb_ = float(torch.norm(torch.stack([p.grad.norm() for p in Bp])))
    assert na <= 1.0 + 1e-5 and abs(nb_ - nb_before) < 1e-7 and pre_syn[0] > 1.0
    # (b) optimizer_step_cola on the real student + teacher (CPU, GradScaler disabled, loss x1000)
    model, teacher, ccfg = make_models(up_std=0.1)
    cfg = TL.TrainCfg(epochs=1, batch=B, chunk=CH, amp=False)
    opt, plists, _ = TC.build_optimizer_cola(model, teacher, cfg, ccfg, torch.device("cpu"), lambda *a: None)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(100, 0.05, 0.03, "cosine"))
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    X, feats, Y, s, aux = make_data()
    model.train()
    rows = []
    for step in range(3):
        opt.zero_grad(set_to_none=True)
        loss, parts, _h, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, 60, 120,
                                                  model.zero_hidden(B, "cpu"), 0.5, NL.LossCfg())
        r = TC.optimizer_step_cola(loss * 1000.0, opt, scaler, sched, plists, 1.0)
        pre = r["norms"]
        assert r["finite"] == [True, True] and not r["skipped"]
        post = [float(torch.norm(torch.stack([p.grad.norm() for p in ps if p.grad is not None]))) for ps in plists]
        rows.append((pre, post))
        assert pre[0] > 1.0 and pre[1] > 1.0 and post[0] <= 1.0 + 1e-4 and post[1] <= 1.0 + 1e-4
    lr0, lr1 = (gr["lr"] for gr in opt.param_groups)
    assert abs(lr1 / lr0 - ccfg.teacher_lr / cfg.lr) < 1e-9
    # (c) dry-run guard
    TC.FORWARD_ONLY = True
    try:
        TC.optimizer_step_cola(loss, opt, scaler, sched, plists, 1.0)
        raise AssertionError("FORWARD_ONLY guard did not trigger")
    except RuntimeError:
        pass
    finally:
        TC.FORWARD_ONLY = False
    say(f"  [8] synthetic: big group {pre_syn[0]:.2f} -> {na:.6f}, small group {nb_before:.6f} -> {nb_:.6f} "
        f"(not shrunk); real step (pre -> post) student/teacher: "
        + "; ".join(f"{a[0]:.1f}/{a[1]:.1f} -> {b[0]:.6f}/{b[1]:.6f}" for a, b in rows)
        + f"; lr ratio teacher/student {lr1 / lr0:.4f}; FORWARD_ONLY guard raises")
    # (d) regression (review: grad-norm means became nan/inf on GradScaler skips; teacher-only overflows unlogged):
    # enabled GradScaler on CPU, one normal step then a TEACHER-ONLY overflow (gamma 0: L_S + 1e38 * L_T)
    model, teacher, ccfg = make_models(up_std=0.1)
    opt, plists, _ = TC.build_optimizer_cola(model, teacher, cfg, ccfg, torch.device("cpu"), lambda *a: None)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(100, 0.05, 0.03, "cosine"))
    scaler = torch.amp.GradScaler("cpu", init_scale=2.0 ** 16)
    stats = TC.StepStats()
    model.train()
    res = []
    for mult in (1.0, 1e38):
        opt.zero_grad(set_to_none=True)
        _l, _p, _h, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s, aux, 60, 120,
                                             model.zero_hidden(B, "cpu"), 0.5, NL.LossCfg())
        snap = [p.detach().clone() for p in list(model.parameters()) + list(teacher.parameters())]
        sc0, lr_0, ls0 = scaler.get_scale(), [g_["lr"] for g_ in opt.param_groups], sched.last_epoch
        r = TC.optimizer_step_cola(outs["ls"] + mult * outs["lt"], opt, scaler, sched, plists, 1.0)
        moved = any(not torch.equal(a, b) for a, b in zip(snap, list(model.parameters()) + list(teacher.parameters())))
        res.append((r, moved, sc0, scaler.get_scale(), sched.last_epoch - ls0))
        stats.add(r)
    (r1, mv1, *_), (r2, mv2, sc_a, sc_b, dls2) = res
    assert r1["finite"] == [True, True] and not r1["skipped"] and mv1
    assert r2["finite"] == [True, False] and r2["skipped"] and not mv2 and sc_b == sc_a / 2 and dls2 == 0, (r2, mv2)
    sm = stats.summary()
    assert sm["optimizer_steps"] == 2 and sm["steps_skipped"] == 1
    assert sm["nonfinite_grad_steps"] == dict(student_only=0, teacher_only=1, both=0), sm
    assert math.isfinite(sm["mean_grad_norm_student"]) and math.isfinite(sm["mean_grad_norm_teacher"])
    assert abs(sm["mean_grad_norm_student"] - 0.5 * (r1["norms"][0] + r2["norms"][0])) < 1e-6 * r1["norms"][0]
    assert sm["mean_grad_norm_teacher"] == r1["norms"][1]                # the overflow step is excluded
    st2 = TC.StepStats()                                                  # classification + empty epoch
    assert st2.summary()["mean_grad_norm_student"] is None
    for fin in ([False, True], [False, False], [True, True]):
        st2.add(dict(norms=[float("inf") if not f else 2.0 for f in fin], finite=fin, skipped=not all(fin)))
    assert st2.summary()["nonfinite_grad_steps"] == dict(student_only=1, teacher_only=0, both=1)
    assert st2.summary()["mean_grad_norm_student"] == 2.0 and st2.summary()["steps_skipped"] == 2
    say(f"  [8] GradScaler (CPU, enabled) teacher-only overflow: finite {r2['finite']}, skipped {r2['skipped']}, "
        f"no param moved, scale {sc_a:g} -> {sc_b:g}, no LR step; StepStats: {stats.line()}")
    RESULTS[8] = ("per-group post-clip norms <= 1.0 independently; same schedule shape; dry-run guard OK; "
                  "overflow steps excluded from grad-norm means and counted per group")


# ------------------------------------------------------------------------------------------------ G (GPU, optional)
def checkG():
    """CUDA-graph teacher (TeacherGraphRunner) vs the eager teacher over 3 TBPTT chunks (incl. the zero-padded last
    window) with in-place parameter changes in between (as an optimizer step would do) and a second batch size;
    arms A1, A2, A0. Loss, L_S, L_T and m must be bitwise equal; every student and teacher gradient must be bitwise
    equal or within REL_TOL (cuBLAS may reduce a weight-gradient GEMM in a different order inside a capture: isolated
    1-ulp fp16 differences). Random tensors, fp16 autocast, forward + backward only (no optimizer)."""
    if not torch.cuda.is_available() or os.environ.get("COLA_TEST_NO_GPU"):
        say("  [G] skipped (no CUDA)")
        RESULTS["G"] = "skipped (no CUDA)"
        return
    dev = torch.device("cuda")
    NL.seed_everything(0)                        # the training-time deterministic flags
    lc = NL.LossCfg()
    Bg, Ng, CHg = 4, 3000, 1000
    g = torch.Generator().manual_seed(11)
    X = torch.randn(Bg, Ng, 112, generator=g)
    Y = (torch.randn(Bg, Ng, 2, generator=g) * 1.5 * (torch.rand(Bg, Ng, 2, generator=g) < 0.4)).to(dev)
    s_ = torch.ones(Bg, Ng)
    s_[:, :99] = 0
    s_, X = s_.to(dev), X.to(dev)
    aux = s_ > 0
    feats = NL.model_inputs(X, "stream")
    summary = []
    tol = C.TeacherGraphRunner.REL_TOL
    for arm in (dict(gamma=0.0), dict(gamma=0.5), dict(reader_off=True)):
        model, teacher, _c = make_models(dropout=0.10, up_std=0.05, **arm)
        model.to(dev).train()
        teacher.to(dev)
        runner = C.TeacherGraphRunner(teacher, C.teacher_loss_cfg(lc), log=lambda *a: None)
        assert runner.precapture([Bg, 3], CHg, dev, amp=True, dtype=torch.float16)
        worst, n_eq, n_cmp = 0.0, 0, 0
        for bsz, c in ((Bg, 0), (Bg, 1), (Bg, 2), (3, 1)):
            res = {}
            for mode in ("eager", "graph"):
                teacher.graph_runner = runner if mode == "graph" else None
                zero_grads(model, teacher)
                torch.manual_seed(100 + c)
                with torch.autocast("cuda", dtype=torch.float16):
                    loss, parts, _nh, outs = C.cola_chunk_loss(model, teacher, feats[:bsz], feats[:bsz], Y[:bsz],
                                                               s_[:bsz], aux[:bsz], c * CHg, (c + 1) * CHg,
                                                               model.zero_hidden(bsz, dev), 0.5, lc)
                (loss * 1024.0).backward()
                gr = [p.grad.detach().clone() if p.grad is not None else None
                      for p in list(model.parameters()) + list(teacher.parameters())]
                res[mode] = ([loss.detach().clone(), outs["ls"].detach().clone(), outs["lt"].detach().clone(),
                              outs["m"].detach().clone()], gr)
            (oe, ge), (og, gg) = res["eager"], res["graph"]
            assert all(torch.equal(a, b) for a, b in zip(oe, og)), (arm, bsz, c, [float((a.float() - b.float()).abs().max()) for a, b in zip(oe, og)])
            cmp = C.compare_tensors(ge, gg)
            assert cmp["none_mismatch"] == 0 and cmp["max_rel_diff"] <= tol, (arm, bsz, c, cmp)
            worst = max(worst, cmp["max_rel_diff"])
            n_eq += cmp["n_bitwise_equal"]
            n_cmp += cmp["n_compared"]
            with torch.no_grad():                # in-place update, like an optimizer step
                for p in list(model.parameters()) + list(teacher.parameters()):
                    p.add_(1e-3 * torch.randn_like(p))
        teacher.graph_runner = None
        assert not runner.disabled and len(runner.verified) == 2, runner.verified
        assert runner.calls["graphed"] == 4 and runner.calls["eager"] == 0 and len(runner.graphs) == 2, runner.calls
        # a shape without a graph, and no_grad, both fall back to the eager core
        teacher.graph_runner = runner
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            C.cola_chunk_loss(model, teacher, feats[:2], feats[:2], Y[:2], s_[:2], aux[:2], 0, CHg,
                              model.zero_hidden(2, dev), 0.5, lc)
        with torch.autocast("cuda", dtype=torch.float16):
            C.cola_chunk_loss(model, teacher, feats[:2], feats[:2], Y[:2], s_[:2], aux[:2], 0, CHg,
                              model.zero_hidden(2, dev), 0.5, lc)
        teacher.graph_runner = None
        assert runner.calls["eager"] == 2, runner.calls
        assert len(runner.miss_keys) == 1, runner.miss_keys          # only the grad-enabled shape miss is recorded
        v = runner.verified
        summary.append(f"{_c.arm}: capture {[x['capture_seconds'] for x in v]}s, capture-check max rel "
                       f"{max(x['max_rel_diff'] for x in v):.1e} (outputs bitwise {all(x['outputs_bitwise_equal'] for x in v)}); "
                       f"4 chunks: outputs bitwise equal, grads bitwise {n_eq}/{n_cmp}, max rel {worst:.1e}")
    say("  [G] CUDA-graph vs eager teacher (3 chunks + batch-size change, params changed in place between chunks): "
        + "; ".join(summary))
    RESULTS["G"] = f"CUDA-graph teacher == eager: outputs bitwise, gradients within {tol:g} relative (A1, A2, A0)"


def checkG2():
    """Regression (review: the graph key ignored h's dtype, so an fp16 z (--block plain --no-out-norm) ran through a
    graph captured and verified for fp32 h). (a) probe_z_dtype: fp32 z with out_norm, fp16 without, RNG states and
    train mode untouched; (b) an fp16 h on an fp32-captured runner falls back to the eager core (recorded miss);
    (c) a runner precaptured with h_dtype = probe_z_dtype for the plain/no-out-norm model is used for that model's
    chunks and matches the eager teacher (outputs bitwise, grads within REL_TOL). Random tensors, no optimizer."""
    if not torch.cuda.is_available() or os.environ.get("COLA_TEST_NO_GPU"):
        say("  [G2] skipped (no CUDA)")
        RESULTS["G2"] = "skipped (no CUDA)"
        return
    dev = torch.device("cuda")
    NL.seed_everything(0)
    lc = NL.LossCfg()
    Bg, Ng, CHg = 3, 2000, 1000
    g = torch.Generator().manual_seed(12)
    X = torch.randn(Bg, Ng, 112, generator=g).to(dev)
    Y = (torch.randn(Bg, Ng, 2, generator=g) * 1.5).to(dev)
    s_ = torch.ones(Bg, Ng, device=dev)
    s_[:, :99] = 0
    aux = s_ > 0
    feats = NL.model_inputs(X, "stream")
    dts = {}
    for name, kw in (("default", {}), ("plain_noout", dict(block="plain", use_out_norm=False))):
        torch.manual_seed(1)
        model = NL.ResConnectomeAuxiliaryGRU(dropout=0.10, **kw).to(dev).train()
        st_c, st_g = torch.random.get_rng_state().clone(), torch.cuda.get_rng_state().clone()
        dg = NL.params_digest(model)
        dts[name] = C.probe_z_dtype(model, dev, amp=True)
        assert model.training and NL.params_digest(model) == dg
        assert torch.equal(st_c, torch.random.get_rng_state()) and torch.equal(st_g, torch.cuda.get_rng_state())
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            zc, _ = model.backbone(feats[:, :CHg], model.zero_hidden(Bg, dev))
        # default arch: z already contiguous, so the teacher's h.contiguous() is a no-op on the pilot path
        assert zc.is_contiguous() == (name == "default"), (name, zc.stride())
    assert dts == dict(default=torch.float32, plain_noout=torch.float16), dts
    # (b) + (c) with the plain / no-out-norm student (z fp16 under autocast)
    torch.manual_seed(1)
    model = NL.ResConnectomeAuxiliaryGRU(dropout=0.10, block="plain", use_out_norm=False).to(dev).train()
    teacher = C.build_teacher(model, C.ColaCfg(), 1).to(dev)
    with torch.no_grad():
        teacher.reader.up.weight.normal_(0, 0.3)
    r32 = C.TeacherGraphRunner(teacher, C.teacher_loss_cfg(lc))
    assert r32.precapture([Bg], CHg, dev, amp=True, dtype=torch.float16)           # h float32 (old behaviour)
    r16 = C.TeacherGraphRunner(teacher, C.teacher_loss_cfg(lc))
    assert r16.precapture([Bg], CHg, dev, amp=True, dtype=torch.float16, h_dtype=dts["plain_noout"])
    res = {}
    for mode, rn in (("eager", None), ("r32", r32), ("r16", r16)):
        teacher.graph_runner = rn
        zero_grads(model, teacher)
        torch.manual_seed(5)
        with torch.autocast("cuda", dtype=torch.float16):
            loss, parts, _nh, outs = C.cola_chunk_loss(model, teacher, feats, feats, Y, s_, aux, CHg, 2 * CHg,
                                                       model.zero_hidden(Bg, dev), 0.5, lc)
        assert outs["z"].dtype == torch.float16
        (loss * 1024.0).backward()
        res[mode] = ([loss.detach().clone(), outs["lt"].detach().clone(), outs["m"].detach().clone()],
                     [p.grad.detach().clone() if p.grad is not None else None
                      for p in list(model.parameters()) + list(teacher.parameters())])
    teacher.graph_runner = None
    assert r32.calls == dict(graphed=0, eager=1) and len(r32.miss_keys) == 1, (r32.calls, r32.miss_keys)
    assert r16.calls == dict(graphed=1, eager=0) and not r16.miss_keys, (r16.calls, r16.miss_keys)
    (oe, ge), (og, gg) = res["eager"], res["r16"]
    assert all(torch.equal(a, b) for a, b in zip(oe, og)), [float((a.float() - b.float()).abs().max()) for a, b in zip(oe, og)]
    cmp = C.compare_tensors(ge, gg)
    assert cmp["none_mismatch"] == 0 and cmp["max_rel_diff"] <= C.TeacherGraphRunner.REL_TOL, cmp
    assert all(torch.equal(a, b) for a, b in zip(oe, res["r32"][0]))                 # fp32-graph runner -> eager
    say(f"  [G2] z dtype under autocast: {dts}; RNG + mode untouched by the probe; fp16 h on an fp32-captured graph "
        f"-> eager ({r32.calls}, miss recorded); fp16-captured graph used ({r16.calls}): outputs bitwise == eager, "
        f"grads bitwise {cmp['n_bitwise_equal']}/{cmp['n_compared']}, max rel {cmp['max_rel_diff']:.1e}")
    RESULTS["G2"] = "graph key includes dtypes; fp16-z models get an fp16-captured graph that matches eager"


def main():
    outdir_env = os.environ.get("COLA_TEST_DIR")
    outdir = Path(tempfile.mkdtemp(prefix="cola_test_", dir=outdir_env)) if outdir_env else Path(tempfile.mkdtemp(prefix="cola_test_"))
    say(f"torch {torch.__version__}; K={K} dilations {C.dilations_for_K(K)}; B={B} N={N} chunk={CH}; scratch {outdir}")
    m, t, _c = make_models()
    say(f"student params {C.n_params(m):,}; teacher params {C.n_params(t):,} (reader {C.n_params(t.reader):,}, head "
        f"{C.n_params(t.head):,})")
    assert C.dilations_for_K(25) == (1, 2, 4, 8, 9)
    try:
        for i, fn in enumerate((check1, check2, check3, check4, lambda: check5(outdir), check6, check7, check8), 1):
            say(f"P0 check {i}:")
            fn()
            say(f"  -> PASS")
        say("extra check G (GPU, CUDA-graph teacher):")
        checkG()
        say("  -> PASS")
        say("extra check G2 (GPU, CUDA-graph key dtypes / z dtype probe):")
        checkG2()
        say("  -> PASS")
    finally:
        shutil.rmtree(outdir, ignore_errors=True)
    say("SUMMARY")
    for k in sorted(RESULTS, key=str):
        say(f"  {k}: PASS  {RESULTS[k]}")
    say("ALL P0 CHECKS (1-8) PASSED")


if __name__ == "__main__":
    main()
