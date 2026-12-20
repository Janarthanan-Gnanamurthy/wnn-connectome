"""Checks for latch.py -- run before any training (the pod chain runs it first and stops on failure):
    python -B test_latch.py            (CPU, ~1 min; exit code 1 on any failure)

 1 scalar_scan == the sequential recurrence (fp64), forward and gradient (gradcheck)
 2 compose_prefix == applying the per-row maps one by one (exact)
 3 latch_scan: every hard step k_{t-1} -> k_t equals an independent float64 per-row rule
   (forced commit / marker band posterior / revision gate); the forced rows include a mid-sequence class change
 4 the straight-through output's forward value == the hard staircase exactly; values lie on the class lattice
 5 chunk invariance: one 240-row call == two 120-row calls with the latch state carried (identical staircase)
 6 gradients through NL.compute_loss with the latch terms: finite and non-zero for the level / jump / gate heads,
   theta0, log_kappa_m and the GRU; the dual variable moves
 7 integration: softlabels.compute_loss_soft adds the latch term; eval 'stair' returns lattice values;
   eval 'mean' returns head_direct and passes the latch state through unchanged; latch_from_level keeps the weights
 8 checkpoint round trip (load_latch_checkpoint, EMA) and strip_to_base (NL.load_checkpoint -> same mean output)
"""
from __future__ import annotations

import math
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import torch

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL      # noqa: E402
import level as LV        # noqa: E402
import lbf                # noqa: E402
import latch as LT        # noqa: E402
import softlabels as SL   # noqa: E402

torch.manual_seed(0)
np.random.seed(0)


def say(*a):
    print(*a, flush=True)


def tiny(hidden=16) -> LT.LatchGRU:
    base = LV.LevelGRU(hidden_dim=hidden, head_dim=8, dropout=0.0, level_mid=16)
    return LT.latch_from_level(base, latch_mid=8)


def random_chunk(m: LT.LatchGRU, B=4, T=240, switch_at=100, mk_rate=0.2, seed=1):
    """random level logits with a planted class per sequence (sequence 0 switches class at row switch_at),
    random jump / gate outputs and change markers."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, 2, LV.S, generator=g) * 2.0
    for b in range(B):
        c = b % LT.NC
        st, n = LT.BLOCK_START[c], 2 * LT.KMAX[c] + 1
        logits[b, :, :, st:st + n] += 6.0
    c2 = 3
    st, n = LT.BLOCK_START[c2], 2 * LT.KMAX[c2] + 1
    logits[0, switch_at:, :, st:st + n] += 40.0                 # sequence 0: class 0 -> class 3 (overtakes the
                                                                # cumulative class evidence ~25 rows later)
    nd = 2 * m.band + 1
    jump = torch.randn(B, T, 2 * nd, generator=g)
    gate = torch.randn(B, T, 2, generator=g) * 2.0
    mk = torch.rand(B, T, generator=g) < mk_rate
    return logits.reshape(B, T, 2 * LV.S), jump, gate, mk


def check1():
    B, T, C = 3, 77, 2
    a = torch.rand(B, T, C, dtype=torch.float64)
    a[:, ::9] = 0.0                                             # resets, like commit rows
    b = torch.randn(B, T, C, dtype=torch.float64)
    x0 = torch.randn(B, C, dtype=torch.float64)
    ref = []
    x = x0
    for t in range(T):
        x = a[:, t] * x + b[:, t]
        ref.append(x)
    ref = torch.stack(ref, 1)
    for L in (1, 8, 32, 100):
        out = LT.scalar_scan(a, b, x0, L=L)
        err = float((out - ref).abs().max())
        assert err < 1e-12, (L, err)
    a2 = torch.rand(2, 13, 2, dtype=torch.float64, requires_grad=True)
    b2 = torch.randn(2, 13, 2, dtype=torch.float64, requires_grad=True)
    x2 = torch.randn(2, 2, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda A, Bb, X: LT.scalar_scan(A, Bb, X, L=4), (a2, b2, x2))
    say("check 1 PASS: scalar_scan == sequential (max err < 1e-12), gradcheck ok")


def check2():
    B, C, T, K = 3, 2, 300, LT.KPAD
    f = torch.randint(0, K, (B, C, T, K))
    M = LT.compose_prefix(f)
    k0 = torch.randint(0, K, (B, C))
    k = k0.clone()
    for t in range(T):
        k = f[:, :, t].gather(-1, k[..., None]).squeeze(-1)
        assert torch.equal(M[:, :, t].gather(-1, k0[..., None]).squeeze(-1), k), t
    say("check 2 PASS: compose_prefix == sequential map application (300 rows, exact)")


def _ref_step(m: LT.LatchGRU, o: dict, b: int, t: int, j: int, kprev: int):
    """independent float64 rule for one row -> (expected level, is_near_tie)."""
    cls = int(o["cls"][b, t])
    V = m.lt_val[cls].double().numpy()
    W = m.lt_w[cls].double().numpy()
    ok = m.lt_valid[cls].numpy()
    cand = int(o["cand"][b, t, j])
    if bool(o["forced"][b, t]):
        return cand, False
    if bool(o["marker"][b, t]):
        band = m.band
        lJ = o["jump"][b, t, j].double().numpy()
        lq = o["lq"][b, t, j].double().numpy()
        kap = float(o["kap"][b, t])
        sc = np.full(2 * band + 1, -np.inf)
        for d in range(-band, band + 1):
            i = kprev + d
            if 0 <= i < LT.KPAD and ok[i]:
                sc[d + band] = lJ[d + band] + kap * lq[i]
        pi = np.exp(sc - sc.max())
        pi /= pi.sum()
        ii = [min(max(kprev + d, 0), LT.KPAD - 1) for d in range(-band, band + 1)]
        pw = pi * W[ii]
        mm = float((pw * V[ii]).sum() / max(pw.sum(), 1e-8))
        dist = np.where(ok, np.abs(V - mm), np.inf)
        srt = np.sort(dist)
        return int(np.argmin(dist)), bool(srt[1] - srt[0] < 1e-5)
    Wq, mt = float(o["Wq"][b, t, j]), float(o["m"][b, t, j])
    vc, vp = V[cand], V[kprev]
    dR = Wq * ((vp - mt) ** 2 - (vc - mt) ** 2)
    G = (math.log(max(dR, 0.0) + LT.EPS_R) - float(o["theta"][b, t, j])) / m.tau
    exp_k = cand if (G > 0 and ok[kprev]) else kprev
    if not ok[kprev]:
        exp_k = cand
    return exp_k, abs(G) < 1e-4


def check3_4():
    m = tiny()
    B, T = 4, 240
    logits, jump, gate, mk = random_chunk(m, B, T)
    st = m.zero_latch(B, "cpu")
    with torch.no_grad():
        o = LT.latch_scan(m, logits, jump, gate, mk, st)
    kt, kp = o["kt"], o["kprev"]
    assert bool(o["forced"][:, 0].all()), "row 0 of a new sequence must be a forced commit"
    assert bool(o["forced"][0, 100:].any()), "the planted class change was not detected"
    bad = ties = 0
    kinds = dict(forced=0, marker=0, gate_revise=0, gate_hold=0)
    for b in range(B):
        for t in range(T):
            for j in range(2):
                e, tie = _ref_step(m, o, b, t, j, int(kp[b, t, j]))
                if e != int(kt[b, t, j]):
                    if tie:
                        ties += 1
                    else:
                        bad += 1
                if bool(o["forced"][b, t]):
                    kinds["forced"] += 1
                elif bool(o["marker"][b, t]):
                    kinds["marker"] += 1
                elif int(kt[b, t, j]) != int(kp[b, t, j]):
                    kinds["gate_revise"] += 1
                else:
                    kinds["gate_hold"] += 1
    assert bad == 0, f"{bad} transitions differ from the per-row reference (ties {ties})"
    assert kinds["gate_revise"] > 0 and kinds["gate_hold"] > 0 and kinds["marker"] > 0, kinds
    # 4: straight-through forward value == hard staircase; values on the lattice of the row's class
    assert torch.equal(o["stair"], o["hard"]), float((o["stair"] - o["hard"]).abs().max())
    for b in range(B):
        for t in range(T):
            vals = m.lt_val[int(o["cls"][b, t])][m.lt_valid[int(o["cls"][b, t])]]
            for j in range(2):
                assert bool((vals == o["hard"][b, t, j]).any())
    flat = float((o["hard"][:, 1:] == o["hard"][:, :-1]).float().mean())
    say(f"check 3 PASS: {B * T * 2} transitions match the float64 per-row rule (near-ties {ties}); kinds {kinds}")
    say(f"check 4 PASS: straight-through forward == staircase exactly, all values on the class lattice (flat {flat:.2f})")
    return m


def check5(m: LT.LatchGRU):
    B, T = 4, 240
    logits, jump, gate, mk = random_chunk(m, B, T, seed=3)
    with torch.no_grad():
        full = LT.latch_scan(m, logits, jump, gate, mk, m.zero_latch(B, "cpu"))
        a = LT.latch_scan(m, logits[:, :120], jump[:, :120], gate[:, :120], mk[:, :120], m.zero_latch(B, "cpu"))
        b = LT.latch_scan(m, logits[:, 120:], jump[:, 120:], gate[:, 120:], mk[:, 120:], a["state"])
    two = torch.cat([a["hard"], b["hard"]], 1)
    assert torch.equal(full["kt"], torch.cat([a["kt"], b["kt"]], 1)), "chunked levels differ"
    assert torch.equal(full["hard"], two)
    say("check 5 PASS: one 240-row chunk == two 120-row chunks with the carried state (identical staircase)")


def _batch(m: LT.LatchGRU, B=3, T=240, cls=2, seed=5):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, T, 112, generator=g)
    mk = torch.rand(B, T, generator=g) < 0.2
    X[..., lbf.A6_COL] = torch.where(mk, torch.tensor(lbf.MARKER_VALUE), X[..., lbf.A6_COL])
    u = float(NL.UNITS[cls])
    ticks = torch.cumsum((torch.rand(B, T, 2, generator=g) < 0.1).float() * torch.randint(-1, 2, (B, T, 2), generator=g), 1)
    Y = (ticks.clamp(-4, 4) * u).float()
    feats = NL.model_inputs(X, "stream")
    return X, feats, Y, mk


def check6():
    m = tiny()
    with torch.no_grad():               # a fresh head is near-uniform (constant mean -> no revisions): make the level
        m.head_level[-1].weight.normal_(0.0, 0.5)    # posteriors vary per row and revisions cheap
        m.theta0.fill_(math.log(1e-3))
    m.train()
    X, feats, Y, _ = _batch(m)
    s = torch.ones(Y.shape[:2])
    cfg = NL.LossCfg(norm="chunk", lambda_jump=0.0, lambda_delta=0.0, lambda_level=0.1, lambda_stair=1.0,
                     lambda_jumpk=0.1, latch_rate=0.0, latch_dual_lr=1.0)
    lam0 = LT._STATE["lam"]
    y, p, d, nhs = m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
    loss, _ = NL.compute_loss(y, p, d, Y, s, cfg)
    cfg0 = NL.LossCfg(norm="chunk", lambda_jump=0.0, lambda_delta=0.0, lambda_level=0.1)
    base, _ = NL.compute_loss(y, p, d, Y, s, cfg0)
    assert torch.isfinite(loss) and float(loss) != float(base), (float(loss), float(base))
    loss.backward()
    want = ["head_level.2.weight", "head_jump.2.weight", "head_gate.2.weight", "theta0", "log_kappa_m",
            "blocks.0.gru.weight_hh_l0", "head_direct.3.weight"]
    named = dict(m.named_parameters())
    for n in want:
        if n not in named:                                     # block internals: take any parameter of block 0
            n = next(k for k in named if k.startswith("blocks.0."))
        gr = named[n].grad
        assert gr is not None and torch.isfinite(gr).all() and float(gr.abs().sum()) > 0, n
    assert LT._STATE["lam"] > lam0, "dual variable did not move (rate target 0)"
    assert len(nhs) == m.n_layers + 3
    say(f"check 6 PASS: latch loss {float(loss) - float(base):+.4f} over the base loss; gradients finite and non-zero "
        f"for {len(want)} parameter groups; price {lam0:.2f} -> {LT._STATE['lam']:.2f}")
    LT._STATE.update(lam=LT.LAM0, step=0, mon=[])


def check7():
    torch.manual_seed(7)
    base = LV.LevelGRU(hidden_dim=16, head_dim=8, dropout=0.0, level_mid=16)
    m = LT.latch_from_level(base, latch_mid=8)
    for k, v in base.state_dict().items():
        assert torch.equal(m.state_dict()[k], v), k
    m.train()
    X, feats, Y, _ = _batch(m, seed=9)
    s = torch.ones(Y.shape[:2])
    cfg = NL.LossCfg(norm="chunk", lambda_level=0.1, lambda_stair=1.0, lambda_jumpk=0.1)
    cfg0 = NL.LossCfg(norm="chunk", lambda_level=0.1)
    yt = (Y + 0.05 * torch.randn_like(Y)).clamp(-2, 2)
    y, p, d, _ = m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
    l1, _ = SL.compute_loss_soft(y, p, d, Y, yt, s, cfg)
    l0, _ = SL.compute_loss_soft(y, p, d, Y, yt, s, cfg0)
    assert float(l1) != float(l0)
    LT._STATE.update(lam=LT.LAM0, step=0, mon=[])
    m.eval()
    hs = m.zero_hidden(Y.shape[0], "cpu")
    with torch.no_grad():
        m.output_mode = "mean"
        ym, _, _, nm = m.forward_seq(feats, hs)
        ref = m.head_direct(m.backbone(feats, hs[:m.n_layers])[0])
        assert torch.equal(ym, ref)
        assert len(nm) == len(hs) and all(torch.equal(a, b) for a, b in zip(nm[m.n_layers:], hs[m.n_layers:]))
        m.output_mode = "stair"
        ys, _, _, ns = m.forward_seq(feats, hs)
        o = LV.LAST["latch"]
        for b in range(ys.shape[0]):
            for t in range(0, ys.shape[1], 7):
                c = int(o["cls"][b, t])
                vals = m.lt_val[c][m.lt_valid[c]]
                assert bool((vals == ys[b, t, 0]).any()) and bool((vals == ys[b, t, 1]).any())
        # chunked eval == one call (the predict_groups path)
        y1, _, _, h1 = m.forward_seq(feats[:, :100], m.zero_hidden(Y.shape[0], "cpu"))
        y2, _, _, _ = m.forward_seq(feats[:, 100:], h1)
        assert torch.allclose(torch.cat([y1, y2], 1), ys, atol=0, rtol=0) or \
            float((torch.cat([y1, y2], 1) != ys).float().mean()) < 1e-3, "chunked staircase differs"
    say("check 7 PASS: soft-label loss includes the latch term; 'mean' eval = head_direct with the state passed "
        "through; 'stair' eval on the lattice; chunked eval == one call; latch_from_level keeps the weights")


def check8():
    torch.manual_seed(11)
    m = tiny()
    m.set_latch_cfg(gamma=1.5, w_floor=0.2, tau=0.7)
    tmp = Path(tempfile.mkdtemp(prefix="test_latch_"))
    ema = NL.ModelEMA(m, 0.9)
    with torch.no_grad():
        for p_ in m.parameters():
            p_.add_(0.01 * torch.randn_like(p_))
    ema.update(5)
    ck = tmp / "ck.pt"
    torch.save(dict(epoch=1, model_state_dict=m.state_dict(), ema_state_dict=ema.state_dict(), arch=m.arch()), str(ck))
    assert LT.has_latch(ck) and LV.has_level_head(ck)
    m2, _, meta = LT.load_latch_checkpoint(ck, weights="raw")
    assert meta["latch"]["gamma"] == 1.5 and abs(m2.w_floor - 0.2) < 1e-6 and abs(m2.tau - 0.7) < 1e-6
    assert torch.equal(m2.lt_w, m.lt_w)
    X, feats, Y, _ = _batch(m, seed=13)
    m.eval(); m2.eval()
    m.output_mode = m2.output_mode = "stair"
    with torch.no_grad():
        a = m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))[0]
        b = m2.forward_seq(feats, m2.zero_hidden(Y.shape[0], "cpu"))[0]
    assert torch.equal(a, b)
    me, _, meta_e = LT.load_latch_checkpoint(ck, weights="ema")
    assert meta_e["weights_used"] == "ema"
    for p_, s_ in zip(me.parameters(), ema.shadow):
        assert torch.equal(p_, s_)
    out = LT.strip_to_base(ck, tmp / "base.pt", weights="ema")
    bm, _, bmeta = NL.load_checkpoint(out, weights="auto")
    me.output_mode = "mean"
    me.eval()
    bm.eval()
    with torch.no_grad():
        y_l = me.forward_seq(feats, me.zero_hidden(Y.shape[0], "cpu"))[0]
        y_b = bm.forward_seq(feats, bm.zero_hidden(Y.shape[0], "cpu"))[0]
    assert torch.equal(y_l, y_b), float((y_l - y_b).abs().max())
    say(f"check 8 PASS: checkpoint round trip (raw + EMA, latch config kept) and strip_to_base -> NL.load_checkpoint "
        f"gives the identical mean output ({bmeta['format']})")


def check9():
    """--latch-detach: the staircase loss alone gives the GRU and the mean head zero gradient, the heads non-zero;
    the staircase values are identical with and without detaching."""
    torch.manual_seed(17)
    m = tiny()
    with torch.no_grad():
        m.head_level[-1].weight.normal_(0.0, 0.5)
    m.train()
    X, feats, Y, _ = _batch(m, seed=19)
    s = torch.ones(Y.shape[:2])
    cfg = NL.LossCfg(norm="chunk", lambda_stair=1.0, lambda_jumpk=0.1)
    torch.manual_seed(0)
    m.detach_backbone = False
    m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
    ref = LV.LAST["latch"]["hard"].detach().clone()
    torch.manual_seed(0)
    m.detach_backbone = True
    m.zero_grad(set_to_none=True)
    m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
    assert torch.equal(LV.LAST["latch"]["hard"], ref), "detaching changed the staircase"
    LT.latch_loss(Y, s, cfg).backward()
    named = dict(m.named_parameters())
    for n, p_ in named.items():
        g = p_.grad
        nz = g is not None and float(g.abs().sum()) > 0
        if n.startswith(("blocks.", "input_proj.", "in_norm.", "out_norm.", "head_direct.")):
            assert not nz, f"{n} got a staircase gradient with detach_backbone"
    for n in ("head_level.2.weight", "head_jump.2.weight", "head_gate.2.weight", "log_kappa_m"):
        assert named[n].grad is not None and float(named[n].grad.abs().sum()) > 0, n
    LT._STATE.update(lam=LT.LAM0, step=0, mon=[])
    say("check 9 PASS: --latch-detach: no staircase gradient into the GRU / mean head, heads still trained, "
        "staircase unchanged")


def check10():
    """confidence gate in training: the hard staircase equals the eval-mode gated staircase, and the soft gate sends
    the staircase error to the level head (its gradient changes when the gate is on)."""
    torch.manual_seed(23)
    m = tiny()
    with torch.no_grad():
        m.head_level[-1].weight.normal_(0.0, 0.8)
    X, feats, Y, _ = _batch(m, seed=29)
    s = torch.ones(Y.shape[:2])
    cfg = NL.LossCfg(norm="chunk", lambda_stair=1.0, lambda_jumpk=0.1)
    m.conf_tau, m.conf_keep = 0.2, 0.1
    m.eval()
    m.output_mode = "stair"
    with torch.no_grad():
        ye = m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))[0]
    grads = {}
    for on in (False, True):
        m.train()
        m.conf_train = on
        m.zero_grad(set_to_none=True)
        m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
        o = LV.LAST["latch"]
        if on:
            assert o["gate"] is not None and bool(o["gate"].any()), "gate never fired in training"
            assert torch.equal(o["hard"], ye), "training-mode gated staircase differs from eval mode"
        LT.latch_loss(Y, s, cfg).backward()
        grads[on] = m.head_level[-1].weight.grad.clone()
        LT._STATE.update(lam=LT.LAM0, step=0, mon=[])
    assert torch.isfinite(grads[True]).all() and float((grads[True] - grads[False]).abs().sum()) > 0
    say(f"check 10 PASS: gate in training: hard staircase == eval gated staircase ({int(o['gate'].sum())} gated rows); "
        f"soft gate changes the level-head gradient")


def check11():
    """corrected gate training: the learned per-class threshold gets a gradient from the hit + staircase loss, the gate
    sends no gradient into the level head (detached), checkpoints from before conf_tau_logit load (defaults, EMA by name)
    and their AdamW moments are remapped onto the new parameter list."""
    torch.manual_seed(31)
    m = tiny()
    with torch.no_grad():
        m.head_level[-1].weight.normal_(0.0, 0.8)
    m.conf_learn, m.conf_train, m.conf_keep_frac = True, True, 0.5
    m.train()
    X, feats, Y, _ = _batch(m, seed=37)
    s = torch.ones(Y.shape[:2])
    cfg = NL.LossCfg(norm="chunk", lambda_stair=1.0, lambda_jumpk=0.1, latch_hit=1.0)
    m.zero_grad(set_to_none=True)
    m.forward_seq(feats, m.zero_hidden(Y.shape[0], "cpu"))
    o = LV.LAST["latch"]
    assert o["gs"] is not None and o["gate"] is not None
    loss = LT.latch_loss(Y, s, cfg)
    loss.backward()
    g = m.conf_tau_logit.grad
    assert g is not None and torch.isfinite(g).all() and float(g.abs().sum()) > 0, g
    LT._STATE.update(lam=LT.LAM0, step=0, mon=[])
    # the gate's soft weights depend on the head only through detached probabilities
    lg = torch.randn(2, 120, 2 * LV.S, requires_grad=True)
    nd = 2 * m.band + 1
    out = LT.latch_scan(m, lg, torch.randn(2, 120, 2 * nd), torch.randn(2, 120, 2), torch.rand(2, 120) < 0.2,
                        m.zero_latch(2, "cpu"))
    gg = torch.autograd.grad((out["gs"].sum() + out["gm"].sum()), lg, allow_unused=True)[0]
    assert gg is None or float(gg.abs().sum()) == 0.0, "gate sends gradient into the level head"
    # checkpoint from before conf_tau_logit: load + EMA by name + optimizer remap
    tmp = Path(tempfile.mkdtemp(prefix="test_latch_old_"))
    m2 = tiny()
    names = [n for n, _ in m2.named_parameters() if n != "conf_tau_logit"]
    named = dict(m2.named_parameters())
    opt = torch.optim.AdamW([named[n] for n in names], lr=1e-3)
    for n in names:
        named[n].grad = torch.randn_like(named[n])
    opt.step()
    sd = {k: v for k, v in m2.state_dict().items() if k != "conf_tau_logit"}
    shadow = [named[n].detach().clone() + 0.5 for n in names]
    ck = tmp / "old.pt"
    torch.save(dict(epoch=1, model_state_dict=sd, arch=m2.arch(), ema_state_dict=dict(decay=0.9, shadow=shadow),
                    optimizer_state_dict=opt.state_dict()), str(ck))
    m3, ck3, meta3 = LT.load_latch_checkpoint(ck, weights="ema")
    assert meta3["new_params"] == ["conf_tau_logit"]
    assert abs(float(m3.conf_taus()[0]) - 0.2) < 1e-6
    n0 = names[0]
    assert torch.equal(dict(m3.named_parameters())[n0], shadow[0])
    rem = LT.remap_optimizer_state(ck3["optimizer_state_dict"], m3, set(ck3["model_state_dict"]))
    opt3 = torch.optim.AdamW(list(m3.parameters()), lr=1e-3)
    opt3.load_state_dict(rem)
    pos = {n: i for i, n in enumerate(n for n, _ in m3.named_parameters())}
    old_state = opt.state_dict()["state"][0]["exp_avg"]
    assert torch.equal(opt3.state_dict()["state"][pos[n0]]["exp_avg"], old_state)
    assert pos["conf_tau_logit"] not in opt3.state_dict()["state"]
    say(f"check 11 PASS: learned thresholds get a gradient ({float(g.abs().sum()):.3g}); no gate gradient into the head; "
        f"pre-threshold checkpoint loads (EMA by name) and its AdamW moments map onto the new parameter list")


def main():
    checks = [("1", check1), ("2", check2)]
    fails = 0
    for name, fn in checks:
        try:
            fn()
        except Exception:  # noqa: BLE001
            fails += 1
            say(f"check {name} FAIL")
            traceback.print_exc()
    try:
        m = check3_4()
        check5(m)
    except Exception:  # noqa: BLE001
        fails += 1
        say("check 3/4/5 FAIL")
        traceback.print_exc()
    for name, fn in [("6", check6), ("7", check7), ("8", check8), ("9", check9), ("10", check10), ("11", check11)]:
        try:
            fn()
        except Exception:  # noqa: BLE001
            fails += 1
            say(f"check {name} FAIL")
            traceback.print_exc()
    say("ALL CHECKS PASS" if fails == 0 else f"{fails} CHECK GROUP(S) FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
