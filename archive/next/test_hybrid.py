"""Checks for hybrid.py / train_distill_hybrid.py / ft_valid_hybrid.py.

  python -B test_hybrid.py [--out DIR] [--cli] [--gpu-timing] [--all]
    default : checks 1-4 (CPU, random data, no real data, no GPU)
    --cli   : + checks 5-6 (forward-only CLI dry runs on real data; <= 3 / 4 sequences; GPU if available)
    --gpu-timing : + check 7 (GPU forward+backward timing on random tensors, no optimizer step)

 1. causality: d y_t / d x_{t+k} = 0 (k >= 1) for y_direct, p_logits and delta, through a chunked (7-row chunks)
    forward with the state carried WITH gradient across chunk boundaries; plus a bitwise perturbation test
    (perturb rows > t0 -> rows <= t0 unchanged); branches activated (zero-init projections randomised).
    Non-finite regression: NaN/inf at row t (in the input, or in one K/V element with a finite GRU output) never
    reaches rows < t (chunks 7 / 64 / whole); K/V poisoning hits exactly rows t..t+W-1; gradients stay finite.
 2. chunk invariance: whole-sequence forward == chunked forward (chunks 7, 60, 1000, and 1-row steps on a
    prefix), outputs and final state, fp32 tight tolerance and fp64; == an independent reference (dilated F.conv1d
    with left zero padding + explicit per-row windowed attention over rows max(0,t-63)..t), incl. the first rows.
 3. zero-init: at init tcn_t == 0 and the attention residual == 0 exactly; the GRU input / model output equal a
    TCN-free, attention-free reference bitwise and do not move when the branches' inner weights are randomised;
    the zero projections receive non-zero gradients (branches can learn).
 4. checkpoint round trip: TL.save_ckpt payload of a model after real optimizer steps (raw != EMA) ->
    hybrid.load_checkpoint_any raw / ema / auto (strict, identical outputs), optimizer-state reload through
    TL.build_optimizer, --resume-style reload; NL.load_checkpoint refuses it; GRU checkpoints still load through
    load_checkpoint_any (fallback); ft_valid_hybrid / train_distill_hybrid proxies scoped and restored;
    --resume arch regression: a checkpoint differing only in dilations / attention window (strict load passes)
    is refused by train_distill_hybrid (vs --hy-* flags) and ft_valid_hybrid (vs --init) before any run dir.
 5. train_distill_hybrid.py --dry-run ... (subprocess) runs end to end and prints the eval line; hybrid.json
    records the full argv + --hy-* config; valid provenance == []; a --resume with other --hy-dilations exits.
 6. ft_valid_hybrid.py --init <check-5 checkpoint> --fold H --dry-run (subprocess) runs end to end; config.json
    is an ft_valid.py record so valid_provenance(new ckpt) == train groups (not unknown); mismatched --resume exits.
 7. GPU timing B=64, T=20000 in 1000-row chunks, AMP fp16, NL.compute_loss (trainy preset) forward+backward,
    no optimizer step: hybrid vs NL.ResConnectomeAuxiliaryGRU(2x256 highway); 2 warm-up + 3 timed batches.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np            # noqa: E402
import torch                  # noqa: E402
import torch.nn.functional as F   # noqa: E402

import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import hybrid as HY           # noqa: E402

SMALL = dict(u_dim=16, hidden_dim=32, tcn_channels=16, attn_heads=4, attn_head_dim=8, attn_window=64, head_dim=16)
RESULTS = {}


def say(*a):
    print(*a, flush=True)


def activate(m: HY.HybridTCNGRU, seed: int = 0, scale: float = 0.3):
    """randomise the zero-initialised projections (TCN out, attention out, delta head) so every branch is live."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for lin in (m.tcn.proj, m.attn.o, m.head_delta[-1]):
            lin.weight.copy_(torch.randn(lin.weight.shape, generator=g, dtype=torch.float64).to(lin.weight.dtype)
                             * scale / lin.weight.shape[1] ** 0.5)
            lin.bias.copy_(torch.randn(lin.bias.shape, generator=g, dtype=torch.float64).to(lin.bias.dtype) * 0.05)
    return m


def run_chunks(m, feats, chunk, hs=None, detach=False):
    B, T, _ = feats.shape
    hs = m.zero_hidden(B, feats.device) if hs is None else hs
    ys, ps, ds = [], [], []
    for c0 in range(0, T, chunk):
        y, p, d, hs = m.forward_seq(feats[:, c0:c0 + chunk], hs)
        if detach:
            hs = [h.detach() for h in hs]
        ys.append(y)
        ps.append(p)
        ds.append(d)
    cat = (lambda L: torch.cat(L, 1))
    return cat(ys), cat(ps), (cat(ds) if ds[0] is not None else None), hs


# ------------------------------------------------------------------------------------------------ check 1
def check1():
    say("== check 1: causality")
    rec = {}
    for tag, cfg, T in (("small", SMALL, 200), ("default", {}, 150)):
        torch.manual_seed(1)
        m = activate(HY.HybridTCNGRU(dropout=0.0, **cfg), seed=11).train()       # train mode: delta head on
        B = 2
        feats = torch.randn(B, T, 336, requires_grad=True)
        y, p, d, _ = run_chunks(m, feats, 7)                                      # state carried WITH grad
        assert d is not None
        g = torch.Generator().manual_seed(5)
        wy, wp, wd = (torch.randn(B, 2, generator=g) for _ in range(3))
        ts = [0, 1, 6, 7, 8, 13, 14, 15, 16, 63, 64, 65, 127, 128, T - 2, T - 1]
        worst_future, min_now, long_dep, win_dep = 0.0, float("inf"), [], []
        for t in ts:
            obj = (y[:, t] * wy).sum() + (p[:, t] * wp).sum() + (d[:, t] * wd).sum()
            (gr,) = torch.autograd.grad(obj, feats, retain_graph=True)
            fut = float(gr[:, t + 1:].abs().max()) if t + 1 < T else 0.0
            worst_future = max(worst_future, fut)
            min_now = min(min_now, float(gr[:, t].abs().max()))
            if t >= 100:
                long_dep.append(float(gr[:, 0].abs().max()))        # GRU memory reaches row 0
                win_dep.append(float(gr[:, t - 63].abs().max()))
        # perturbation test (bitwise), same chunking, no grad
        with torch.no_grad():
            f0 = feats.detach().clone()
            y0, p0, d0, _ = run_chunks(m, f0, 7)
            bit = True
            for t0 in (0, 6, 7, 50, 99, 140):
                f1 = f0.clone()
                f1[:, t0 + 1:] += torch.randn_like(f1[:, t0 + 1:]) * 3.0
                y1, p1, d1, _ = run_chunks(m, f1, 7)
                bit &= bool(torch.equal(y0[:, :t0 + 1], y1[:, :t0 + 1]) and torch.equal(p0[:, :t0 + 1], p1[:, :t0 + 1])
                            and torch.equal(d0[:, :t0 + 1], d1[:, :t0 + 1]))
                bit &= not torch.equal(y0[:, t0 + 1:], y1[:, t0 + 1:])
        r = dict(T=T, rows_checked=len(ts), max_abs_grad_future=worst_future, min_max_abs_grad_current=min_now,
                 min_grad_row0_for_t_ge_100=min(long_dep), min_grad_row_t_minus_63=min(win_dep),
                 perturbation_prefix_bitwise_equal=bit)
        say(f"  [{tag}] {r}")
        assert worst_future == 0.0, "future rows influence the output"
        assert min_now > 0 and min(long_dep) > 0 and min(win_dep) > 0
        assert bit
        rec[tag] = r
    rec["nonfinite"] = check1_nonfinite()
    RESULTS["check1"] = rec
    say("  check 1 PASS")


class KVPoison(torch.nn.Module):
    """wraps attn.kv: sets one K or V element of sequence 0 at absolute row t to `val` (finite GRU output there)."""

    def __init__(self, lin, t, col, val):
        super().__init__()
        self.lin, self.t, self.col, self.val, self.off = lin, t, col, val, 0

    def forward(self, x):
        out = self.lin(x)
        T = x.shape[1]
        if self.off <= self.t < self.off + T:
            out = out.clone()
            out[0, self.t - self.off, self.col] = self.val
        self.off += T
        return out


def _bad_rows(y, p):
    return (~(torch.isfinite(y).all(-1) & torch.isfinite(p).all(-1))).nonzero().flatten().tolist()


def check1_nonfinite():
    """regression (review finding): a NaN/inf at row t must not reach rows < t (the blocked attention computed
    0 * NaN = NaN for masked future keys). (a) NaN/inf in the INPUT at row t: rows < t bitwise equal to the clean
    run, first non-finite row == t (as the GRU), other sequence untouched; (b) NaN/inf in one K or V element at
    row t with a finite GRU output there: non-finite rows are exactly t .. t+W-1 (the rows whose window holds row
    t), every other row equals the clean run; (c) backward with a poisoned K at row t and the loss on rows outside
    t .. t+W-1: all parameter gradients finite. Chunks 7, 64, whole; default init and activated branches."""
    say("  -- non-finite values (NaN / inf at row t)")
    out = dict(input=[], kv=[], backward={})
    B, T = 2, 300
    torch.manual_seed(12)
    feats = torch.randn(B, T, 336)
    for tag in ("default_init", "activated"):
        m = HY.HybridTCNGRU(dropout=0.0)
        if tag == "activated":
            activate(m, seed=13)
        m.eval()
        W = m.attn_window
        with torch.no_grad():
            clean = {c: run_chunks(m, feats, c)[:2] for c in (7, 64, T)}
            for kind, val in (("nan", float("nan")), ("inf", float("inf"))):
                for t in (0, 40, 63, 64, 100, 200):
                    f = feats.clone()
                    f[0, t, 5] = val
                    for c in (7, 64, T):
                        y, p, _, _ = run_chunks(m, f, c)
                        bad = _bad_rows(y[0], p[0])
                        prefix_eq = bool(torch.equal(y[0, :t], clean[c][0][0, :t]) and torch.equal(p[0, :t], clean[c][1][0, :t]))
                        other_eq = bool(torch.equal(y[1], clean[c][0][1]) and torch.equal(p[1], clean[c][1][1]))
                        ok = bool(bad) and bad[0] == t and prefix_eq and other_eq
                        out["input"].append(dict(model=tag, kind=kind, t=t, chunk=c, first_bad=(bad[0] if bad else None),
                                                 n_bad=len(bad), prefix_bitwise_equal=prefix_eq, ok=ok))
                        assert ok, out["input"][-1]
        if tag != "activated":
            continue
        orig = m.attn.kv
        dh = m.attn_head_dim
        with torch.no_grad():
            for kind, val in (("nan", float("nan")), ("inf", float("inf")), ("-inf", float("-inf"))):
                for which, col in (("K", 3), ("V", dh + 5)):
                    for t in (0, 30, 64, 100, 250):
                        for c in (7, 64, T):
                            m.attn.kv = KVPoison(orig, t, col, val)
                            try:
                                y, p, _, _ = run_chunks(m, feats, c)
                            finally:
                                m.attn.kv = orig
                            bad = _bad_rows(y[0], p[0])
                            want = list(range(t, min(T, t + W)))
                            keep = [r for r in range(T) if r not in set(want)]
                            dmax = max(float((y[0, keep] - clean[c][0][0, keep]).abs().max()),
                                       float((p[0, keep] - clean[c][1][0, keep]).abs().max()))
                            other_eq = bool(torch.equal(y[1], clean[c][0][1]))
                            ok = bad == want and dmax <= 1e-6 and other_eq
                            out["kv"].append(dict(kind=kind, which=which, t=t, chunk=c, n_bad=len(bad),
                                                  bad_range=([bad[0], bad[-1]] if bad else None),
                                                  max_abs_diff_other_rows=dmax, ok=ok))
                            assert ok, out["kv"][-1]
        # backward through the attention (the finding's dq = dS @ K path): an inf K at row t that is MASKED for the
        # loss rows must not reach their input gradients. (Weight gradients of a forward that contains NaN rows are
        # NaN for any model -- 0 * NaN in dW = sum_r dY_r x_r^T -- so the check is on d loss / d g.)
        A = m.attn
        gT = 200
        torch.manual_seed(14)
        g_in = torch.randn(B, gT, m.hidden_dim, requires_grad=True)
        bw = {}
        # (i) same query block: loss on rows < t (rows 64..99 share the 64..127 block with key row t = 100)
        t = 100
        A.kv = KVPoison(orig, t, 3, float("inf"))
        try:
            a1, _ = A.attend(g_in, torch.zeros(B, A.P, 2 * A.head_dim), torch.zeros(B, dtype=torch.long))
        finally:
            A.kv = orig
        (gr,) = torch.autograd.grad(a1[:, :t].sum(), g_in)
        bw["same_block"] = dict(grad_finite=bool(torch.isfinite(gr).all()),
                                grad_rows_ge_t_zero=bool((gr[:, t:] == 0).all()),
                                grad_rows_lt_t_nonzero=bool((gr[:, :t].abs().amax(-1) > 0).all()))
        # (ii) carried K/V buffer: chunk rows 0..119 (inf K at row 100), chunk 120..199; loss on rows >= t+W = 164,
        # whose windows exclude row 100 although the raw buffer still holds it
        A.kv = KVPoison(orig, t, 3, float("inf"))
        try:
            n0 = torch.zeros(B, dtype=torch.long)
            o1, buf = A.attend(g_in[:, :120], torch.zeros(B, A.P, 2 * A.head_dim), n0)
            o2, _ = A.attend(g_in[:, 120:], buf, n0 + 120)
        finally:
            A.kv = orig
        (gr2,) = torch.autograd.grad(o2[:, t + W - 120:].sum(), g_in)
        bw["carried_buffer"] = dict(buffer_holds_inf=bool(torch.isinf(buf).any()),
                                    out_rows_ge_164_finite=bool(torch.isfinite(o2[:, t + W - 120:]).all()),
                                    grad_finite=bool(torch.isfinite(gr2).all()),
                                    grad_rows_le_t_zero=bool((gr2[:, :t + 1] == 0).all()))
        out["backward"] = bw
        assert all(all(v.values()) for v in bw.values()), bw
        # K/V buffer rows before the sequence start are masked: a non-finite value there poisons nothing; one in a
        # real buffer row (n_seen = 10 -> buffer rows 53..62 are real) poisons exactly the queries that see it
        with torch.no_grad():
            g2 = torch.randn(B, 100, m.hidden_dim)
            zb = torch.zeros(B, A.P, 2 * A.head_dim)
            n10 = torch.full((B,), 10, dtype=torch.long)
            ref0, _ = A.attend(g2, zb, n10)
            b1 = zb.clone()
            b1[0, 20, 3] = float("nan")                         # pre-start row (masked)
            o_pre, _ = A.attend(g2, b1, n10)
            b2 = zb.clone()
            b2[0, 60, 40] = float("inf")                        # real row = absolute row -3 -> queries 0..60
            o_real, _ = A.attend(g2, b2, n10)
            bad_real = (~torch.isfinite(o_real[0]).all(-1)).nonzero().flatten().tolist()
        out["buffer_start"] = dict(prestart_nan_no_effect=bool(torch.equal(o_pre, ref0)),
                                   real_row_bad_rows=([bad_real[0], bad_real[-1], len(bad_real)] if bad_real else None),
                                   other_rows_equal=bool(torch.equal(o_real[0, 61:], ref0[0, 61:])
                                                         and torch.equal(o_real[1], ref0[1])))
        assert out["buffer_start"]["prestart_nan_no_effect"] and out["buffer_start"]["other_rows_equal"]
        assert out["buffer_start"]["real_row_bad_rows"] == [0, 60, 61], out["buffer_start"]
    s_in = dict(cases=len(out["input"]), all_ok=all(r["ok"] for r in out["input"]))
    s_kv = dict(cases=len(out["kv"]), all_ok=all(r["ok"] for r in out["kv"]),
                max_abs_diff_other_rows=max(r["max_abs_diff_other_rows"] for r in out["kv"]))
    say(f"     input NaN/inf at row t: {s_in}; e.g. {out['input'][-1]}")
    say(f"     K/V NaN/inf at row t (finite GRU): {s_kv}; e.g. {out['kv'][-1]}")
    say(f"     backward with inf K at row {t}: {out['backward']}")
    say(f"     K/V buffer before / after the sequence start: {out['buffer_start']}")
    return dict(input_summary=s_in, kv_summary=s_kv, backward=out["backward"], buffer_start=out["buffer_start"])


# ------------------------------------------------------------------------------------------------ check 2
def reference_forward(m: HY.HybridTCNGRU, feats):
    """independent whole-sequence formulation: TCN as dilated F.conv1d with left zero padding per layer,
    attention as an explicit loop over rows (keys max(0, t-W+1) .. t)."""
    B, T, _ = feats.shape
    u = m.input_proj(m.in_norm(feats))
    C = m.tcn_channels
    x = m.tcn.inp(u).transpose(1, 2)
    skip = 0.0
    for lyr in m.tcn.layers:
        w = torch.stack([lyr.conv.weight[:, :C], lyr.conv.weight[:, C:]], dim=-1)        # taps (t-d, t)
        a, b = F.conv1d(F.pad(x, (lyr.d, 0)), w, lyr.conv.bias, dilation=lyr.d).chunk(2, dim=1)
        z = F.conv1d(torch.tanh(a) * torch.sigmoid(b), lyr.out.weight[:, :, None], lyr.out.bias)
        if lyr.residual:
            r, s = z.chunk(2, dim=1)
            x = x + r
        else:
            s = z
        skip = skip + s
    tcn = m.tcn.proj(F.gelu(skip.transpose(1, 2)))
    z = m.gru_in(torch.cat([u, tcn], -1))
    for blk in m.blocks:
        z, _ = blk(z, torch.zeros(1, B, m.hidden_dim, dtype=z.dtype))
    A = m.attn
    n = A.norm(z)
    q = (A.q(n) * A.head_dim ** -0.5).reshape(B, T, A.n_heads, A.head_dim)
    kv = A.kv(n)
    k, v = kv[..., :A.head_dim], kv[..., A.head_dim:]
    o = torch.zeros(B, T, A.n_heads * A.head_dim, dtype=z.dtype)
    for t in range(T):
        lo = max(0, t - A.window + 1)
        sc = torch.einsum("bhd,bjd->bhj", q[:, t], k[:, lo:t + 1])
        o[:, t] = torch.einsum("bhj,bjd->bhd", torch.softmax(sc, -1), v[:, lo:t + 1]).reshape(B, -1)
    h = m.out_norm(z + A.o(o))
    return m.head_direct(h), m.head_p(h)


def check2():
    say("== check 2: chunk invariance")
    rec = {}
    torch.manual_seed(2)
    for dt, tol in ((torch.float32, 2e-5), (torch.float64, 1e-11)):
        m = activate(HY.HybridTCNGRU(dropout=0.0), seed=22).to(dt).train()      # train: delta head included
        B, T = 2, 2100
        feats = torch.randn(B, T, 336, dtype=dt)
        with torch.no_grad():
            yw, pw, dw, hw = run_chunks(m, feats, T)
            for chunk in (7, 60, 1000):
                yc, pc, dc, hc = run_chunks(m, feats, chunk)
                st = max(float((a.double() - b.double()).abs().max()) for a, b in zip(hw[:-1], hc[:-1]))
                r = dict(y=float((yw - yc).abs().max()), p=float((pw - pc).abs().max()),
                         delta=float((dw - dc).abs().max()), state=st, count_equal=bool(torch.equal(hw[-1], hc[-1])),
                         first64_y=float((yw[:, :64] - yc[:, :64]).abs().max()))
                rec[f"{str(dt)[6:]}_chunk{chunk}"] = r
                say(f"  {str(dt)[6:]} chunk {chunk:4d}: {r}")
                assert max(r["y"], r["p"], r["delta"], r["state"]) < tol and r["count_equal"], r
            # 1-row streaming steps on a 300-row prefix
            y1, p1, _, _ = run_chunks(m, feats[:, :300], 1)
            yw3, pw3, _, _ = run_chunks(m, feats[:, :300], 300)
            r = dict(y=float((y1 - yw3).abs().max()), p=float((p1 - pw3).abs().max()))
            rec[f"{str(dt)[6:]}_step1_300rows"] = r
            say(f"  {str(dt)[6:]} 1-row steps (300 rows): {r}")
            assert max(r.values()) < tol
            if dt == torch.float64:
                m.eval()
                ye, pe, _, _ = run_chunks(m, feats, 60)
                yr, pr = reference_forward(m, feats)
                r = dict(y=float((ye - yr).abs().max()), p=float((pe - pr).abs().max()),
                         first64_y=float((ye[:, :64] - yr[:, :64]).abs().max()),
                         y_std=float(ye.std()), tcn_std=None)
                _, _, parts = m.backbone(feats[:, :500], m.zero_hidden(B, "cpu"), return_parts=True)
                r["tcn_std"] = float(parts["tcn"].std())
                r["attn_delta_std"] = float(parts["attn_delta"].std())
                rec["float64_vs_reference"] = r
                say(f"  float64 chunk 60 vs independent reference (conv1d + per-row window loop): {r}")
                assert max(r["y"], r["p"]) < 1e-11 and r["tcn_std"] > 1e-2 and r["attn_delta_std"] > 1e-2
    RESULTS["check2"] = rec
    say("  check 2 PASS")


# ------------------------------------------------------------------------------------------------ check 3
def check3():
    say("== check 3: zero-init")
    torch.manual_seed(3)
    m = HY.HybridTCNGRU().eval()
    B, T = 2, 400
    feats = torch.randn(B, T, 336)
    with torch.no_grad():
        out, _, parts = m.backbone(feats, m.zero_hidden(B, "cpu"), return_parts=True)
        y, p, _, _ = m.forward_seq(feats, m.zero_hidden(B, "cpu"))
        # TCN-free, attention-free reference path
        u = m.input_proj(m.in_norm(feats))
        z_ref = m.gru_in(torch.cat([u, torch.zeros_like(u)], -1))
        z = z_ref
        for blk in m.blocks:
            z, _ = blk(z, torch.zeros(1, B, m.hidden_dim))
        y_ref = m.head_direct(m.out_norm(z))
        r = dict(tcn_max_abs=float(parts["tcn"].abs().max()), attn_delta_max_abs=float(parts["attn_delta"].abs().max()),
                 gru_input_eq_ref=bool(torch.equal(parts["gru_input"], z_ref)),
                 attn_out_eq_gru_out=bool(torch.equal(parts["attn_out"], parts["gru_out"])),
                 y_eq_gru_only_ref=bool(torch.equal(y, y_ref)))
        # randomise every inner weight of both branches: nothing on the main path may move
        m2 = copy.deepcopy(m)
        g = torch.Generator().manual_seed(7)
        for name, prm in m2.named_parameters():
            if (name.startswith("tcn.") and not name.startswith("tcn.proj.")) or \
               (name.startswith("attn.") and not name.startswith("attn.o.")):
                prm.copy_(torch.randn(prm.shape, generator=g))
        y2, p2, _, _ = m2.forward_seq(feats, m2.zero_hidden(B, "cpu"))
        _, _, parts2 = m2.backbone(feats, m2.zero_hidden(B, "cpu"), return_parts=True)
        r.update(y_unchanged_inner_randomised=bool(torch.equal(y, y2) and torch.equal(p, p2)),
                 gru_input_unchanged=bool(torch.equal(parts["gru_input"], parts2["gru_input"])))
    # gradients: the zero projections learn; inner branch weights get exactly 0 at init (as designed)
    m.train()
    yg, pg, dg, _ = m.forward_seq(feats, m.zero_hidden(B, "cpu"))
    Y = torch.randn(B, T, 2)
    s = torch.ones(B, T)
    s[:, :99] = 0
    loss, _ = NL.compute_loss(yg, pg, dg, Y, s, NL.LossCfg())
    loss.backward()
    gn = lambda n: float(dict(m.named_parameters())[n].grad.abs().max())   # noqa: E731
    r.update(grad_tcn_proj=gn("tcn.proj.weight"), grad_attn_o=gn("attn.o.weight"),
             grad_tcn_layer0_conv=gn("tcn.layers.0.conv.weight"), grad_attn_q=gn("attn.q.weight"),
             grad_gru_in=gn("gru_in.weight"))
    say(f"  {r}")
    assert r["tcn_max_abs"] == 0.0 and r["attn_delta_max_abs"] == 0.0
    assert r["gru_input_eq_ref"] and r["attn_out_eq_gru_out"] and r["y_eq_gru_only_ref"]
    assert r["y_unchanged_inner_randomised"] and r["gru_input_unchanged"]
    assert r["grad_tcn_proj"] > 0 and r["grad_attn_o"] > 0 and r["grad_gru_in"] > 0
    assert r["grad_tcn_layer0_conv"] == 0.0 and r["grad_attn_q"] == 0.0
    RESULTS["check3"] = r
    say("  check 3 PASS")


# ------------------------------------------------------------------------------------------------ check 4
def check4(root: Path):
    say("== check 4: checkpoint round trip")
    torch.manual_seed(4)
    run = NL.RunDir("hybrid_ckpt_test", root / "runs")
    m = HY.HybridTCNGRU(**SMALL)
    dev = torch.device("cpu")
    cfg = TL.TrainCfg(lr=3e-3, amp=False)
    opt, params, _ = TL.build_optimizer(m, cfg, dev, None, False, lambda *a: None)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    ema = NL.ModelEMA(m, 0.9)
    B, T = 3, 250
    feats = torch.randn(B, T, 336)
    Y = torch.randn(B, T, 2).clamp(-2, 2)
    s = torch.ones(B, T)
    s[:, :99] = 0
    TL.FORWARD_ONLY = False
    m.train()
    step = 0
    for _ in range(3):
        hs = m.zero_hidden(B, dev)
        for c0 in range(0, T, 50):
            opt.zero_grad(set_to_none=True)
            y, p, d, nhs = m.forward_seq(feats[:, c0:c0 + 50], hs)
            loss, _ = NL.compute_loss(y, p, d, Y[:, c0:c0 + 50], s[:, c0:c0 + 50], NL.LossCfg())
            TL.optimizer_step(loss, opt, scaler, sched, params, 1.0)
            ema.update(step)
            step += 1
            hs = [h.detach() for h in nhs]
    path = TL.save_ckpt(run, 1, step, m, ema, opt, sched, scaler, dict(eval_wp=0.5, script="test_hybrid.py"))
    m.eval()
    with torch.no_grad():
        y_raw = run_chunks(m, feats, 60)[0]
        me = copy.deepcopy(m)
        ema.apply_to(me)
        y_ema = run_chunks(me, feats, 60)[0]
    rec = dict(ckpt=str(path), steps=step, raw_vs_ema_differ=bool(not torch.equal(y_raw, y_ema)))
    for w, ref_model, ref_y in (("raw", m, y_raw), ("ema", me, y_ema), ("auto", me, y_ema)):
        lm, ck, meta = HY.load_checkpoint_any(path, weights=w, dropout=0.1)
        lm.eval()
        same_sd = all(torch.equal(a, b) for a, b in zip(lm.state_dict().values(), ref_model.state_dict().values()))
        with torch.no_grad():
            yl = run_chunks(lm, feats, 60)[0]
        rec[w] = dict(weights_used=meta["weights_used"], format=meta["format"], state_equal=same_sd,
                      outputs_bitwise_equal=bool(torch.equal(yl, ref_y)), arch_equal=(lm.arch() == m.arch()))
        assert same_sd and torch.equal(yl, ref_y) and lm.arch() == m.arch() and meta["format"] == "hybrid"
    assert rec["raw"]["weights_used"] == "raw" and rec["ema"]["weights_used"] == "ema" and rec["auto"]["weights_used"] == "ema"
    assert rec["raw_vs_ema_differ"]
    # optimizer moments reload (ft_valid --optimizer-state load path)
    lm, ck, _ = HY.load_checkpoint_any(path, weights="ema")
    opt2, _, info = TL.build_optimizer(lm, TL.TrainCfg(lr=1e-4, amp=False), dev, ck, True, lambda *a: None)
    mom_eq = all(torch.equal(opt.state[p1]["exp_avg"], opt2.state[p2]["exp_avg"])
                 for p1, p2 in zip(opt.param_groups[0]["params"], opt2.param_groups[0]["params"]))
    rec["optimizer_reload"] = dict(loaded=info["loaded_optimizer_state"], adam_step=info.get("loaded_adam_step"),
                                   moments_equal=mom_eq)
    assert info["loaded_optimizer_state"] and mom_eq
    # --resume-style reload (trainloop.fit / fit_soft)
    m3 = HY.HybridTCNGRU.from_arch(ck["arch"])
    m3.load_state_dict(ck["model_state_dict"])
    e3 = NL.ModelEMA(m3)
    e3.load_state_dict(ck["ema_state_dict"])
    rec["resume_reload_ok"] = all(torch.equal(a, b) for a, b in zip(e3.shadow, ema.shadow))
    assert rec["resume_reload_ok"]
    # NL.load_checkpoint must refuse a hybrid checkpoint
    try:
        NL.load_checkpoint(path)
        refused = False
    except Exception as e:  # noqa: BLE001
        refused = type(e).__name__
    rec["NL_load_checkpoint_refuses"] = refused
    assert refused
    # GRU checkpoints go through the fallback unchanged
    g = NL.ResConnectomeAuxiliaryGRU(hidden_dim=32, head_dim=16)
    gopt = torch.optim.AdamW(g.parameters())
    gema = NL.ModelEMA(g)
    with torch.no_grad():
        for sh in gema.shadow:
            sh.add_(0.01)
    gpath = TL.save_ckpt(run, 2, 0, g, gema, gopt, torch.optim.lr_scheduler.LambdaLR(gopt, lambda s: 1.0),
                         torch.amp.GradScaler("cuda", enabled=False), dict(eval_wp=0.1))
    a1, _, ma = HY.load_checkpoint_any(gpath, weights="ema")
    a2, _, mb = NL.load_checkpoint(gpath, weights="ema")
    rec["gru_fallback"] = dict(type=type(a1).__name__, format=ma["format"],
                               equal=all(torch.equal(x, y) for x, y in zip(a1.state_dict().values(), a2.state_dict().values())))
    assert isinstance(a1, NL.ResConnectomeAuxiliaryGRU) and rec["gru_fallback"]["equal"]
    # proxies: scoped to the wrapped module, restored afterwards
    import ft_valid as FV
    import train_distill as TD
    import ft_valid_hybrid as FVH
    import train_distill_hybrid as TDH
    px = HY.NLProxy(dict(load_checkpoint=HY.load_checkpoint_any))
    rec["proxy"] = dict(override=px.load_checkpoint is HY.load_checkpoint_any, forwards=px.RunDir is NL.RunDir,
                        nextlib_untouched=NL.load_checkpoint is HY._NL_LOAD_CHECKPOINT,
                        fv_nl_is_nextlib=FV.NL is NL, td_nl_is_nextlib=TD.NL is NL)
    hcfg, rest = TDH.split_argv(["--dry-run", "--no-include-valid", "--labels-causal", "x.npy", "--w-la", "0"])
    rec["tdh_argv"] = dict(rest=rest, hcfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in hcfg.items()})
    assert "--no-export" in rest and "--name" in rest
    try:
        TDH.split_argv(["--hidden", "128"])
        rec["tdh_refuses_hidden"] = False
    except SystemExit:
        rec["tdh_refuses_hidden"] = True
    try:                       # a failing run must restore ft_valid's NL and sys.argv
        argv0 = list(sys.argv)
        FVH.main(["--init", str(root / "does_not_exist.pt"), "--fold", "H", "--dry-run", "--runs-root", str(root / "runs")])
        restored = False
    except Exception:  # noqa: BLE001
        restored = FV.NL is NL and sys.argv == argv0
    rec["fvh_restores_on_error"] = restored
    assert all(rec["proxy"].values()) and rec["tdh_refuses_hidden"] and restored
    rec["resume_arch"] = check4_resume_arch(root, run, path, gpath)
    say(f"  {json.dumps(rec, default=str)}")
    RESULTS["check4"] = rec
    say("  check 4 PASS")


def _save_small(run, epoch, **over):
    m = HY.HybridTCNGRU(**dict(SMALL, **over))
    o = torch.optim.AdamW(m.parameters())
    return TL.save_ckpt(run, epoch, 0, m, NL.ModelEMA(m), o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: 1.0),
                        torch.amp.GradScaler("cuda", enabled=False), dict(eval_wp=0.0)), m


def _expect_exit(fn, *a, **kw):
    try:
        fn(*a, **kw)
    except SystemExit as e:
        return str(e)
    return None


def check4_resume_arch(root: Path, run, path: Path, gpath: Path) -> dict:
    """regression (review finding): --resume with a hybrid checkpoint whose dilations / attention window differ
    (no parameter-shape change, so strict load_state_dict accepts it) must be refused, by train_distill_hybrid
    (vs the --hy-* flags) and ft_valid_hybrid (vs --init), before any run dir is created."""
    import train_distill as TD
    import ft_valid as FV
    import ft_valid_hybrid as FVH
    import train_distill_hybrid as TDH
    r = {}
    p_dil, m_dil = _save_small(run, 3, tcn_dilations=(2, 4, 8, 16))
    p_win, m_win = _save_small(run, 4, attn_window=32)
    base = HY.HybridTCNGRU(**SMALL)
    # the silent-accept premise: same parameter shapes, strict load passes
    m_dil.load_state_dict(base.state_dict(), strict=True)
    m_win.load_state_dict(base.state_dict(), strict=True)
    r["diff_dilations"] = {k: [str(x) for x in v] for k, v in HY.arch_diff(m_dil.arch(), base.arch()).items()}
    r["diff_window"] = {k: [str(x) for x in v] for k, v in HY.arch_diff(m_win.arch(), base.arch()).items()}
    assert set(r["diff_dilations"]) == {"tcn_dilations"} and set(r["diff_window"]) == {"attn_window"}
    assert HY.arch_diff(dict(base.arch(), dropout=0.3), base.arch()) == {}
    assert HY.require_same_arch(path, base.arch(), "x")["model"] == HY.MODEL_NAME
    r["require_same_arch_dilations"] = _expect_exit(HY.require_same_arch, p_dil, base.arch(), "the --hy-* model")
    r["require_same_arch_gru_ckpt"] = _expect_exit(HY.require_same_arch, gpath, base.arch(), "the --hy-* model")
    assert r["require_same_arch_dilations"] and "tcn_dilations" in r["require_same_arch_dilations"]
    assert r["require_same_arch_gru_ckpt"] and "not a" in r["require_same_arch_gru_ckpt"]
    # train_distill_hybrid.main: refused before TD.main (no run dir); matching flags pass the check
    small_flags = ["--hy-hidden", "32", "--hy-u-dim", "16", "--hy-tcn-ch", "16", "--hy-attn-head-dim", "8",
                   "--head-dim", "16"]
    td_root = root / "runs_resume_probe"
    common = ["--dry-run", "--no-include-valid", "--labels-causal", str(root / "missing_labels.npy"), "--w-la", "0",
              "--runs-root", str(td_root)]
    argv0 = list(sys.argv)
    msg = _expect_exit(TDH.main, common + small_flags + ["--hy-dilations", "2,4,8,16", "--resume", str(path)])
    r["tdh_mismatch_dilations"] = msg
    msg2 = _expect_exit(TDH.main, common + small_flags + ["--hy-attn-window", "32", "--resume", str(path)])
    r["tdh_mismatch_window"] = msg2
    assert msg and "tcn_dilations" in msg and msg2 and "attn_window" in msg2
    try:                       # matching arch: passes the check, then fails on the missing label file (no data read)
        TDH.main(common + small_flags + ["--dropout", "0.3", "--resume", str(path)])
        r["tdh_match"] = "ran?"
    except SystemExit as e:
        r["tdh_match"] = f"SystemExit: {e}"
    except Exception as e:  # noqa: BLE001
        r["tdh_match"] = f"{type(e).__name__}: ...{str(e)[-60:]}"
    assert "arch differs" not in r["tdh_match"] and "missing_labels" in r["tdh_match"], r["tdh_match"]
    r["tdh_no_run_dir"] = not td_root.exists() or not any(td_root.iterdir())
    r["tdh_restored"] = TD.NL is NL and sys.argv == argv0
    assert r["tdh_no_run_dir"] and r["tdh_restored"]
    # ft_valid_hybrid.check_resume: vs --init
    r["fvh_same"] = FVH.check_resume(str(path), str(path))
    r["fvh_no_resume"] = FVH.check_resume(str(path), None)
    r["fvh_window"] = _expect_exit(FVH.check_resume, str(path), str(p_win))
    r["fvh_gru_init_hybrid_resume"] = _expect_exit(FVH.check_resume, str(gpath), str(path))
    r["fvh_hybrid_init_gru_resume"] = _expect_exit(FVH.check_resume, str(path), str(gpath))
    r["fvh_gru_gru"] = FVH.check_resume(str(gpath), str(gpath))
    assert r["fvh_same"] is True and r["fvh_no_resume"] is False and r["fvh_gru_gru"] is False
    assert r["fvh_window"] and "attn_window" in r["fvh_window"]
    assert r["fvh_gru_init_hybrid_resume"] and r["fvh_hybrid_init_gru_resume"]
    fv_root = root / "runs_resume_probe_fv"
    msg = _expect_exit(FVH.main, ["--init", str(path), "--resume", str(p_dil), "--fold", "H", "--dry-run",
                                  "--runs-root", str(fv_root)])
    r["fvh_main_mismatch"] = msg
    r["fvh_no_run_dir"] = not fv_root.exists() or not any(fv_root.iterdir())
    r["fvh_restored"] = FV.NL is NL and sys.argv == argv0
    assert msg and "tcn_dilations" in msg and r["fvh_no_run_dir"] and r["fvh_restored"]
    return r


# ------------------------------------------------------------------------------------------------ checks 5-6
def _run_cli(args, log_path: Path, timeout=1800):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B"] + args, cwd=str(HERE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
    log_path.write_text(p.stdout + "\n---- stderr ----\n" + p.stderr, encoding="utf-8")
    return p.returncode, p.stdout, p.stderr, time.time() - t0


def check5(root: Path):
    say("== check 5: train_distill_hybrid.py --dry-run")
    args = ["train_distill_hybrid.py", "--dry-run", "--no-include-valid", "--batch", "64", "--seed", "42",
            "--labels-causal", "labels/trainC_causal_mean.npy", "--labels-la", "labels/trainLA_LAe2e_la.npy",
            "--w-la", "0.5", "--alpha", "0.0", "--runs-root", str(root / "runs")]
    rc, out, err, sec = _run_cli(args, root / "check5_stdout.txt")
    tail = "\n".join(out.strip().splitlines()[-12:])
    say(tail)
    if rc != 0:
        say(err[-3000:])
    m = re.search(r"epoch 1 eval \((\d+) seqs, EMA\): WP ([-\d.]+) \(t0 ([-\d.]+) t1 ([-\d.]+)\)", out)
    rd = re.search(r"run dir (\S+) device", out)
    assert rc == 0 and m and rd, f"exit {rc}"
    run_dir = Path(rd.group(1))
    ck = run_dir / "checkpoints" / "epoch001.pt"
    split = json.loads((run_dir / "split.json").read_text())
    cfg = json.loads((run_dir / "config.json").read_text())
    import softlabels as SL
    hj = json.loads((run_dir / "hybrid.json").read_text())
    rec = dict(exit=rc, seconds=round(sec, 1), eval_line=m.group(0), run_dir=str(run_dir), checkpoint=str(ck),
               n_train_items=split["n_train_items"], eval_groups=split["eval_groups"],
               arch_model=cfg["arch"].get("model"), export=cfg["train_cfg"]["export"],
               weights_unchanged=("dry run: weights unchanged" in out),
               config_argv0=Path(cfg["argv"][0]).name, hybrid_json_argv0=Path(hj["argv"][0]).name,
               hybrid_json_cfg=hj["hybrid_cfg"], hybrid_json_arch_eq=(HY.arch_diff(hj["arch"], cfg["arch"]) == {}),
               valid_provenance=SL.valid_provenance(ck))
    say(f"  {rec}")
    assert ck.exists() and rec["arch_model"] == HY.MODEL_NAME and rec["export"] is False and rec["weights_unchanged"]
    assert rec["n_train_items"] + len(rec["eval_groups"]) <= 4
    assert rec["config_argv0"] == "train_distill.py" and rec["hybrid_json_argv0"] == "train_distill_hybrid.py"
    assert rec["hybrid_json_arch_eq"] and rec["hybrid_json_cfg"]["tcn_dilations"] == [1, 2, 4, 8]
    assert rec["valid_provenance"] == []          # --no-include-valid, train-only label producers
    # --resume with different --hy-* flags is refused before a run dir is created
    before = set((root / "runs").iterdir())
    rc2, out2, err2, _ = _run_cli(args + ["--hy-dilations", "2,4,8,16", "--resume", str(ck)],
                                  root / "check5_resume_mismatch_stdout.txt", timeout=600)
    rec["resume_mismatch"] = dict(exit=rc2, refused=("arch differs" in (out2 + err2) and "tcn_dilations" in (out2 + err2)),
                                  new_run_dirs=len(set((root / "runs").iterdir()) - before),
                                  message=[ln for ln in (out2 + err2).splitlines() if "arch differs" in ln][:1])
    say(f"  resume mismatch: {rec['resume_mismatch']}")
    assert rc2 != 0 and rec["resume_mismatch"]["refused"] and rec["resume_mismatch"]["new_run_dirs"] == 0
    RESULTS["check5"] = rec
    say("  check 5 PASS")
    return ck


def check6(root: Path, ck: Path):
    say("== check 6: ft_valid_hybrid.py --init <check-5 checkpoint> --fold H --dry-run")
    args = ["ft_valid_hybrid.py", "--init", str(ck), "--fold", "H", "--dry-run", "--runs-root", str(root / "runs")]
    rc, out, err, sec = _run_cli(args, root / "check6_stdout.txt")
    tail = "\n".join(out.strip().splitlines()[-10:])
    say(tail)
    if rc != 0:
        say(err[-3000:])
    m = re.search(r"epoch 1 eval \((\d+) seqs, EMA\): WP ([-\d.]+) \(t0 ([-\d.]+) t1 ([-\d.]+)\)", out)
    rd = re.search(r"run dir (\S+)\s+device", out)
    assert rc == 0 and m and rd, f"exit {rc}"
    run_dir = Path(rd.group(1))
    cfg = json.loads((run_dir / "config.json").read_text())
    split = json.loads((run_dir / "split.json").read_text())
    rec = dict(exit=rc, seconds=round(sec, 1), eval_line=m.group(0), run_dir=str(run_dir),
               init_format=cfg["init_meta"]["format"], init_weights=cfg["init_meta"]["weights_used"],
               loaded_optimizer=("loaded_state=True" in out), n_train=split["n_train"], n_eval=split["n_eval"],
               export=cfg["train_cfg"]["export"], weights_unchanged=("dry run: weights unchanged" in out),
               new_checkpoint=(run_dir / "checkpoints" / "epoch001.pt").exists())
    import softlabels as SL
    hj = json.loads((run_dir / "hybrid.json").read_text())
    new_ck = run_dir / "checkpoints" / "epoch001.pt"
    init_prov = SL.valid_provenance(ck)
    rec.update(config_argv0=Path(cfg["argv"][0]).name, hybrid_json_argv0=Path(hj["argv"][0]).name,
               train_groups=split["train_groups"], init_valid_provenance=init_prov,
               valid_provenance=SL.valid_provenance(new_ck))
    say(f"  {rec}")
    assert rec["init_format"] == "hybrid" and rec["export"] is False and rec["weights_unchanged"] and rec["new_checkpoint"]
    assert rec["n_train"] + rec["n_eval"] <= 4
    # provenance regression: an ft_valid_hybrid record is an ft_valid.py record -> train groups + the init chain
    assert rec["config_argv0"] == "ft_valid.py" and rec["hybrid_json_argv0"] == "ft_valid_hybrid.py"
    assert init_prov is not None and rec["valid_provenance"] == sorted(set(split["train_groups"]) | set(init_prov))
    # --resume whose arch differs from --init is refused before a run dir is created
    mm_ck, _ = _save_small(NL.RunDir("hybrid_resume_mismatch_src", root / "runs_src"), 1)
    before = set((root / "runs").iterdir())
    rc2, out2, err2, _ = _run_cli(args + ["--resume", str(mm_ck)], root / "check6_resume_mismatch_stdout.txt", timeout=600)
    rec["resume_mismatch"] = dict(exit=rc2, refused=("arch differs" in (out2 + err2)),
                                  new_run_dirs=len(set((root / "runs").iterdir()) - before),
                                  message=[ln[:200] for ln in (out2 + err2).splitlines() if "arch differs" in ln][:1])
    say(f"  resume mismatch: {rec['resume_mismatch']}")
    assert rc2 != 0 and rec["resume_mismatch"]["refused"] and rec["resume_mismatch"]["new_run_dirs"] == 0
    RESULTS["check6"] = rec
    say("  check 6 PASS")


# ------------------------------------------------------------------------------------------------ check 7
def _time_model(m, B=64, chunk=1000, T=20000, warm=2, timed=3):
    dev = torch.device("cuda")
    m = m.to(dev).train()
    g = torch.Generator(device=dev).manual_seed(0)
    feats = torch.randn(B, chunk, 336, device=dev, generator=g)          # one chunk, reused (values don't matter)
    Y = torch.randn(B, chunk, 2, device=dev, generator=g).clamp(-2, 2)
    s = torch.ones(B, chunk, device=dev)
    lcfg = NL.LossCfg()
    scaler = torch.amp.GradScaler("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    times = []
    for it in range(warm + timed):
        torch.cuda.synchronize()
        t0 = time.time()
        hs = m.zero_hidden(B, dev)
        for c in range(T // chunk):
            m.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                y, p, d, nhs = m.forward_seq(feats, hs)
                loss, _ = NL.compute_loss(y, p, d, Y, s, lcfg)
            scaler.scale(loss).backward()
            hs = [h.detach() for h in nhs]
        torch.cuda.synchronize()
        if it >= warm:
            times.append(time.time() - t0)
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 30
    m.zero_grad(set_to_none=True)
    return dict(s_per_batch=float(np.mean(times)), s_per_batch_each=[round(t, 3) for t in times], peak_gb=round(peak, 3),
                params=sum(p.numel() for p in m.parameters()))


def check7():
    say("== check 7: GPU timing (B=64, T=20000, 1000-row chunks, AMP fp16, fwd+bwd, no optimizer step)")
    assert torch.cuda.is_available()
    free, total = torch.cuda.mem_get_info()
    say(f"  GPU free {free / 2 ** 30:.2f} / {total / 2 ** 30:.2f} GB before timing (a training chain shares the GPU)")
    if free < 3.5 * 2 ** 30:
        raise SystemExit("not enough free GPU memory for the timing check")
    NL.seed_everything(42, deterministic=True)           # the toolkit's training mode
    rec = {}
    for tag, mk in (("gru256_highway", lambda: NL.ResConnectomeAuxiliaryGRU(hidden_dim=256, n_layers=2)),
                    ("hybrid", lambda: HY.HybridTCNGRU())):
        m = mk()
        r = _time_model(m)
        rec[tag] = r
        say(f"  {tag}: {r}")
        del m
        torch.cuda.empty_cache()
    rec["ratio_hybrid_over_gru256"] = rec["hybrid"]["s_per_batch"] / rec["gru256_highway"]["s_per_batch"]
    rec["note"] = ("feats/X for the whole batch (~2.3 GB at B=64 in training) are not included in peak_gb; "
                   "timings taken while another training process uses the same GPU")
    say(f"  ratio hybrid / gru256 = {rec['ratio_hybrid_over_gru256']:.2f}")
    RESULTS["check7"] = rec
    say("  check 7 done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--gpu-timing", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of check numbers")
    a = ap.parse_args()
    root = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="test_hybrid_"))
    root.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    want = lambda k: (only is None and (k in "1234" or (k in "56" and (a.cli or a.all)) or (k == "7" and (a.gpu_timing or a.all)))) or (only is not None and k in only)   # noqa: E731
    say(f"output root {root}")
    t0 = time.time()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if want("1"):
        check1()
    if want("2"):
        check2()
    if want("3"):
        check3()
    if want("4"):
        check4(root)
    ck = None
    if want("5"):
        ck = check5(root)
    if want("6"):
        if ck is None:
            cands = sorted((root / "runs").glob("hybrid_distill_*_DRY_*/checkpoints/epoch001.pt"))
            assert cands, "check 6 needs check 5's checkpoint"
            ck = cands[-1]
        check6(root, ck)
    if want("7"):
        check7()
    m = HY.HybridTCNGRU()
    RESULTS["default_model"] = dict(arch=m.arch(), params=m.param_breakdown(), step_macs=m.step_macs())
    out = root / f"results_{int(time.time())}.json"
    out.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    say(f"ALL REQUESTED CHECKS PASSED in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
