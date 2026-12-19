"""Checks for archfam.py / train_distill_arch.py / ft_valid_arch.py (StreamTransformer and MinGRUStack).

  python -B test_archfam.py [--out DIR] [--cli] [--gpu-timing] [--all] [--only 1,2,...]
    default : checks 1-4 (CPU, random data, no real data, no GPU)
    --cli   : + check 5 (forward-only CLI dry runs on real data, <= 4 sequences each; GPU if available)
    --gpu-timing : + check 6 (GPU forward+backward timing on random tensors, no optimizer step)

 1. causality: d y_t / d x_{t+k} = 0 (k >= 1) for y_direct, p_logits and delta through a chunked (7-row) forward
    with the state carried WITH gradient across chunk boundaries; bitwise perturbation test (perturb rows > t0 ->
    rows <= t0 unchanged); the window / memory reaches where it should (tfm: row t-(W-1) per layer; mingru: row 0).
 2. chunk invariance: whole-sequence forward == chunked forward (chunks 7, 60, 1000, 1-row steps on a prefix),
    outputs and final state, fp32 tolerance and fp64 tight; == an independent fp64 reference (tfm: explicit per-row
    windowed attention with the sink and relative bias; mingru: sequential h_t = a_t h_{t-1} + b_t), incl. first rows.
 3. non-finite: NaN/inf in the input at row t never reaches rows < t (bitwise equal to the clean run), first
    non-finite row == t, the other sequence untouched; chunks 7 / 64 / whole; eval and train mode.
 4. checkpoint round trip: TL.save_ckpt-format payload after real optimizer steps (raw != EMA) ->
    archfam.load_checkpoint_any raw / ema / auto (strict, identical outputs); NL.load_checkpoint refuses it; GRU and
    hybrid checkpoints still load through load_checkpoint_any; require_same_arch refuses a window / sub change.
 5. train_distill_arch.py --dry-run (tfm and mingru, subprocess) runs end to end and prints the eval line;
    arch.json records argv + config; ft_valid_arch.py --init <that checkpoint> --fold H --dry-run runs end to end.
 6. GPU timing B=16, T=20000 in 1000-row chunks, AMP fp16, NL.compute_loss forward+backward, no optimizer step:
    gru 2x256 highway vs tfm (default) vs mingru (default) vs hybrid; s/batch and peak memory.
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
import archfam as AF          # noqa: E402

SMALL_TFM = dict(dim=32, n_layers=2, attn_heads=2, attn_head_dim=8, attn_window=16, ff_dim=64, head_dim=16)
SMALL_MGU = dict(dim=32, n_layers=2, expand=1, ff_dim=64, sub=4, head_dim=16)
RESULTS = {}


def say(*a):
    print(*a, flush=True)


def models(dropout=0.0, small=True):
    if small:
        return (("tfm", AF.StreamTransformer(dropout=dropout, **SMALL_TFM)),
                ("tfm_ev", AF.StreamTransformer(dropout=dropout, event_slots=8, head="spread", **SMALL_TFM)),
                ("mingru", AF.MinGRUStack(dropout=dropout, **SMALL_MGU)))
    return (("tfm", AF.StreamTransformer(dropout=dropout)),
            ("tfm_ev", AF.StreamTransformer(dropout=dropout, event_slots=32, head="spread")),
            ("mingru", AF.MinGRUStack(dropout=dropout)))


def mark(feats, rate=0.2, seed=0):
    """plant quote-change markers (a6 sentinel) on a random `rate` of rows, so the event memory is exercised."""
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(feats.shape[:2], generator=g) < rate
    feats = feats.detach().clone()
    feats[..., AF.lbf.A6_COL] = torch.where(m, torch.full_like(feats[..., 0], AF.lbf.MARKER_VALUE), feats[..., AF.lbf.A6_COL])
    return feats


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


# ------------------------------------------------------------------------------------------------ references
@torch.no_grad()
def ref_tfm(m: AF.StreamTransformer, feats):
    """explicit per-row attention: window W (incl. the row itself) + the last E marker rows at or before t (rank bias)
    + sink slot, one softmax; fp64, eval. The heads are the model's own modules."""
    x = m.input_proj(m.in_norm(feats))
    B, T, _ = x.shape
    marker = AF.marker_from_feats(feats)
    for lyr in m.layers:
        at = lyr.attn
        H, dh, W, E = at.n_heads, at.head_dim, at.window, at.E
        n = at.norm(x)
        q = at.q(n) * (dh ** -0.5)
        kv = at.kv(n)
        k, v = kv[..., :dh], kv[..., dh:]
        kve = at.kv_ev(n) if E > 0 else None
        o = torch.zeros(B, T, H * dh, dtype=x.dtype)
        for b in range(B):
            for t in range(T):
                j0 = max(0, t - W + 1)
                kk, vv = k[b, j0:t + 1], v[b, j0:t + 1]                                  # (n,dh)
                qt = q[b, t].reshape(H, dh)
                s = qt @ kk.T + at.rel[:, t - torch.arange(j0, t + 1)]                     # (H,n)
                vals = [vv]
                parts = [s]
                if E > 0:
                    rows = [r for r in range(t + 1) if bool(marker[b, r])][-E:][::-1]     # newest first
                    if rows:
                        ke, ve = kve[b, rows, :dh], kve[b, rows, dh:]
                        parts.append(qt @ ke.T + at.rel_ev[:, :len(rows)])
                        vals.append(ve)
                sk = (qt @ at.sink_k)[:, None] + at.sink_b[:, None]                        # (H,1)
                p = torch.softmax(torch.cat(parts + [sk], -1), -1)
                vall = torch.cat(vals, 0)
                ot = p[:, :-1] @ vall + p[:, -1:] * at.sink_v
                o[b, t] = ot.reshape(H * dh)
        x = x + at.o(o)
        x = x + lyr.mlp(x)
    h = m.out_norm(x)
    return m.head_direct(h), m.head_p(h)


@torch.no_grad()
def ref_mingru(m: AF.MinGRUStack, feats):
    x = m.input_proj(m.in_norm(feats))
    B, T, _ = x.shape
    for blk in m.layers:
        L = blk.rnn
        zl, g = L.zg(L.norm(x)).chunk(2, dim=-1)
        a = torch.exp(torch.clamp(F.logsigmoid(-zl), min=AF.LOGA_MIN))
        h = torch.zeros(B, L.inner, dtype=x.dtype)
        hs = []
        for t in range(T):
            h = a[:, t] * h + (1 - a[:, t]) * g[:, t]
            hs.append(h)
        x = x + L.o(torch.stack(hs, 1))
        x = x + blk.mlp(x)
    h = m.out_norm(x)
    return m.head_direct(h), m.head_p(h)


# ------------------------------------------------------------------------------------------------ check 1
def check_rankbias():
    """archfam.RankBias (bincount backward) == plain advanced indexing, forward bitwise and gradient to 1e-12 (fp64)."""
    torch.manual_seed(0)
    H, E, B, T, Pk = 4, 8, 3, 50, 23
    rel = torch.randn(H, E, dtype=torch.float64, requires_grad=True)
    rank = torch.randint(0, E, (B, T, Pk))
    g = torch.randn(B, T, H, Pk, dtype=torch.float64)
    (ga,) = torch.autograd.grad((AF.RankBias.apply(rel, rank) * g).sum(), rel)
    (gb,) = torch.autograd.grad((rel[:, rank].permute(1, 2, 0, 3) * g).sum(), rel)
    fwd = float((AF.RankBias.apply(rel, rank) - rel[:, rank].permute(1, 2, 0, 3)).abs().max())
    assert fwd == 0.0 and float((ga - gb).abs().max()) < 1e-12
    return dict(forward_max_diff=fwd, grad_max_diff=float((ga - gb).abs().max()))


def check1():
    say("== check 1: causality")
    rec = {"rankbias": check_rankbias()}
    say(f"  rank-bias custom gradient vs autograd: {rec['rankbias']}")
    for tag, m in models(dropout=0.0):
        torch.manual_seed(1)
        m.train()                                                       # delta head on
        B, T = 2, 200
        feats = mark(torch.randn(B, T, 336), 0.2, 7).requires_grad_(True)
        y, p, d, _ = run_chunks(m, feats, 7)                            # state carried WITH grad
        assert d is not None
        g = torch.Generator().manual_seed(5)
        wy, wp, wd = (torch.randn(B, 2, generator=g) for _ in range(3))
        ts = [0, 1, 6, 7, 8, 15, 16, 17, 31, 32, 63, 64, 100, 150, T - 2, T - 1]
        worst_future, min_now, reach = 0.0, float("inf"), []
        for t in ts:
            obj = (y[:, t] * wy).sum() + (p[:, t] * wp).sum() + (d[:, t] * wd).sum()
            (gr,) = torch.autograd.grad(obj, feats, retain_graph=True)
            fut = float(gr[:, t + 1:].abs().max()) if t + 1 < T else 0.0
            worst_future = max(worst_future, fut)
            min_now = min(min_now, float(gr[:, t].abs().max()))
            if t >= 100:
                if tag == "tfm":            # 2 layers x (W-1) rows back must still be reached, one row further not
                    W = m.attn_window
                    reach.append((float(gr[:, t - 2 * (W - 1)].abs().max()), float(gr[:, :t - 2 * (W - 1)].abs().max())))
                elif tag == "tfm_ev":       # the event memory reaches past the row windows
                    W = m.attn_window
                    reach.append((float(gr[:, :t - 2 * (W - 1)].abs().max()), None))
                else:
                    reach.append((float(gr[:, 0].abs().max()), None))
        with torch.no_grad():
            f0 = feats.detach().clone()
            y0, p0, d0, _ = run_chunks(m, f0, 7)
            bit, worst_prefix = True, 0.0
            for t0 in (0, 6, 7, 50, 99, 140):
                f1 = f0.clone()
                f1[:, t0 + 1:] += torch.randn_like(f1[:, t0 + 1:]) * 3.0
                y1, p1, d1, _ = run_chunks(m, f1, 7)
                bit &= bool(torch.equal(y0[:, :t0 + 1], y1[:, :t0 + 1]) and torch.equal(p0[:, :t0 + 1], p1[:, :t0 + 1])
                            and torch.equal(d0[:, :t0 + 1], d1[:, :t0 + 1]))
                worst_prefix = max(worst_prefix, float((y0[:, :t0 + 1] - y1[:, :t0 + 1]).abs().max()),
                                   float((p0[:, :t0 + 1] - p1[:, :t0 + 1]).abs().max()), float((d0[:, :t0 + 1] - d1[:, :t0 + 1]).abs().max()))
                bit &= not torch.equal(y0[:, t0 + 1:], y1[:, t0 + 1:])
        # the event model's key list length (E + events in the chunk) changes when future markers change, so its prefix
        # rows are equal only up to float rounding (the gradient test above is the exact causality guarantee); the
        # others must be bitwise equal
        if tag == "tfm_ev":
            bit = worst_prefix < 1e-5
        r = dict(T=T, rows_checked=len(ts), max_abs_grad_future=worst_future, min_max_abs_grad_current=min_now,
                 reach=reach, perturbation_prefix_ok=bit, perturbation_prefix_max_diff=worst_prefix)
        say(f"  [{tag}] {r}")
        assert worst_future == 0.0, "future rows influence the output"
        assert min_now > 0 and bit
        assert all(a > 0 for a, _ in reach), "the receptive field is shorter than designed"
        if tag == "tfm":
            assert all(b == 0.0 for _, b in reach), "the transformer sees past its receptive field"
        rec[tag] = r
    RESULTS["check1"] = rec
    say("  check 1 PASS")


# ------------------------------------------------------------------------------------------------ check 2
def check2():
    say("== check 2: chunk invariance + independent references")
    rec = {}
    for tag, m in models(dropout=0.0):
        m.eval()
        B, T = 3, 260
        torch.manual_seed(2)
        feats = mark(torch.randn(B, T, 336), 0.2, 8)
        r = {}
        with torch.no_grad():
            for dt, tol in ((torch.float32, 2e-4), (torch.float64, 1e-10)):
                mm = copy.deepcopy(m).to(dt)
                f = feats.to(dt)
                yw, pw, _, hw = run_chunks(mm, f, T)
                worst = 0.0
                for c in (7, 60, 1000):
                    yc, pc, _, hc = run_chunks(mm, f, c)
                    worst = max(worst, float((yc - yw).abs().max()), float((pc - pw).abs().max()))
                    for a, b in zip(hc, hw):
                        if a.dtype.is_floating_point:
                            worst = max(worst, float((a.float() - b.float()).abs().max()))
                        else:
                            assert torch.equal(a, b)
                # 1-row steps on a prefix
                hs = mm.zero_hidden(B, "cpu")
                ys = []
                for t in range(40):
                    y1, _, _, hs = mm.forward_seq(f[:, t:t + 1], hs)
                    ys.append(y1)
                worst = max(worst, float((torch.cat(ys, 1) - yw[:, :40]).abs().max()))
                r[f"chunk_invariance_{str(dt)[6:]}"] = worst
                assert worst < tol, (tag, dt, worst)
                if dt == torch.float64:
                    yr, pr = (ref_tfm if tag.startswith("tfm") else ref_mingru)(mm, f)
                    dref = max(float((yr - yw).abs().max()), float((pr - pw).abs().max()))
                    r["vs_reference_fp64"] = dref
                    r["first_rows_vs_reference"] = float((yr[:, :20] - yw[:, :20]).abs().max())
                    assert dref < 1e-9, (tag, dref)
        say(f"  [{tag}] {r}")
        rec[tag] = r
    RESULTS["check2"] = rec
    say("  check 2 PASS")


# ------------------------------------------------------------------------------------------------ check 3
def _bad_rows(y, p):
    return (~(torch.isfinite(y).all(-1) & torch.isfinite(p).all(-1))).nonzero().flatten().tolist()


def check3():
    say("== check 3: non-finite input at row t")
    rec = {}
    B, T = 2, 300
    torch.manual_seed(12)
    feats = mark(torch.randn(B, T, 336), 0.2, 9)
    for tag, m in models(dropout=0.0):
        out = []
        for mode in ("eval", "train"):
            m.train(mode == "train")
            with torch.no_grad():
                clean = {c: run_chunks(m, feats, c)[:2] for c in (7, 64, T)}
                for kind, val in (("nan", float("nan")), ("inf", float("inf"))):
                    for t in (0, 15, 16, 40, 100, 200):
                        f = feats.clone()
                        f[0, t, 5] = val
                        for c in (7, 64, T):
                            y, p, _, _ = run_chunks(m, f, c)
                            bad = _bad_rows(y[0], p[0])
                            prefix_eq = bool(torch.equal(y[0, :t], clean[c][0][0, :t]) and torch.equal(p[0, :t], clean[c][1][0, :t]))
                            other_eq = bool(torch.equal(y[1], clean[c][0][1]) and torch.equal(p[1], clean[c][1][1]))
                            ok = bool(bad) and bad[0] == t and prefix_eq and other_eq
                            out.append(dict(mode=mode, kind=kind, t=t, chunk=c, first_bad=(bad[0] if bad else None),
                                            n_bad=len(bad), prefix_bitwise_equal=prefix_eq, other_seq_equal=other_eq, ok=ok))
                            assert ok, (tag, out[-1])
        rec[tag] = dict(cases=len(out), all_ok=all(o["ok"] for o in out),
                        n_bad_whole_t100={o["kind"]: o["n_bad"] for o in out if o["t"] == 100 and o["chunk"] == T and o["mode"] == "eval"})
        say(f"  [{tag}] {rec[tag]}")
    RESULTS["check3"] = rec
    say("  check 3 PASS")


# ------------------------------------------------------------------------------------------------ check 4
def check4(root: Path):
    say("== check 4: checkpoint round trip")
    import trainloop as TL
    rec = {}
    for tag, m in models(dropout=0.1):
        torch.manual_seed(3)
        m.train()
        ema = NL.ModelEMA(m, 0.9)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        B, T = 2, 64
        for step in range(5):
            feats = mark(torch.randn(B, T, 336), 0.2, step)
            y, p, d, _ = m.forward_seq(feats, m.zero_hidden(B, "cpu"))
            loss = (y ** 2).mean() + (p ** 2).mean() + (d ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema.update(step)
        m.eval()
        payload = dict(epoch=1, global_step=5, best_val_wp=0.5, model_state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()},
                       ema_state_dict=ema.state_dict(), optimizer_state_dict=opt.state_dict(), arch=m.arch())
        path = root / f"ck_{tag}.pt"
        torch.save(payload, path)
        torch.manual_seed(4)
        feats = mark(torch.randn(B, 100, 336), 0.2, 4)
        with torch.no_grad():
            y_raw = run_chunks(m, feats, 30)[0]
            me = copy.deepcopy(m)
            ema.apply_to(me)
            y_ema = run_chunks(me, feats, 30)[0]
            assert not torch.allclose(y_raw, y_ema), "raw == EMA, the test is void"
            r = {}
            for w, ref in (("raw", y_raw), ("ema", y_ema), ("auto", y_ema)):
                lm, ck, meta = AF.load_checkpoint_any(path, weights=w, dropout=0.1)
                lm.eval()
                yl = run_chunks(lm, feats, 30)[0]
                r[w] = dict(max_abs_diff=float((yl - ref).abs().max()), format=meta["format"], weights_used=meta["weights_used"],
                            arch_eq=(AF.arch_diff(meta["arch"], m.arch()) == {}))
                assert r[w]["max_abs_diff"] == 0.0 and r[w]["arch_eq"] and r[w]["format"] == tag.split("_")[0]
            try:
                NL.load_checkpoint(path)
                r["nl_refuses"] = False
            except Exception as e:          # noqa: BLE001
                r["nl_refuses"] = type(e).__name__
            assert r["nl_refuses"]
            # arch guard: same shapes, different function
            other = dict(m.arch())
            key = "sub" if tag == "mingru" else ("event_slots" if tag == "tfm_ev" else "attn_window")
            other[key] = other[key] + 1
            try:
                AF.require_same_arch(path, other, "flags")
                r["guard_refuses"] = False
            except SystemExit as e:
                r["guard_refuses"] = ("arch differs" in str(e))
            assert r["guard_refuses"]
            r["guard_accepts_same"] = AF.require_same_arch(path, m.arch(), "flags") is not None
        say(f"  [{tag}] {r}")
        rec[tag] = r
    # GRU + hybrid checkpoints still load through the generic loader
    import hybrid as HY
    g = NL.ResConnectomeAuxiliaryGRU(hidden_dim=16, n_layers=2)
    gp = root / "ck_gru.pt"
    torch.save(dict(model_state_dict=g.state_dict(), arch=g.arch(), epoch=1), gp)
    lm, _, meta = AF.load_checkpoint_any(gp, weights="raw")
    assert isinstance(lm, NL.ResConnectomeAuxiliaryGRU) and meta["weights_used"] == "raw"
    h = HY.HybridTCNGRU(u_dim=16, hidden_dim=32, tcn_channels=16, attn_heads=2, attn_head_dim=8, attn_window=8, head_dim=16)
    hp = root / "ck_hyb.pt"
    torch.save(dict(model_state_dict=h.state_dict(), arch=h.arch(), epoch=1), hp)
    lm, _, meta = AF.load_checkpoint_any(hp, weights="raw")
    assert isinstance(lm, HY.HybridTCNGRU) and meta["format"] == "hybrid"
    rec["gru_and_hybrid_passthrough"] = True
    RESULTS["check4"] = rec
    say("  check 4 PASS")


# ------------------------------------------------------------------------------------------------ check 5
def _run_cli(args, log_path: Path, timeout=1800):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-B"] + args, cwd=str(HERE), capture_output=True, text=True,
                       encoding="utf-8", errors="replace", env=env, timeout=timeout)
    log_path.write_text(p.stdout + "\n---- stderr ----\n" + p.stderr, encoding="utf-8")
    return p.returncode, p.stdout, p.stderr, time.time() - t0


def check5(root: Path):
    say("== check 5: CLI dry runs on real data (train_distill_arch.py, ft_valid_arch.py)")
    rec = {}
    eval_re = r"epoch 1 eval \((\d+) seqs, EMA\): WP ([-\d.]+) \(t0 ([-\d.]+) t1 ([-\d.]+)\)"
    for kind, extra in (("tfm", []), ("tfm_ev", ["--ar-events", "32", "--ar-head", "spread"]), ("mingru", [])):
        args = ["train_distill_arch.py", "--arch", kind.split("_")[0], "--dry-run", "--no-include-valid", "--batch", "64", "--seed", "42",
                "--labels-causal", "labels/trainC_causal_mean.npy", "--labels-la", "labels/trainLA_LAe2e_la.npy",
                "--w-la", "0.5", "--alpha", "0.0", "--runs-root", str(root / "runs"), "--base-cache", "none"] + extra
        rc, out, err, sec = _run_cli(args, root / f"check5_{kind}_pretrain.txt")
        say("\n".join(out.strip().splitlines()[-6:]))
        if rc != 0:
            say(err[-3000:])
        m = re.search(eval_re, out)
        rd = re.search(r"run dir (\S+) device", out)
        assert rc == 0 and m and rd, f"{kind}: exit {rc}"
        run_dir = Path(rd.group(1))
        ck = run_dir / "checkpoints" / "epoch001.pt"
        cfg = json.loads((run_dir / "config.json").read_text())
        aj = json.loads((run_dir / "arch.json").read_text())
        r = dict(exit=rc, seconds=round(sec, 1), eval_line=m.group(0), run_dir=str(run_dir),
                 arch_model=cfg["arch"].get("model"), export=cfg["train_cfg"]["export"],
                 weights_unchanged=("dry run: weights unchanged" in out), config_argv0=Path(cfg["argv"][0]).name,
                 arch_json_argv0=Path(aj["argv"][0]).name, arch_json_eq=(AF.arch_diff(aj["arch"], cfg["arch"]) == {}),
                 params_line=[ln for ln in out.splitlines() if "archfam" in ln and "params" in ln][-1:])
        assert ck.exists() and r["arch_model"] == AF.KINDS[kind.split("_")[0]] and r["export"] is False and r["weights_unchanged"]
        assert r["config_argv0"] == "train_distill.py" and r["arch_json_argv0"] == "train_distill_arch.py" and r["arch_json_eq"]
        if kind == "tfm_ev":
            assert cfg["arch"]["event_slots"] == 32 and cfg["arch"]["head"] == "spread"
        # --resume with another window / sub / event count is refused before any run dir is created
        before = set((root / "runs").iterdir())
        flag = {"tfm": ["--ar-window", "64"], "tfm_ev": ["--ar-events", "16"], "mingru": ["--ar-sub", "8"]}[kind]
        rc2, out2, err2, _ = _run_cli(args + flag + ["--resume", str(ck)], root / f"check5_{kind}_resume_mismatch.txt", timeout=600)
        r["resume_mismatch"] = dict(exit=rc2, refused=("arch differs" in (out2 + err2)),
                                    new_run_dirs=len(set((root / "runs").iterdir()) - before))
        assert rc2 != 0 and r["resume_mismatch"]["refused"] and r["resume_mismatch"]["new_run_dirs"] == 0
        # fine-tune dry run from that checkpoint
        fargs = ["ft_valid_arch.py", "--init", str(ck), "--fold", "H", "--dry-run", "--runs-root", str(root / "runs"), "--base-cache", "none"]
        rc3, out3, err3, sec3 = _run_cli(fargs, root / f"check5_{kind}_ft.txt")
        say("\n".join(out3.strip().splitlines()[-5:]))
        if rc3 != 0:
            say(err3[-3000:])
        m3 = re.search(eval_re, out3)
        rd3 = re.search(r"run dir (\S+)\s+device", out3)
        assert rc3 == 0 and m3 and rd3, f"{kind} ft: exit {rc3}"
        fdir = Path(rd3.group(1))
        fcfg = json.loads((fdir / "config.json").read_text())
        r["ft"] = dict(exit=rc3, seconds=round(sec3, 1), eval_line=m3.group(0), init_format=fcfg["init_meta"]["format"],
                       init_weights=fcfg["init_meta"]["weights_used"], export=fcfg["train_cfg"]["export"],
                       weights_unchanged=("dry run: weights unchanged" in out3),
                       new_checkpoint=(fdir / "checkpoints" / "epoch001.pt").exists(), config_argv0=Path(fcfg["argv"][0]).name)
        assert r["ft"]["init_format"] == kind.split("_")[0] and r["ft"]["export"] is False and r["ft"]["weights_unchanged"] and r["ft"]["new_checkpoint"]
        assert r["ft"]["config_argv0"] == "ft_valid.py"
        say(f"  [{kind}] {r}")
        rec[kind] = r
    RESULTS["check5"] = rec
    say("  check 5 PASS")


# ------------------------------------------------------------------------------------------------ check 6
def _time_model(m, B=16, chunk=1000, T=20000, warm=1, timed=2):
    dev = torch.device("cuda")
    m = m.to(dev).train()
    g = torch.Generator(device=dev).manual_seed(0)
    feats = torch.randn(B, chunk, 336, device=dev, generator=g)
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
                params=sum(p.numel() for p in m.parameters()), loss_finite=bool(torch.isfinite(loss)))


def check6():
    say("== check 6: GPU timing (B=16, T=20000, 1000-row chunks, AMP fp16, fwd+bwd, no optimizer step)")
    assert torch.cuda.is_available()
    import hybrid as HY
    free, total = torch.cuda.mem_get_info()
    say(f"  GPU free {free / 2 ** 30:.2f} / {total / 2 ** 30:.2f} GB")
    NL.seed_everything(42, deterministic=True)
    rec = {}
    for tag, mk in (("gru256_highway", lambda: NL.ResConnectomeAuxiliaryGRU(hidden_dim=256, n_layers=2)),
                    ("tfm", lambda: AF.StreamTransformer()), ("tfm_ev32_sp", lambda: AF.StreamTransformer(event_slots=32, head="spread")),
                    ("mingru", lambda: AF.MinGRUStack()), ("hybrid", lambda: HY.HybridTCNGRU())):
        m = mk()
        r = _time_model(m)
        rec[tag] = r
        say(f"  {tag}: {r}")
        assert r["loss_finite"]
        del m
        torch.cuda.empty_cache()
    for k in ("tfm", "tfm_ev32_sp", "mingru", "hybrid"):
        rec[f"ratio_{k}_over_gru256"] = round(rec[k]["s_per_batch"] / rec["gru256_highway"]["s_per_batch"], 2)
    say(f"  ratios vs gru256: tfm {rec['ratio_tfm_over_gru256']}, tfm_ev32_sp {rec['ratio_tfm_ev32_sp_over_gru256']}, "
        f"mingru {rec['ratio_mingru_over_gru256']}, hybrid {rec['ratio_hybrid_over_gru256']}")
    RESULTS["check6"] = rec
    say("  check 6 done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--gpu-timing", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None, help="comma list of check numbers")
    a = ap.parse_args()
    root = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="test_archfam_"))
    root.mkdir(parents=True, exist_ok=True)
    only = set(a.only.split(",")) if a.only else None
    want = lambda k: (only is None and (k in "1234" or (k == "5" and (a.cli or a.all)) or (k == "6" and (a.gpu_timing or a.all)))) or (only is not None and k in only)   # noqa: E731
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
    if want("5"):
        check5(root)
    if want("6"):
        check6()
    for tag, m in models(small=False):
        RESULTS[f"default_{tag}"] = dict(arch=m.arch(), params=m.param_breakdown(), step_macs=m.step_macs())
    out = root / f"results_{int(time.time())}.json"
    out.write_text(json.dumps(RESULTS, indent=2, default=str), encoding="utf-8")
    say(f"ALL REQUESTED CHECKS PASSED in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
