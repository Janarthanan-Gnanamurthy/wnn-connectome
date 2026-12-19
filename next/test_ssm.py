"""Checks for ssm.py / train_ssm.py.

  python -B test_ssm.py [--out DIR] [--cli] [--gpu-timing] [--all] [--only 1,2,...]
    default      : checks 1-4 (CPU, random data, no real data, no GPU)
    --cli        : + check 5 (forward-only train_ssm.py dry runs on real data, <= 4 sequences; GPU if available)
    --gpu-timing : + check 6 (GPU forward+backward timing on random tensors, no optimizer step)

 1. SSD scan == per-row recurrence (fp64; blocks 1/7/50/200, 1 and 2 groups, nonzero h0); causality: d y_t / d x_{t+k}
    = 0 through a chunked (7-row) model forward with the state carried WITH gradient; perturbing rows > t0 leaves rows
    <= t0 bitwise unchanged; row 0 still reaches the last row (long memory).
 2. chunk invariance: whole-sequence == chunks 1 / 7 / 60 / 1000 (outputs and final states; fp64 tight, fp32 tol);
    == an independent fp64 per-row reference of the WHOLE model (explicit conv window, recurrence, gate, D skip).
 3. non-finite: NaN / inf at row t never reaches rows < t (bitwise), first non-finite row == t, other sequence
    untouched; chunks 7 / 64 / whole; eval and train mode.
 4. checkpoint + optimizer: after real optimizer steps on random data (tiny model), a TL.save_ckpt payload loads via
    ssm.load_checkpoint_any raw / ema / auto (strict, identical outputs); A_log / dt_bias / D sit in the wd-0 group and
    are the only tensors there; the optimizer state reloads (load_opt) with the CLI hyper-parameters; a GRU
    checkpoint still loads through ssm.load_checkpoint_any.
 5. train_ssm.py all --dry-run (subprocess, real data, forward only): pretrain + ft both print their eval line;
    ssm.json records the argv / objective; the ft run loaded the pretrain's SSM checkpoint.
 6. GPU timing B=16 / 64, T=20000 in 1000-row chunks, AMP fp16, NL.compute_loss forward+backward, no optimizer step:
    GRU 2x256 highway vs the default SSDStack; s/batch and peak memory.
"""
from __future__ import annotations

import argparse
import copy
import json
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
import ssm as SSM             # noqa: E402

SMALL = dict(dim=32, n_layers=2, expand=2, head_size=16, d_state=8, n_groups=1, d_conv=4, block_len=16, head_dim=16)
RESULTS = {}


def say(*a):
    print(*a, flush=True)


def small(dropout=0.0, **kw):
    torch.manual_seed(0)
    return SSM.SSDStack(dropout=dropout, **dict(SMALL, **kw))


def run_chunks(m, feats, chunk, hs=None, detach=False):
    hs = m.zero_hidden(feats.shape[0], feats.device) if hs is None else hs
    ys, ps = [], []
    for s in range(0, feats.shape[1], chunk):
        y, p, _, hs = m.forward_seq(feats[:, s:s + chunk], hs)
        ys.append(y)
        ps.append(p)
        if detach:
            hs = [h.detach() for h in hs]
    return torch.cat(ys, 1), torch.cat(ps, 1), hs


def ref_model(m: SSM.SSDStack, feats: torch.Tensor) -> torch.Tensor:
    """Independent per-row fp64 reference of the whole model (eval mode, no dropout): y_direct (B,T,2)."""
    B, T, _ = feats.shape
    x = m.input_proj(m.in_norm(feats))
    for lyr in m.layers:
        mx = lyr.mixer
        di, H, P, N, G, k = mx.d_inner, mx.n_heads, mx.head_size, mx.d_state, mx.n_groups, mx.d_conv
        u = mx.in_proj(mx.norm(x))
        z, xbc, dt = u[..., :di], u[..., di:di + mx.conv_dim], u[..., di + mx.conv_dim:]
        w = mx.conv.weight[:, 0, :]                                         # (conv_dim, k)
        h = torch.zeros(B, H, P, N, dtype=x.dtype)
        A = -torch.exp(mx.A_log)
        outs = []
        for t in range(T):
            win = torch.stack([xbc[:, t - k + 1 + j] if t - k + 1 + j >= 0 else torch.zeros_like(xbc[:, 0])
                               for j in range(k)], dim=-1)                  # (B, conv_dim, k), oldest first
            c = F.silu((win * w).sum(-1) + mx.conv.bias)
            xs, Bv, Cv = c[:, :di].reshape(B, H, P), c[:, di:di + G * N].reshape(B, G, N), c[:, di + G * N:].reshape(B, G, N)
            Bh, Ch = Bv.repeat_interleave(H // G, 1), Cv.repeat_interleave(H // G, 1)
            d = F.softplus(dt[:, t] + mx.dt_bias)                           # (B,H)
            h = torch.exp(d * A)[:, :, None, None] * h + (d[:, :, None] * xs)[..., None] * Bh[:, :, None, :]
            y = (h * Ch[:, :, None, :]).sum(-1) + mx.D[None, :, None] * xs  # (B,H,P)
            y = y.reshape(B, di) * F.silu(z[:, t])
            y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + mx.gate_norm.eps) * mx.gate_norm.weight
            outs.append(mx.out_proj(y))
        x = x + torch.stack(outs, 1)
        if lyr.mlp is not None:
            x = x + lyr.mlp(x)
    return m.head_direct(m.out_norm(x))


# ----------------------------------------------------------------------------------------------- 1
def check1():
    torch.manual_seed(1)
    worst = 0.0
    for G in (1, 2):
        b, T, H, P, N = 2, 137, 4, 3, 5
        X = torch.randn(b, T, H, P, dtype=torch.float64)
        dA = -torch.rand(b, T, H, dtype=torch.float64) * 2
        Bm, Cm = torch.randn(b, T, G, N, dtype=torch.float64), torch.randn(b, T, G, N, dtype=torch.float64)
        h0 = torch.randn(b, H, P, N, dtype=torch.float64)
        Yr, hr = SSM.ssd_reference(X, dA, Bm, Cm, h0)
        for blk in (1, 7, 50, 200):
            Y, hT = SSM.ssd_scan(X, dA, Bm, Cm, h0, blk)
            worst = max(worst, (Y - Yr).abs().max().item(), (hT - hr).abs().max().item())
    assert worst < 1e-12, worst
    m = small().double().eval()
    T, t0 = 90, 40
    f = torch.randn(2, T, 336, dtype=torch.float64, requires_grad=True)
    y, p, hs = run_chunks(m, f, 7)
    g = torch.autograd.grad(y[:, t0].sum() + p[:, t0].sum(), f)[0]
    leak = g[:, t0 + 1:].abs().max().item()
    reach = g[:, 0].abs().max().item()
    assert leak == 0.0, leak
    assert reach > 0.0, "row 0 does not reach row t0"
    f2 = f.detach().clone()
    f2[:, t0 + 1:] += torch.randn_like(f2[:, t0 + 1:])
    with torch.no_grad():
        ya, _, _ = run_chunks(m, f.detach(), 7)
        yb, _, _ = run_chunks(m, f2, 7)
    assert torch.equal(ya[:, :t0 + 1], yb[:, :t0 + 1])
    m.train()          # train mode: delta head too
    _, _, d, _ = m.forward_seq(f, m.zero_hidden(2, "cpu"))
    gd = torch.autograd.grad(d[:, t0].sum(), f)[0]
    assert gd[:, t0 + 1:].abs().max().item() == 0.0
    RESULTS[1] = dict(scan_vs_reference=worst, grad_leak=leak, grad_row0=reach)
    say(f"check 1 PASS  scan vs per-row {worst:.1e}; future grad {leak}; row-0 grad {reach:.2e}")


# ----------------------------------------------------------------------------------------------- 2
def check2():
    torch.manual_seed(2)
    out = {}
    for ff in (0, 48):
        m = small(ff_dim=ff, n_groups=2).double().eval()
        T = 260
        f = torch.randn(2, T, 336, dtype=torch.float64)
        with torch.no_grad():
            yw, _, hw = run_chunks(m, f, T)
            for ch in (1, 7, 60, 1000):
                yc, _, hc = run_chunks(m, f, ch)
                e = max((yw - yc).abs().max().item(), max((a - b).abs().max().item() for a, b in zip(hw, hc)))
                assert e < 1e-12, (ff, ch, e)
                out[f"ff{ff}_chunk{ch}"] = e
            yr = ref_model(m, f)
        er = (yw - yr).abs().max().item()
        assert er < 1e-11, er
        out[f"ff{ff}_reference"] = er
    m32 = small().float().eval()
    f32 = torch.randn(2, 500, 336)
    with torch.no_grad():
        yw, _, _ = run_chunks(m32, f32, 500)
        yc, _, _ = run_chunks(m32, f32, 37)
    e32 = (yw - yc).abs().max().item()
    assert e32 < 2e-5, e32
    out["fp32_chunk37"] = e32
    RESULTS[2] = out
    say(f"check 2 PASS  {json.dumps({k: float(f'{v:.1e}') for k, v in out.items()})}")


# ----------------------------------------------------------------------------------------------- 3
def _first_bad(y):
    bad = ~torch.isfinite(y).all(-1)
    return int(bad.float().argmax()) if bad.any() else -1


def check3():
    torch.manual_seed(3)
    T, t = 150, 61
    out = {}
    for mode in ("eval", "train"):
        for val in (float("nan"), float("inf")):
            m = small(dropout=0.0)
            m.train(mode == "train")
            f = torch.randn(2, T, 336)
            g = f.clone()
            g[0, t, 5] = val
            for ch in (7, 64, T):
                with torch.no_grad():
                    ya, _, _ = run_chunks(m, f, ch)
                    yb, _, _ = run_chunks(m, g, ch)
                assert torch.equal(ya[0, :t], yb[0, :t]), (mode, val, ch)
                assert _first_bad(yb[0]) == t, (mode, val, ch, _first_bad(yb[0]))
                assert not torch.isfinite(yb[0, t:]).any()
                assert torch.equal(ya[1], yb[1]), "the other sequence changed"
            out[f"{mode}_{val}"] = "ok"
    RESULTS[3] = out
    say("check 3 PASS  non-finite rows stay at >= t in eval/train, chunks 7/64/whole")


# ----------------------------------------------------------------------------------------------- 4
def check4(root: Path):
    torch.manual_seed(4)
    m = small(dropout=0.1)
    cfg = TL.TrainCfg(lr=1e-3, wd=1e-2, amp=False)
    logs = []
    opt, params, info = SSM.build_optimizer(m, cfg, torch.device("cpu"), None, False, logs.append)
    nod = info["no_decay"]
    assert sorted({n.rsplit(".", 1)[-1] for n in nod}) == ["A_log", "D", "dt_bias"], nod
    assert len(nod) == 3 * SMALL["n_layers"], nod
    assert opt.param_groups[1]["weight_decay"] == 0.0 and opt.param_groups[0]["weight_decay"] == cfg.wd
    ema = NL.ModelEMA(m, 0.9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    lc = NL.LossCfg()
    for step in range(4):
        f = torch.randn(3, 120, 336)
        y = torch.randn(3, 120, 2)
        s = torch.ones(3, 120)
        yd, pl, dl, _ = m.forward_seq(f, m.zero_hidden(3, "cpu"))
        loss, _ = NL.compute_loss(yd, pl, dl, y, s, lc)
        opt.zero_grad()
        loss.backward()
        opt.step()
        ema.update(step)
    a_log0 = m.layers[0].mixer.A_log.detach().clone()

    class _Run:
        path = root

        def save_torch(self, rel, obj):
            p = root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(obj, p)
            return p
    ckp = TL.save_ckpt(_Run(), 1, 4, m, ema, opt, sched, scaler, dict(eval_wp=0.5))
    f = torch.randn(2, 80, 336)
    m.eval()
    with torch.no_grad():
        y_raw = m.forward_seq(f, m.zero_hidden(2, "cpu"))[0]
        me = copy.deepcopy(m)
        ema.apply_to(me)
        y_ema = me.forward_seq(f, me.zero_hidden(2, "cpu"))[0]
    for wts, ref in (("raw", y_raw), ("ema", y_ema), ("auto", y_ema)):
        lm, ck, meta = SSM.load_checkpoint_any(ckp, weights=wts, dropout=0.1)
        lm.eval()
        with torch.no_grad():
            yl = lm.forward_seq(f, lm.zero_hidden(2, "cpu"))[0]
        assert torch.equal(yl, ref), wts
        assert meta["format"] == "ssm" and meta["weights_used"] == ("raw" if wts == "raw" else "ema")
    assert not torch.equal(y_raw, y_ema), "EMA == raw: the test did not step"
    lm, ck, _ = SSM.load_checkpoint_any(ckp, weights="raw")
    cfg2 = TL.TrainCfg(lr=5e-5, wd=3e-4, amp=False)
    opt2, _, info2 = SSM.build_optimizer(lm, cfg2, torch.device("cpu"), ck, True, logs.append)
    assert info2["loaded_optimizer_state"] and info2["loaded_adam_step"] == 4.0, info2
    assert [g["lr"] for g in opt2.param_groups] == [5e-5, 5e-5]
    assert [g["weight_decay"] for g in opt2.param_groups] == [3e-4, 0.0]
    assert torch.equal(lm.layers[0].mixer.A_log, a_log0)
    gru = NL.ResConnectomeAuxiliaryGRU(hidden_dim=16, head_dim=8, n_layers=2)
    gema = NL.ModelEMA(gru, 0.9)
    gopt = torch.optim.AdamW(gru.parameters())
    gck = TL.save_ckpt(_Run(), 2, 0, gru, gema, gopt, torch.optim.lr_scheduler.LambdaLR(gopt, lambda s: 1.0), scaler, {})
    g2, _, gmeta = SSM.load_checkpoint_any(gck, weights="raw")
    assert type(g2).__name__ == "ResConnectomeAuxiliaryGRU", type(g2)
    RESULTS[4] = dict(no_decay=nod, loaded_adam_step=info2["loaded_adam_step"], gru_format=gmeta["format"])
    say(f"check 4 PASS  raw/ema/auto reload exact; wd-0 group = {len(nod)} tensors (A_log/dt_bias/D); "
        f"optimizer state reloads with CLI lr/wd; GRU ckpt -> {gmeta['format']}")


# ----------------------------------------------------------------------------------------------- 5
def check5(root: Path):
    py = sys.executable
    runs = root / "runs"
    cmd = [py, "-B", str(HERE / "train_ssm.py"), "all", "--dry-run", "--runs-root", str(runs), "--name", "DRY_SSM",
           "--eval-batch", "2"]
    log = root / "cli_all.log"
    t = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run(cmd, cwd=str(HERE), stdout=fh, stderr=subprocess.STDOUT, timeout=3600)
    txt = log.read_text(encoding="utf-8", errors="replace")
    assert r.returncode == 0, f"train_ssm all --dry-run exit {r.returncode}; see {log}\n{txt[-3000:]}"
    pre = sorted(runs.glob("DRY_SSM_2*"))
    ft = sorted(runs.glob("ftDRY_SSM_*"))
    assert len(pre) == 1 and len(ft) == 1, (pre, ft)
    for d in (pre[0], ft[0]):
        lt = (d / "log.txt").read_text(encoding="utf-8")
        assert "eval (" in lt or "eval(" in lt or "WP" in lt, f"no eval line in {d}/log.txt"
        rec = json.loads((d / "ssm.json").read_text())
        assert rec["wrapper"] == "train_ssm.py" and "objective" in rec
    fcfg = json.loads((ft[0] / "config.json").read_text())
    assert fcfg["init_meta"]["format"] == "ssm", fcfg["init_meta"]
    assert fcfg["init_meta"]["path"].startswith(str(pre[0])), fcfg["init_meta"]["path"]
    pcfg = json.loads((pre[0] / "config.json").read_text())
    assert pcfg["arch"]["model"] == SSM.SSM_NAME
    RESULTS[5] = dict(pretrain=str(pre[0]), ft=str(ft[0]), seconds=round(time.time() - t, 1), log=str(log))
    say(f"check 5 PASS  pretrain + ft dry runs end to end ({time.time() - t:.0f}s); runs under {runs}")


# ----------------------------------------------------------------------------------------------- 6
def _time_model(m, B, chunk=1000, T=20000, warm=1, timed=2):
    dev = torch.device("cuda")
    m = m.to(dev).train()
    lc = NL.LossCfg()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for it in range(warm + timed):
        feats = torch.randn(B, T, 336, device=dev)
        Y = torch.randn(B, T, 2, device=dev).clamp(-2, 2)
        s = torch.ones(B, T, device=dev)
        torch.cuda.synchronize()
        t0 = time.time()
        hs = m.zero_hidden(B, dev)
        for c in range(0, T, chunk):
            with torch.autocast("cuda", dtype=torch.float16):
                y, p, d, nhs = m.forward_seq(feats[:, c:c + chunk], hs)
                loss, _ = NL.compute_loss(y, p, d, Y[:, c:c + chunk], s[:, c:c + chunk], lc)
            loss.backward()
            m.zero_grad(set_to_none=True)
            hs = [h.detach() for h in nhs]
        torch.cuda.synchronize()
        if it >= warm:
            times.append(time.time() - t0)
    return float(np.mean(times)), torch.cuda.max_memory_allocated() / 2 ** 30


def check6():
    assert torch.cuda.is_available(), "no GPU"
    out = {}
    for B in (16, 32, 64):
        for tag, make in (("gru2x256", lambda: NL.ResConnectomeAuxiliaryGRU(hidden_dim=256, head_dim=64, n_layers=2)),
                          ("ssm_default", lambda: SSM.SSDStack())):
            torch.manual_seed(0)
            m = make()
            try:
                sec, mem = _time_model(m, B)
                out[f"{tag}_B{B}"] = dict(s_per_batch=round(sec, 2), peak_gb=round(mem, 2))
                say(f"  {tag} B={B}: {sec:.2f} s/batch, peak {mem:.2f} GB")
            except torch.cuda.OutOfMemoryError:
                out[f"{tag}_B{B}"] = "OOM"
                say(f"  {tag} B={B}: OOM on this GPU")
            del m
            torch.cuda.empty_cache()
    RESULTS[6] = out
    say("check 6 DONE  " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--gpu-timing", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    root = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="test_ssm_"))
    root.mkdir(parents=True, exist_ok=True)
    todo = [1, 2, 3, 4] + ([5] if a.cli or a.all else []) + ([6] if a.gpu_timing or a.all else [])
    if a.only:
        todo = [int(x) for x in a.only.split(",")]
    fns = {1: check1, 2: check2, 3: check3, 4: lambda: check4(root / "ck"), 5: lambda: check5(root), 6: check6}
    for i in todo:
        fns[i]()
    (root / "test_ssm_results.json").write_text(json.dumps(RESULTS, indent=2, default=str))
    say(f"ALL {len(todo)} CHECKS PASS -> {root / 'test_ssm_results.json'}")


if __name__ == "__main__":
    main()
