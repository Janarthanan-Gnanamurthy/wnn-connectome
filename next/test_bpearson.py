"""Checks for bpearson.py (CPU, synthetic data unless noted)."""
import sys
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import bpearson as BP  # noqa: E402
import nextlib as NL  # noqa: E402
import softlabels as SL  # noqa: E402

torch.manual_seed(0)
ok = True


def check(name, cond, detail=""):
    global ok
    ok &= bool(cond)
    print(f"{'PASS' if cond else 'FAIL'}  {name} {detail}")


def npwp(p, t, w):
    out = []
    for k in range(p.shape[-1]):
        a, b, ww = p[..., k].ravel(), t[..., k].ravel(), w[..., k].ravel()
        am, bm = (ww * a).sum() / ww.sum(), (ww * b).sum() / ww.sum()
        out.append((ww * (a - am) * (b - bm)).sum() / np.sqrt((ww * (a - am) ** 2).sum() * (ww * (b - bm) ** 2).sum()))
    return np.array(out)


def data(B=4, L=200):
    y = (torch.randn(B, L, 2) * 0.7).clamp(-2, 2)
    p = (0.6 * y + 0.4 * torch.randn(B, L, 2)).requires_grad_(True)
    s = torch.ones(B, L); s[:, :20] = 0
    return p, y, s


# 1 empty memory: 1 - rho equals the numpy weighted Pearson of the chunk (= the D1 per-chunk corr term)
p, y, s = data()
w = y.abs() * s.unsqueeze(-1)
sp = BP.StreamingPearson(decay=0.95, anchor=0.0, log_every=0)
with torch.no_grad():
    l, info = sp.loss(p, y, w)
ref = npwp(p.detach().numpy(), y.numpy(), w.numpy())
check("1 empty memory = chunk weighted Pearson", abs(float(info["one_minus_rho"]) - (1 - ref.mean())) < 1e-5,
      f"({1 - ref.mean():.6f} vs {float(info['one_minus_rho']):.6f})")
check("1b no-grad call leaves memory empty", sp.mem is None)
_, cl = NL.compute_loss(p.detach(), None, None, y, s, NL.LossCfg(lambda_corr=1.0, lambda_jump=0, lambda_delta=0))
check("1c same as NL.compute_loss corr term", abs(float(cl["corr"]) - float(info["one_minus_rho"])) < 1e-4,
      f"({float(cl['corr']):.6f})")

# 2 pooling: decay 1, three chunks in sequence -> last call's rho = Pearson of all three chunks pooled
sp = BP.StreamingPearson(decay=1.0, anchor=0.0, log_every=0)
chunks = [data() for _ in range(3)]
for pc, yc_, sc in chunks:
    l, info = sp.loss(pc, yc_, yc_.abs() * sc.unsqueeze(-1))
P = np.concatenate([c[0].detach().numpy() for c in chunks], 1); Yn = np.concatenate([c[1].numpy() for c in chunks], 1)
Wn = np.concatenate([(c[1].abs() * c[2].unsqueeze(-1)).numpy() for c in chunks], 1)
check("2 memory pools chunks exactly (decay 1)", abs(float(info["one_minus_rho"]) - (1 - npwp(P, Yn, Wn).mean())) < 1e-5)

# 3 gradient = gradient of the pooled Pearson x (pooled weight / chunk weight); finite differences
sp = BP.StreamingPearson(decay=1.0, anchor=0.0, log_every=0)
with torch.enable_grad():
    for pc, yc_, sc in chunks[:2]:
        sp.loss(pc, yc_, yc_.abs() * sc.unsqueeze(-1))
pc, yc_, sc = chunks[2]
wc = yc_.abs() * sc.unsqueeze(-1)
mem = sp.mem.clone()
pc = pc.detach().clone().requires_grad_(True)
sp.mem = mem.clone(); l, _ = sp.loss(pc, yc_, wc); l.backward()
g = pc.grad.clone()
i = tuple(int(v) for v in np.unravel_index(int(g.abs().argmax()), tuple(g.shape))); h = 1e-2
def lval(pp):
    s2 = BP.StreamingPearson(decay=1.0, anchor=0.0, log_every=0); s2.mem = mem.clone()
    with torch.no_grad():
        return float(s2.loss(pp, yc_, wc)[0])
pp = pc.detach().clone(); pp[i] += h; lp_ = lval(pp); pp[i] -= 2 * h; lm_ = lval(pp)
fd = (lp_ - lm_) / (2 * h)
check("3 gradient matches finite differences", abs(fd - float(g[i])) < 1e-3 * max(1.0, abs(fd)), f"(fd {fd:.6f} vs {float(g[i]):.6f})")
# per-row gradient size is chunk-scale: compare with the per-chunk Pearson term's gradient
pc2 = pc.detach().clone().requires_grad_(True)
s3 = BP.StreamingPearson(decay=1.0, anchor=0.0, log_every=0); l3, _ = s3.loss(pc2, yc_, wc); l3.backward()
r = float(g.norm() / pc2.grad.norm())
check("3b gradient scale with memory ~ chunk scale (ratio 0.3-3)", 0.3 < r < 3.0, f"(ratio {r:.2f})")

# 4 scale / shift invariance without anchor: the gradient has no component along p or along 1 (on the chunk)
sp = BP.StreamingPearson(decay=0.95, anchor=0.0, log_every=0)
p, y, s = data(); w = y.abs() * s.unsqueeze(-1)
l, _ = sp.loss(p, y, w); l.backward()
for k in (0, 1):
    gk, pk = p.grad[..., k], p.detach()[..., k]
    check(f"4 t{k}: no scale / shift gradient (empty memory)",
          abs(float((gk * pk).sum())) < 1e-4 * float(gk.norm() * pk.norm()) and abs(float(gk.sum())) < 1e-4 * float(gk.norm()) * gk.numel() ** 0.5)

# 5 anchor: predictions 3x too large -> anchor gradient shrinks them (d loss / d scale > 0); right size -> ~0 pull
for scale, want in ((3.0, "shrink"), (1.0, "small")):
    sp = BP.StreamingPearson(decay=0.95, anchor=1.0, log_every=0)
    y = torch.randn(4, 400, 2) * 0.7
    base = 0.6 * y + 0.4 * torch.randn(4, 400, 2)
    w = y.abs()
    with torch.no_grad():
        sd0 = BP.StreamingPearson.stats(BP.StreamingPearson.moments(base, y, w))
    target = sd0[5] * sd0[4].sqrt()                         # rho * sd(t)
    c = (target / sd0[3].sqrt())                            # rescale base to the anchor scale, then x scale
    a = torch.tensor(scale, requires_grad=True)
    l, _ = sp.loss(a * (base * c), y, w)
    l.backward()
    if want == "shrink":
        check("5 anchor shrinks a 3x-too-large output", float(a.grad) > 0, f"(dL/dscale {float(a.grad):+.4f})")
    else:
        check("5b anchor is ~neutral at the MSE scale", abs(float(a.grad)) < 0.02, f"(dL/dscale {float(a.grad):+.4f})")

# 6 patched pretrain loss: level MSE removed exactly; gradient = batch-Pearson gradient (+ aux, none here)
p, y, s = data()
L = (0.8 * y + 0.2 * torch.randn_like(y)).clamp(-2, 2)
cfg = NL.LossCfg(lambda_jump=0.0, lambda_delta=0.0)
orig = BP.install("pre", decay=0.95, anchor=0.1, lam=1.0, keep_mse=0.0, log_every=0)
mem0 = None
tot, parts = SL.compute_loss_soft(p, None, None, y, L, s, cfg)
tot.backward()
g_patch = p.grad.clone(); p.grad = None
ref_sp = BP.StreamingPearson(decay=0.95, anchor=0.1, log_every=0)
lr_, _ = ref_sp.loss(p, L.clamp(-2, 2), y.clamp(-2, 2).abs() * s.unsqueeze(-1)); lr_.backward()
check("6 pretrain patch: gradient = batch-Pearson only (MSE gone)", torch.allclose(g_patch, p.grad, atol=1e-6),
      f"(max diff {float((g_patch - p.grad).abs().max()):.2e})")
check("6b log parts: corr = 1 - pooled rho, level = MSE (monitor)", abs(float(parts["corr"]) - float(_["one_minus_rho"])) < 1e-6
      and float(parts["level"]) > 0)
SL.compute_loss_soft = orig

# 7 patched fine-tune loss (hard label): same check through nextlib.compute_loss
p, y, s = data(); p.grad = None
cfg = NL.LossCfg(w_floor=0.0, lambda_corr=0.15, lambda_jump=0.0, lambda_delta=0.0, norm="chunk")
orig = BP.install("ft", decay=0.95, anchor=0.1, lam=1.0, keep_mse=0.0, log_every=0)
tot, parts = NL.compute_loss(p, None, None, y, s, cfg)
tot.backward(); g_patch = p.grad.clone(); p.grad = None
ref_sp = BP.StreamingPearson(decay=0.95, anchor=0.1, log_every=0)
lr_, _ = ref_sp.loss(p, y.clamp(-2, 2), y.clamp(-2, 2).abs() * s.unsqueeze(-1)); lr_.backward()
check("7 fine-tune patch: gradient = batch-Pearson only", torch.allclose(g_patch, p.grad, atol=1e-6))
NL.compute_loss = orig

# 8 keep_mse 1: total = original (lambda_corr 0) + batch-Pearson
p, y, s = data()
cfg = NL.LossCfg(lambda_jump=0.0, lambda_delta=0.0)
o_tot, _ = NL.compute_loss(p, None, None, y, s, NL.LossCfg(lambda_corr=0.0, lambda_jump=0.0, lambda_delta=0.0))
orig = BP.install("ft", decay=0.95, anchor=0.1, lam=1.0, keep_mse=1.0, log_every=0)
with torch.no_grad():
    tot, _ = NL.compute_loss(p, None, None, y, s, cfg)
    lb, _ = BP.StreamingPearson(0.95, 0.1, 0).loss(p, y.clamp(-2, 2), y.clamp(-2, 2).abs() * s.unsqueeze(-1))
check("8 keep-mse 1 = MSE + batch-Pearson", abs(float(tot) - float(o_tot) - float(lb)) < 1e-5)
NL.compute_loss = orig

# 9 fp16 input (autocast output) handled in float32
p16 = (0.6 * y).half().requires_grad_(True)
l, _ = BP.StreamingPearson(0.95, 0.1, 0).loss(p16, y, y.abs() * s.unsqueeze(-1))
l.backward()
check("9 fp16 predictions: finite loss and gradient", torch.isfinite(l).item() and torch.isfinite(p16.grad.float()).all().item())
print("\nALL PASS" if ok else "\nSOME CHECKS FAILED")
