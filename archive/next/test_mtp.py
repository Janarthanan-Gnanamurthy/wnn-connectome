"""Checks for mtp.py (CPU, seconds). Run: python test_mtp.py"""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402
import mtp as MTP  # noqa: E402
import latch as LT  # noqa: E402
import trainloop as TL  # noqa: E402

INIT = Path(__file__).resolve().parent / "runs" / "D256_s42_20261027_032829" / "checkpoints" / "epoch007.pt"
ok = True


def check(name, cond, extra=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok &= bool(cond)


torch.manual_seed(0)
base, ck, meta = NL.load_checkpoint(INIT, weights="auto")
base.eval()
B, T = 2, 400
X = torch.randn(B, T, 112) * 0.5
feats = NL.model_inputs_for(base, X)

# 1. start == init (both arms), eval mode
for cmp in (False, True):
    m = MTP.from_base(base, mtp_compare=cmp).eval()
    with torch.no_grad():
        y0 = base.forward_seq(feats, base.zero_hidden(B, "cpu"))[0]
        y1 = m.forward_seq(feats, m.zero_hidden(B, "cpu"))[0]
    check(f"1 start equals the init checkpoint (compare={cmp})", torch.equal(y0, y1), f"max|d| {float((y0 - y1).abs().max()):.1e}")

# 2. target alignment: forecasts equal to the true future targets give zero target loss
m = MTP.from_base(base, mtp_x_offsets=()).train()
Y = torch.randint(-3, 4, (B, T, 2)).float() * 0.25
S = torch.rand(B, T) > 0.5
s = NL.row_multiplier(S, torch.ones(B, dtype=torch.bool), 0.1)
sl = slice(100, 300)
m.forward_seq(feats[:, sl], m.zero_hidden(B, "cpu"))
fake = []
for k in m.mtp_offsets:
    idx = (torch.arange(sl.start, sl.stop) + k).clamp(max=T - 1)
    fake.append(Y[:, idx].clamp(-2, 2))
m._last["fy"] = torch.cat(fake, -1)
lz = MTP.mtp_loss(m, Y, s, X, sl)
m._last["fy"] = torch.cat(fake, -1) + 0.1
lnz = MTP.mtp_loss(m, Y, s, X, sl)
check("2 perfect forecasts -> zero target loss; shifted forecasts -> > 0", float(lz) < 1e-9 and float(lnz) > 1e-4,
      f"({float(lz):.2e}, {float(lnz):.4f})")
# rows whose t+k runs past the end are masked: chunk at the end, offset 128
sl2 = slice(T - 100, T)
m.forward_seq(feats[:, sl2], m.zero_hidden(B, "cpu"))
fy = m._last["fy"].detach().clone()
fy[:, :, 4:6] = 99.0                              # the +128 forecast: every target row is past the end
m._last["fy"] = fy
l_end = MTP.mtp_loss(m, Y, s, X, sl2)
check("2b forecasts past the sequence end carry no loss", torch.isfinite(l_end) and float(l_end) < 50, f"{float(l_end):.3f}")

# 2c. input-change loss is a MEAN over (sequence, row, feature): zero forecasts on unit changes -> Huber(1) = 0.5,
#     independent of the batch size
for Bt in (1, 4):
    mx = MTP.from_base(base, mtp_x_offsets=(8,)).train()
    mx.mtp_lambda_y, mx.mtp_lambda_x = 0.0, 1.0
    Xl = torch.arange(T, dtype=torch.float32)[None, :, None].expand(Bt, T, 112) / 8.0   # x[t+8]-x[t] = 1 everywhere
    fb = NL.model_inputs_for(base, Xl)
    mx.forward_seq(fb[:, sl], mx.zero_hidden(Bt, "cpu"))
    mx._last["fx"] = torch.zeros(Bt, sl.stop - sl.start, 112)
    lx = MTP.mtp_loss(mx, torch.zeros(Bt, T, 2), torch.ones(Bt, T), Xl, sl)
    check(f"2c input-change loss is a per-element mean (batch {Bt})", abs(float(lx) - 0.5) < 1e-5, f"{float(lx):.5f}")

# 3. gradients: MTP loss reaches backbone + heads; in Arm B the main output does not reach head_mtp_y
for cmp in (False, True):
    m = MTP.from_base(base, mtp_compare=cmp).train()
    if cmp:
        with torch.no_grad():
            m.head_cmp[-1].weight.normal_(0, 0.1)
    y, _, _, _ = m.forward_seq(feats[:, sl], m.zero_hidden(B, "cpu"))
    y.square().sum().backward()
    g_main = m.head_mtp_y[0].weight.grad
    check(f"3a main output gives head_mtp_y no gradient (compare={cmp})", g_main is None or float(g_main.abs().sum()) == 0.0)
    m.zero_grad()
    m.forward_seq(feats[:, sl], m.zero_hidden(B, "cpu"))
    MTP.mtp_loss(m, Y, s, X, sl).backward()
    gb = m.input_proj.weight.grad
    check(f"3b MTP loss reaches the backbone and both heads (compare={cmp})",
          gb is not None and float(gb.abs().sum()) > 0 and float(m.head_mtp_y[0].weight.grad.abs().sum()) > 0
          and float(m.head_mtp_x[0].weight.grad.abs().sum()) > 0)

# 4. optimizer: base AdamW moments kept, new heads fresh
m = MTP.from_base(base, mtp_compare=True)
sd = LT.remap_optimizer_state(ck["optimizer_state_dict"], m, set(ck["model_state_dict"]))
cfg = TL.TrainCfg()
logs = []
opt, params, info = TL.build_optimizer(m, cfg, torch.device("cpu"), dict(ck, optimizer_state_dict=sd), True, logs.append)
names = [n for n, _ in m.named_parameters()]
st = opt.state_dict()["state"]
old_ok = all(i in st for i, n in enumerate(names) if n in ck["model_state_dict"])
new_empty = all(i not in st for i, n in enumerate(names) if n not in ck["model_state_dict"])
check("4 AdamW moments: kept for all 34 base tensors, empty for the new heads", old_ok and new_empty and info["loaded_optimizer_state"])

# 5. input-change scale + checkpoint round trip
reader = NL.SeqReader()
sc = MTP.fit_x_scale(m, reader, [2, 3])
check("5a input-change scale fitted", all(v > 50 for v in sc["valid_dims"]), str(sc))
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "ck.pt"
    ema = NL.ModelEMA(m, 0.999)
    torch.save(dict(model_state_dict=m.state_dict(), ema_state_dict=ema.state_dict(), arch=m.arch(), mtp=m.mtp_arch()), p)
    m2, _, meta2 = MTP.load_mtp_checkpoint(p, weights="ema")
    m.eval(); m2.eval()
    with torch.no_grad():
        a_ = m.forward_seq(feats, m.zero_hidden(B, "cpu"))[0]
        b_ = m2.forward_seq(feats, m2.zero_hidden(B, "cpu"))[0]
    check("5b checkpoint round trip (EMA weights, buffers)", torch.equal(a_, b_) and torch.equal(m.mtp_x_scale, m2.mtp_x_scale))

# 6. the main loss path is untouched for the plain model
check("6 plain model has no is_mtp flag", not getattr(base, "is_mtp", False))
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
