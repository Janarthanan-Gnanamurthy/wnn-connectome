"""Checks for coarse.py (CPU, seconds). Run: python test_coarse.py"""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402
import coarse as CO  # noqa: E402

ok = True


def check(name, cond, extra=""):
    global ok
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    ok &= bool(cond)


u = float(NL.UNITS[3])
V = torch.from_numpy(CO.state_values(u))
# 1. states rebuild the real coarse targets
vc = NL.valid_classes()
gs = [g for g in range(NL.N_VALID) if vc[g] == 3][:40]
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[gs], np.float32)[:, NL.WARMUP:]
yt = torch.from_numpy(Y)
idx = CO.state_index(yt, u)
rec = torch.stack([V[0][idx], V[1][idx]], -1)
err = (rec - yt.clamp(-2, 2)).abs()
exact = (err < 1e-4).all(-1).float().mean().item()
check("1 the (t0, t1) tick-pair state rebuilds both coarse targets (after the metric clip)", exact > 0.9999, f"exact on {100 * exact:.2f}% of rows")
# 2. a confident state reads out its own values (non-zero), zero targets read out ~0
lg = torch.full((CO.NS,), -30.0)
j = (1 - CO.TMIN) * CO.NT + (-2 - CO.TMIN)    # t0 = +1 tick, t1 = -2 ticks
lg[j] = 30.0
m = CO.CoarseGRU(hidden_dim=32, n_layers=1, head_dim=16)
ro = m.readout(lg[None, None])[0, 0]
check("2 a certain state reads out its values", torch.allclose(ro, V[:, j], atol=1e-3), f"{ro.tolist()} vs {V[:, j].tolist()}")
# 3. readout = |y|-weighted mean under p
g = torch.Generator().manual_seed(0)
L = torch.randn(5, CO.NS, generator=g)
p = torch.softmax(L, -1)
man = ((p[:, None, :] * V.abs()[None] * V[None]).sum(-1)) / ((p[:, None, :] * V.abs()[None]).sum(-1) + m.readout_eps)
check("3 readout is the |y|-weighted mean of the state distribution", torch.allclose(m.readout(L[None])[0], man, atol=1e-5))
# 4. gradients reach the backbone and the joint head; main loss + joint CE
base = NL.ResConnectomeAuxiliaryGRU(hidden_dim=32, n_layers=1, head_dim=16)
mc = CO.from_base(base).train()
X = torch.randn(2, 300, 112) * 0.5
feats = NL.model_inputs_for(mc, X)
y, _, _, _ = mc.forward_seq(feats, mc.zero_hidden(2, "cpu"))
Yb = yt[:2, :300]
s = torch.ones(2, 300)
loss = ((y - Yb.clamp(-2, 2)) ** 2).mean() + CO.joint_loss(mc, Yb, s, slice(0, 300))
loss.backward()
check("4 gradients reach the backbone and the joint head",
      float(mc.input_proj.weight.grad.abs().sum()) > 0 and float(mc.head_joint[-1].weight.grad.abs().sum()) > 0)
check("4b head_direct is unused by the output", mc.head_direct[-1].weight.grad is None)
# 5. checkpoint round trip
with tempfile.TemporaryDirectory() as td:
    pth = Path(td) / "ck.pt"
    ema = NL.ModelEMA(mc, 0.999)
    torch.save(dict(model_state_dict=mc.state_dict(), ema_state_dict=ema.state_dict(), arch=mc.arch(),
                    coarse=mc.coarse_arch()), pth)
    m2, _, meta = CO.load_coarse_checkpoint(pth, weights="ema")
    mc.eval(); m2.eval()
    with torch.no_grad():
        a_ = mc.forward_seq(feats, mc.zero_hidden(2, "cpu"))[0]
        b_ = m2.forward_seq(feats, m2.zero_hidden(2, "cpu"))[0]
    check("5 checkpoint round trip", torch.allclose(a_, b_) and CO.has_coarse(pth))
# 6. train classes cached
tc = CO.train_classes()
check("6 train classes", len(tc) == NL.SeqReader().n_groups("train"), f"coarse {int((tc == 3).sum())} of {len(tc)}")
# 7. mixed all-class model
gall = list(range(0, NL.N_VALID, 7))[:250]
Yv = torch.from_numpy(np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[gall], np.float32))
cl = CO.classes_from_targets(Yv).numpy()
agree = float((cl == vc[gall]).mean())
check("7a target-derived tick class (torch) matches the cached classes", agree > 0.99, f"{100 * agree:.1f}% of {len(gall)}")
mm = CO.mix_from_base(base).eval()
with torch.no_grad():
    for side, val in (("coarse", 30.0), ("other", -30.0)):
        mm.head_class[-1].weight.zero_()
        mm.head_class[-1].bias.copy_(torch.tensor([0.0, 0.0, 0.0, val]))
        y_mix = mm.forward_seq(feats, mm.zero_hidden(2, "cpu"))[0]
        h_, _ = mm.backbone(feats, mm.zero_hidden(2, "cpu"))
        ref = mm.readout(mm.head_joint(h_)) if side == "coarse" else mm.head_direct(h_)
        check(f"7b output follows P(coarse) ({side})", torch.allclose(y_mix, ref, atol=1e-5))
mm.train()
mm.head_class[-1].reset_parameters()
y, _, _, _ = mm.forward_seq(feats, mm.zero_hidden(2, "cpu"))
Ymix = torch.cat([yt[:1, :300], Yv[:1, :300]], 0)               # one coarse + one other-class sequence
lmix = ((y - Ymix.clamp(-2, 2)) ** 2).mean() + CO.joint_loss(mm, Ymix, torch.ones(2, 300), slice(0, 300))
lmix.backward()
check("7c mix loss reaches backbone, joint head and class head",
      all(float(t.grad.abs().sum()) > 0 for t in (mm.input_proj.weight, mm.head_joint[-1].weight, mm.head_class[-1].weight)))
with tempfile.TemporaryDirectory() as td:
    pth = Path(td) / "mix.pt"
    torch.save(dict(model_state_dict=mm.state_dict(), ema_state_dict=NL.ModelEMA(mm, 0.999).state_dict(),
                    arch=mm.arch(), coarse=mm.coarse_arch()), pth)
    m3, _, _ = CO.load_coarse_checkpoint(pth, weights="ema")
    mm.eval(); m3.eval()
    with torch.no_grad():
        same = torch.allclose(mm.forward_seq(feats, mm.zero_hidden(2, "cpu"))[0], m3.forward_seq(feats, m3.zero_hidden(2, "cpu"))[0])
    check("7d mix checkpoint round trip", same and getattr(m3, "is_mix", False))
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
