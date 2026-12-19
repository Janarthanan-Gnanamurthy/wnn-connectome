"""Is the MTP self-correction gain real? (Arm A epoch 3, H, inference + per-sequence test-time adapter.)
For eta in --etas: predictions with the real adapter (delta from input-forecast errors) and with a CONTROL adapter of
the same size in a random fixed direction per sequence. Paired bootstrap over sequences vs no adaptation, per-class
deltas, and how much of the gain the top contributing sequences carry."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402
import mtp as MTP  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--etas", default="10,30,100")
ap.add_argument("--W", type=int, default=100)
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--pull", type=float, default=0.01)
ap.add_argument("--out", default=None)
a = ap.parse_args()
t_start = time.time()
log = lambda s: print(f"[{time.time() - t_start:6.0f}s] {s}", flush=True)  # noqa: E731
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, _, _ = MTP.load_mtp_checkpoint(a.ckpt, weights="ema", device=dev)
model.eval()
H = NL.heldout_groups()
reader = NL.SeqReader()
etas = [float(v) for v in a.etas.split(",")]
KX, D, T, n = model.mtp_x_offsets, model.raw_input_dim, NL.SEQ_LEN, len(H)
kmax = max(KX)
P0 = np.zeros((n, T, 2), np.float32)
PR = {e: np.zeros((n, T, 2), np.float32) for e in etas}
PC = {e: np.zeros((n, T, 2), np.float32) for e in etas}
Y = np.zeros((n, T, 2), np.float32)
M = np.zeros((n, T), bool)
gen = torch.Generator(device=dev).manual_seed(123)


def head_y(h):
    y0 = model.head_direct(h)
    if model.mtp_compare:
        fy = model.head_mtp_y(h)
        y0 = y0 + model.head_cmp(torch.cat([y0, fy, fy - y0.repeat(1, 1, len(model.mtp_offsets))], -1))
    return y0


loader = NL.BatchLoader(reader, [("valid", int(g)) for g in H], 32, shuffle_seed=None, prefetch=1)
i0 = 0
for b in loader:
    Xn = b["X"]
    B = Xn.shape[0]
    with torch.no_grad():
        E = NL.ema_exact_np(Xn)
        Xt = torch.from_numpy(Xn).to(dev)
        feats = NL.model_inputs(Xt, model.input_variant, exact_ema=E)
        hs = model.zero_hidden(B, dev)
        Hs = torch.cat([model.backbone(feats[:, s:s + 1000], hs)[0].float() if s == 0 else None for s in [0]] , 1) \
            if False else None
        hl = []
        for s in range(0, T, 1000):
            h, hs = model.backbone(feats[:, s:s + 1000], hs)
            hl.append(h.float())
        Hs = torch.cat(hl, 1)
        del hl, feats
        P0[i0:i0 + B] = head_y(Hs).cpu().numpy()
        tgt = torch.zeros(B, T, len(KX), D, device=dev)
        okx = torch.zeros(T, len(KX), dtype=torch.bool, device=dev)
        for j, k in enumerate(KX):
            tgt[:, :T - k, j] = ((Xt[:, k:, :D] - Xt[:, :T - k, :D]) / model.mtp_x_scale[j]).clamp(-5, 5)
            okx[:T - k, j] = True
        valid = model.mtp_x_valid[:len(KX)]
        u = torch.randn(B, 1, Hs.shape[-1], device=dev, generator=gen)
        u = u / u.norm(dim=-1, keepdim=True)
    for eta in etas:
        delta = torch.zeros(B, 1, Hs.shape[-1], device=dev)
        o_r = torch.zeros(B, T, 2, device=dev)
        o_c = torch.zeros(B, T, 2, device=dev)
        for t0 in range(0, T, a.W):
            t1 = min(T, t0 + a.W)
            with torch.no_grad():
                o_r[:, t0:t1] = head_y(Hs[:, t0:t1] + delta)
                o_c[:, t0:t1] = head_y(Hs[:, t0:t1] + delta.norm(dim=-1, keepdim=True) * u)
            r1 = t1 - kmax
            r0 = max(NL.WARMUP, r1 - a.W)
            if r1 - r0 < 10:
                continue
            for _ in range(a.steps):
                d = delta.clone().requires_grad_(True)
                fx = model.head_mtp_x(Hs[:, r0:r1] + d).view(B, r1 - r0, len(KX), D)
                m = (okx[r0:r1, :, None].float() * valid[None]).expand(B, -1, -1, -1)
                hub = F.huber_loss(fx, tgt[:, r0:r1], delta=1.0, reduction="none")
                loss = (m * hub).sum() / m.sum().clamp_min(1.0) * B
                g, = torch.autograd.grad(loss, d)
                with torch.no_grad():
                    delta = (1.0 - a.pull) * (delta - eta * g)
        PR[eta][i0:i0 + B] = o_r.cpu().numpy()
        PC[eta][i0:i0 + B] = o_c.cpu().numpy()
    Y[i0:i0 + B] = b["Y"]
    M[i0:i0 + B] = b["S"]
    i0 += B
    log(f"  {i0}/{n}")
    del Hs, tgt, Xt

cls = NL.valid_classes()[H]
M0 = NL.seq_moments(Y, P0, M)
print(f"\nno adaptation: H WP {NL.wp_from_moments(M0.sum(0))[0]:.4f}")
for eta in etas:
    for name, PP in (("real", PR[eta]), ("random-direction control", PC[eta])):
        Mx = NL.seq_moments(Y, PP, M)
        r = NL.paired_bootstrap(Mx, M0, 4000)
        print(f"eta {eta:<5} {name:25s}: {r['delta']:+.4f}  CI95 [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}]  P(>0) {r['p_gt0']:.2f}")
        if name == "real":
            per = " ".join(f"{c}:{NL.wp_from_moments(Mx[cls == c].sum(0))[0] - NL.wp_from_moments(M0[cls == c].sum(0))[0]:+.4f}"
                           for c in range(4))
            # leave-one-out contribution of each sequence to the pooled gain
            tot = NL.wp_from_moments(Mx.sum(0))[0] - NL.wp_from_moments(M0.sum(0))[0]
            loo = np.array([tot - (NL.wp_from_moments((Mx.sum(0) - Mx[i]))[0] - NL.wp_from_moments((M0.sum(0) - M0[i]))[0])
                            for i in range(n)])
            top = np.argsort(-loo)[:5]
            drop = np.ones(n, bool)
            drop[top] = False
            rest = NL.wp_from_moments(Mx[drop].sum(0))[0] - NL.wp_from_moments(M0[drop].sum(0))[0]
            print(f"      per tick class (fine, u.241, u.469, coarse) {per}")
            print(f"      top-5 contributing sequences {[int(H[i]) for i in top]} carry "
                  f"{100 * loo[top].sum() / tot:.0f}% of it; without them {rest:+.4f}")
if a.out:
    np.savez_compressed(a.out, P0=P0, **{f"PR_{e:g}": PR[e] for e in etas}, **{f"PC_{e:g}": PC[e] for e in etas})
log("done")
