"""Test-time use of the MTP heads, evaluated on H (inference + a per-sequence test-time adapter; no model training).
  1. forecast skill: WP of the k-ahead forecast f_k(t) against y(t+k), vs the current prediction p(t) carried forward
  2. temporal ensemble: p'(t) = (1 - lam) p(t) + lam * mean_k f_k(t - k)        (forecasts made k rows earlier)
  3. self-correction (test-time training): per sequence a vector delta added to the GRU state h before the heads.
     Every W rows, once the real inputs have arrived, delta takes `steps` gradient steps on the input-change forecast
     loss of the last W rows whose +8/+32 inputs are known (plus a pull back to 0); predictions use h + delta.
Settings are picked on one half of H and scored on the other.
Usage: python mtp_eval.py --ckpt runs/ftMTP_A_H_<ts>/checkpoints/epoch003.pt [--tag A]"""
import argparse
import json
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
ap.add_argument("--tag", default="")
ap.add_argument("--W", type=int, default=100)
ap.add_argument("--etas", default="0,0.1,1,3,10,30,100")
ap.add_argument("--steps", type=int, default=2)
ap.add_argument("--pull", type=float, default=0.01, help="per-update shrink of delta toward 0")
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--cpu", action="store_true")
ap.add_argument("--limit", type=int, default=0, help="smoke test: first N H sequences")
a = ap.parse_args()
t_start = time.time()
log = lambda s: print(f"[{time.time() - t_start:6.0f}s] {s}", flush=True)  # noqa: E731
dev = "cuda" if not a.cpu else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, ck, meta = MTP.load_mtp_checkpoint(a.ckpt, weights="ema", device=dev)
model.eval()
model.mtp_eval_x = True
H = NL.heldout_groups()
if a.limit:
    H = H[: a.limit]
reader = NL.SeqReader()
etas = [float(v) for v in a.etas.split(",")]
K, KX, D = model.mtp_offsets, model.mtp_x_offsets, model.raw_input_dim
T = NL.SEQ_LEN
n = len(H)
P = {eta: np.zeros((n, T, 2), np.float32) for eta in etas}
FY = np.zeros((n, T, len(K), 2), np.float32)
Y = np.zeros((n, T, 2), np.float32)
M = np.zeros((n, T), bool)
xls = {eta: [] for eta in etas}
dn = {eta: [] for eta in etas}
hn = []


def heads(h):
    y0 = model.head_direct(h)
    fy = model.head_mtp_y(h)
    y = y0
    if model.mtp_compare:
        y = y0 + model.head_cmp(torch.cat([y0, fy, fy - y0.repeat(1, 1, len(K))], -1))
    return y, fy


loader = NL.BatchLoader(reader, [("valid", int(g)) for g in H], a.batch, shuffle_seed=None, prefetch=1)
i0 = 0
kmax = max(KX)
for b in loader:
    Xn = b["X"]
    B = Xn.shape[0]
    with torch.no_grad():
        E = NL.ema_exact_np(Xn) if model.input_variant == "stream" else None
        Xt = torch.from_numpy(Xn).to(dev)
        feats = NL.model_inputs(Xt, model.input_variant, exact_ema=E)
        hs = model.zero_hidden(B, dev)
        hl = []
        for s in range(0, T, 1000):
            h, hs = model.backbone(feats[:, s:s + 1000], hs)
            hl.append(h.float())
        Hs = torch.cat(hl, 1)                                       # (B, T, 256)
        hn.append(float(Hs[:, NL.WARMUP:].norm(dim=-1).mean()))
        del hl, feats
        y_base, fy = heads(Hs)
        FY[i0:i0 + B] = fy.view(B, T, len(K), 2).cpu().numpy()
        # input-change targets (B, T, KX, D), standardised, valid where t+k < T
        tgt = torch.zeros(B, T, len(KX), D, device=dev)
        okx = torch.zeros(T, len(KX), dtype=torch.bool, device=dev)
        for j, k in enumerate(KX):
            tgt[:, :T - k, j] = ((Xt[:, k:, :D] - Xt[:, :T - k, :D]) / model.mtp_x_scale[j]).clamp(-5, 5)
            okx[:T - k, j] = True
        valid = model.mtp_x_valid[:len(KX)]                          # (KX, D)
    for eta in etas:
        if eta == 0:
            P[eta][i0:i0 + B] = y_base.cpu().numpy()
            continue
        delta = torch.zeros(B, 1, Hs.shape[-1], device=dev)
        out = torch.zeros(B, T, 2, device=dev)
        for t0 in range(0, T, a.W):
            t1 = min(T, t0 + a.W)
            with torch.no_grad():
                out[:, t0:t1] = heads(Hs[:, t0:t1] + delta)[0]
            # at row t1-1 the inputs up to t1-1 are known: rows r with r + kmax <= t1 - 1 have both input targets
            r1 = t1 - kmax
            r0 = max(NL.WARMUP, r1 - a.W)
            if r1 - r0 < 10:
                continue
            for _ in range(a.steps):
                d = delta.clone().requires_grad_(True)
                fx = model.head_mtp_x(Hs[:, r0:r1] + d).view(B, r1 - r0, len(KX), D)
                m = (okx[r0:r1, :, None].float() * valid[None]).expand(B, -1, -1, -1)
                hub = F.huber_loss(fx, tgt[:, r0:r1], delta=1.0, reduction="none")
                loss = (m * hub).sum() / m.sum().clamp_min(1.0) * B           # per-sequence mean, summed over B
                g, = torch.autograd.grad(loss, d)
                with torch.no_grad():
                    delta = (1.0 - a.pull) * (delta - eta * g)
            if t0 % 5000 == 0:
                with torch.no_grad():
                    xls[eta].append(float(loss) / B)
        P[eta][i0:i0 + B] = out.cpu().numpy()
        dn[eta].append(float(delta.norm(dim=-1).mean()))
    Y[i0:i0 + B] = b["Y"]
    M[i0:i0 + B] = b["S"]
    i0 += B
    log(f"  {i0}/{n} seqs")
    del Hs, tgt, Xt

half = np.arange(n) % 2 == 0


def wp(P_, sel=None):
    if sel is None:
        return NL.wp_official(Y, P_, M)["wp"]
    return NL.wp_official(Y[sel], P_[sel], M[sel])["wp"]


base = wp(P[0.0])
bA, bB = wp(P[0.0], half), wp(P[0.0], ~half)
out = dict(ckpt=a.ckpt, base=base)
print(f"\n{a.tag} {a.ckpt}\nmodel output on H: WP {base:.4f}")
print("\n1) forecast skill (WP against the target k rows later, on rows scored at t+k)")
for j, k in enumerate(K):
    Yk = np.zeros_like(Y)
    Mk = np.zeros_like(M)
    Yk[:, :T - k], Mk[:, :T - k] = Y[:, k:], M[:, k:]
    Mk[:, :NL.WARMUP] = False
    f = FY[:, :, j]
    s_f = NL.wp_official(Yk, f, Mk)["wp"]
    s_p = NL.wp_official(Yk, P[0.0], Mk)["wp"]
    print(f"   +{k:<4d}: forecast head {s_f:.4f} | current prediction carried forward {s_p:.4f} | {s_f - s_p:+.4f}")
    out[f"skill_+{k}"] = (s_f, s_p)
print("\n2) temporal ensemble with the forecasts made k rows earlier")
Fold = np.zeros_like(P[0.0])
for j, k in enumerate(K):
    Fold[:, k:] += FY[:, :T - k, j] / len(K)
res2 = {}
for lam in (0.05, 0.1, 0.2, 0.3, 0.5):
    Pp = (1 - lam) * P[0.0] + lam * Fold
    res2[lam] = (wp(Pp, half) - bA, wp(Pp, ~half) - bB, wp(Pp) - base)
pa, pb = max(res2, key=lambda l: res2[l][0]), max(res2, key=lambda l: res2[l][1])
print("   " + "  ".join(f"lam {l}: {v[2]:+.4f}" for l, v in res2.items()))
print(f"   cross-fit {0.5 * (res2[pa][1] + res2[pb][0]):+.4f}")
out["temporal"] = {str(k): v for k, v in res2.items()}
print(f"\n3) self-correction (W {a.W} rows, {a.steps} steps per update, pull {a.pull})")
res3 = {}
for eta in etas:
    res3[eta] = (wp(P[eta], half) - bA, wp(P[eta], ~half) - bB, wp(P[eta]) - base)
    xl = np.mean(xls[eta]) if xls[eta] else float("nan")
    dd = np.mean(dn[eta]) if dn[eta] else 0.0
    print(f"   eta {eta:<5}: {res3[eta][2]:+.4f}   (input-forecast loss at sampled updates {xl:.4f}; final |delta| "
          f"{dd:.3f} = {100 * dd / np.mean(hn):.1f}% of |h|)")
pa, pb = max(res3, key=lambda e: res3[e][0]), max(res3, key=lambda e: res3[e][1])
print(f"   cross-fit: pick on A eta {pa} -> B {res3[pa][1]:+.4f}; pick on B eta {pb} -> A {res3[pb][0]:+.4f}; "
      f"mean {0.5 * (res3[pa][1] + res3[pb][0]):+.4f}")
out["selfcorrect"] = {str(k): v for k, v in res3.items()}
Path(a.ckpt).parent.parent.joinpath(f"mtp_eval{('_' + a.tag) if a.tag else ''}.json").write_text(json.dumps(out, indent=1))
log("done")
