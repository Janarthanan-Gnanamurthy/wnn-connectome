"""Which way do the MTP forecasts point, and can that direction help anything? (H, inference only, Arm A epoch 3)
  1 direction: f_k = a + b p (reversion?), and does d_k = f_k - p predict the target's future change beyond p?
  2 current row: cross-fitted linear y(t) ~ p + d_8 + d_32 + d_128 (an explicit version of Arm B)
  3 jumps: on the gated latch staircase (old latch model, gamma 2, tau 0.2), does the forecast side agree with good
    jumps more than with bad ones? + a 'forecast-confirmed jump' filter (hold the level unless the forecast agrees)
  4 peaks: at the start of a big target level, does the forecast tell a long hold from a short spike?"""
import sys
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import mtp as MTP  # noqa: E402
import look_lab as LL  # noqa: E402

RUNS = NEXT / "runs"
A_RUN = [p for p in sorted(RUNS.glob("ftMTP_A_H_2*")) if "ABORTED" not in p.name][-1]
H = NL.heldout_groups()
n, T = len(H), NL.SEQ_LEN
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, _, _ = MTP.load_mtp_checkpoint(A_RUN / "checkpoints" / "epoch003.pt", weights="ema", device=dev)
model.eval()
K = model.mtp_offsets
P = np.zeros((n, T, 2), np.float32)
FY = np.zeros((n, T, len(K), 2), np.float32)
Y = np.zeros((n, T, 2), np.float32)
M = np.zeros((n, T), bool)
loader = NL.BatchLoader(NL.SeqReader(), [("valid", int(g)) for g in H], 32, shuffle_seed=None, prefetch=1)
i0 = 0
with torch.no_grad():
    for b in loader:
        Xn = b["X"]
        B = Xn.shape[0]
        feats = NL.model_inputs(torch.from_numpy(Xn).to(dev), model.input_variant, exact_ema=NL.ema_exact_np(Xn))
        hs = model.zero_hidden(B, dev)
        for s in range(0, T, 1000):
            y, _, _, hs = model.forward_seq(feats[:, s:s + 1000], hs)
            P[i0:i0 + B, s:s + 1000] = y.float().cpu().numpy()
            FY[i0:i0 + B, s:s + 1000] = model._last["fy"].float().view(B, -1, len(K), 2).cpu().numpy()
        Y[i0:i0 + B], M[i0:i0 + B] = b["Y"], b["S"]
        i0 += B
print(f"model output H {NL.wp_official(Y, P, M)['wp']:.4f} (Arm A epoch 3)")
Yc, Pc, Fc = np.clip(Y, -2, 2), np.clip(P, -2, 2), np.clip(FY, -2, 2)
U = np.asarray(NL.UNITS, np.float32)[NL.valid_classes()[H]][:, None, None]
W0 = NL.WARMUP


def lstsq_r2(X, y, w=None):
    w = np.ones(len(y)) if w is None else w
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    res = y - X @ beta
    return beta, 1.0 - (w * res ** 2).sum() / (w * (y - np.average(y, weights=w)) ** 2).sum()


print("\n1) direction of the forecasts (rows after warm-up, both targets pooled)")
rng = np.random.default_rng(0)
for j, k in enumerate(K):
    t = np.arange(W0, T - k)
    p, f = Pc[:, t].ravel(), Fc[:, t, j].ravel()
    dy = (Yc[:, t + k] - Yc[:, t]).ravel()
    yk = Yc[:, t + k].ravel()
    pick = rng.choice(len(p), min(len(p), 3_000_000), replace=False)
    p, f, dy, yk = p[pick], f[pick], dy[pick], yk[pick]
    one = np.ones_like(p)
    (a_, b_), _ = lstsq_r2(np.c_[one, p], f)
    _, r2_p = lstsq_r2(np.c_[one, p], dy)
    _, r2_pf = lstsq_r2(np.c_[one, p, f - p], dy)
    w = np.abs(yk)
    bk, r2y = lstsq_r2(np.c_[one, p, f], yk, w)
    print(f"   +{k:<4d}: forecast = {a_:+.3f} + {b_:.2f} x current prediction | future change explained: by the current "
          f"prediction alone R2 {r2_p:.3f}, + forecast direction {r2_pf:.3f} | |y|-weighted fit of y(t+k): "
          f"{bk[1]:+.2f} p + {bk[2]:+.2f} f")

print("\n2) does the forecast direction add to the CURRENT row? (linear, cross-fitted over H halves)")
half = np.arange(n) % 2 == 0
feat = np.concatenate([Pc[..., None], (Fc - Pc[:, :, None, :]).transpose(0, 1, 3, 2)], -1)   # (n,T,2,1+K)
Pfit = np.zeros_like(P)
for tr, te in ((half, ~half), (~half, half)):
    for c in range(2):
        m = M[tr]
        Xtr = feat[tr][:, :, c][m]
        ytr = Yc[tr][:, :, c][m]
        beta, _ = lstsq_r2(np.c_[np.ones(len(ytr)), Xtr], ytr, np.abs(ytr))
        Xte = feat[te][:, :, c]
        Pfit[te, :, c] = beta[0] + Xte @ beta[1:]
print(f"   model output {NL.wp_official(Y, P, M)['wp']:.4f} -> + forecast directions {NL.wp_official(Y, Pfit, M)['wp']:.4f}")

print("\n3) jumps of the gated latch staircase (old latch model, gamma 2, tau 0.2)")
STAIR = RUNS / "stair_20261104"
A = np.load(STAIR / "latchconf_g2_t0.2_k0.1_H.npy").astype(np.float32)
mk = LL.markers_H(H)
Ac = np.clip(A, -2, 2)
prev = np.concatenate([Ac[:, :1], Ac[:, :-1]], 1)
jump = (np.abs(Ac - prev) > 1e-6)
jump[:, :W0 + 1] = False
good = jump & (np.abs(Ac - Yc) < np.abs(prev - Yc) - 1e-6)
bad = jump & (np.abs(Ac - Yc) > np.abs(prev - Yc) + 1e-6)
for j, k in enumerate(K):
    side = np.sign(Fc[:, :, j] - prev) == np.sign(Ac - prev)
    print(f"   forecast +{k:<4d} on the same side as the jump: good jumps {100 * side[good].mean():.0f}%, "
          f"bad jumps {100 * side[bad].mean():.0f}%   (good {good.sum():,}, bad {bad.sum():,})")


def metrics(S):
    Sc = np.clip(S, -2, 2)
    pr = np.concatenate([Sc[:, :1], Sc[:, :-1]], 1)
    jm = (np.abs(Sc - pr) > 1e-6)
    jm[:, :W0 + 1] = False
    bd = jm & (np.abs(Sc - Yc) > np.abs(pr - Yc) + 1e-6)
    big = np.abs(Yc) >= 1
    hit = np.rint(Sc / U) == np.rint(Yc / U)
    bigo = np.abs(Sc) >= 1
    return dict(wp=NL.wp_official(Y, S, M)["wp"], jumps=1000 * jm[:, W0:].mean(), bad=100 * bd.sum() / max(jm.sum(), 1),
                peaks=hit[big].mean(), prec=hit[bigo].mean() if bigo.any() else 0.0)


def confirm_filter(S, j, margin_ticks):
    """hold the current level unless the forecast (+K[j]) is on the side of the proposed new level by > margin"""
    Sc = np.clip(S, -2, 2)
    out = Sc.copy()
    mg = margin_ticks * U[:, 0, :]                                          # (n, 2)
    for t in range(W0 + 1, T):
        cur = out[:, t - 1]
        want = Sc[:, t]
        mv = np.abs(want - cur) > 1e-6
        ok = np.sign(Fc[:, t, j] - cur) == np.sign(want - cur)
        ok &= np.abs(Fc[:, t, j] - cur) > mg
        out[:, t] = np.where(mv & ~ok, cur, want)
    return out


base = metrics(A)
print(f"\n   {'output':44s} {'H WP':>7s} {'jumps/1k':>9s} {'bad jumps':>10s} {'exact peaks':>12s} {'big-commit precision':>21s}")
print(f"   {'gated latch (as is)':44s} {base['wp']:7.4f} {base['jumps']:9.1f} {base['bad']:9.1f}% {base['peaks']:12.3f} {base['prec']:21.3f}")
res = {}
for j, k in enumerate(K[:2]):
    for mt in (0.0, 0.25, 0.5):
        S2 = confirm_filter(A, j, mt)
        r = metrics(S2)
        res[(k, mt)] = (r, NL.wp_official(Y[half], S2[half], M[half])["wp"], NL.wp_official(Y[~half], S2[~half], M[~half])["wp"])
        print(f"   {f'forecast-confirmed jumps (+{k}, margin {mt} tick)':44s} {r['wp']:7.4f} {r['jumps']:9.1f} {r['bad']:9.1f}% "
              f"{r['peaks']:12.3f} {r['prec']:21.3f}")
bA = NL.wp_official(Y[half], A[half], M[half])["wp"]
bB = NL.wp_official(Y[~half], A[~half], M[~half])["wp"]
pa = max(res, key=lambda c: res[c][1] - bA)
pb = max(res, key=lambda c: res[c][2] - bB)
print(f"   cross-fit WP change: pick on A {pa} -> B {res[pa][2] - bB:+.4f}; pick on B {pb} -> A {res[pb][1] - bA:+.4f}")

print("\n4) at the start of a big target level (|y| >= 1, after a change), does the forecast see a long hold coming?")
rows = []
for i in range(n):
    for c in range(2):
        yy = Yc[i, :, c]
        ch = np.flatnonzero(np.r_[False, yy[1:] != yy[:-1]])
        ch = ch[(ch > W0) & (ch < T - 200)]
        for s0 in ch:
            if abs(yy[s0]) < 1:
                continue
            nxt = np.flatnonzero(yy[s0 + 1:] != yy[s0])
            L = int(nxt[0]) + 1 if nxt.size else T - s0
            sg = np.sign(yy[s0])
            rows.append((L, sg * Pc[i, s0, c], sg * Fc[i, s0, 1, c], sg * Fc[i, s0, 2, c], abs(yy[s0])))
R = np.asarray(rows)
long_ = R[:, 0] >= 32


def auc(score, lab):
    o = np.argsort(score)
    r = np.empty(len(score))
    r[o] = np.arange(1, len(score) + 1)
    npos = lab.sum()
    return (r[lab].sum() - npos * (npos + 1) / 2) / (npos * (len(lab) - npos))


print(f"   {len(R):,} big-level starts, {100 * long_.mean():.0f}% hold >= 32 rows. AUC for 'holds >= 32 rows' "
      f"(0.5 = no idea): current prediction {auc(R[:, 1], long_):.3f}, +32 forecast {auc(R[:, 2], long_):.3f}, "
      f"+128 forecast {auc(R[:, 3], long_):.3f}, +32 forecast minus prediction {auc(R[:, 2] - R[:, 1], long_):.3f}")
