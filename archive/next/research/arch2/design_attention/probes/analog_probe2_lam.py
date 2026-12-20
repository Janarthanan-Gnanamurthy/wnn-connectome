"""design_attention: training-free ANALOG-RETRIEVAL probe (inference of frozen ckbest + closed-form ridge only).

Question: does CONTENT-based retrieval over the sequence's own long past (what attention can do and a 300-row-memory
GRU cannot) add information beyond the GRU's current state h_t?  Values are things a causal attention layer could
read at row t:
  drift_K : mean(p_{j+1..j+K}) - p_j     ("how did the model's belief move after a similar situation")  j <= t-K
  fut_K   : mean(p_{j+1..j+K})            ("what did the model believe K rows after a similar situation") j <= t-K
  dely    : [clip y_j, p_j] for rows j with >= 32 i0 quote changes in (j, t]  (UPPER BOUND: a perfect delayed labeller;
            may leak if F was not yet settled; compare against its own uniform/recency controls)
Keys: cos(h_t, h_j) (out_norm GRU state) or cos(x_t, x_j) (raw 112 inputs).
Weightings: softmax(beta*cos), top-32 mean; controls: uniform over the same window, recency (j = t-K).
Readout: weighted ridge on [1, h, zd] (+ block), 4-fold cross-fit by sequence inside H, w = |clip y|.
Nothing is trained (no optimizer), nothing is saved except this probe's own .npz/.json outputs in scratch.
"""
import os, sys, time, json
import numpy as np
import torch

sys.path.insert(0, r"D:\wnn_connectome_starterpack\next")
import nextlib as NL  # noqa

OUT = os.path.dirname(os.path.abspath(__file__))
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CK = r"D:\wnn_connectome_starterpack\artifacts_resgru_auxiliary\checkpoint_best.pt"
T = 20000
FLOOR_COL = 110
QCH = 1024
NQ_CH = 32          # i0 quote changes required for a label to count as "revealed"

model, ck, meta = NL.load_checkpoint(CK, weights="auto", device=dev)
model.eval()
for p in model.parameters():
    p.requires_grad_(False)
print(meta["weights_used"], meta["arch"], flush=True)
Hd = model.hidden_dim

H = NL.heldout_groups()
NLIM = int(sys.argv[1]) if len(sys.argv) > 1 else len(H)
H = H[:NLIM]
cls_all = np.load(r"D:\wnn_connectome_starterpack\next\folds\valid_unit_class.npy")
reader = NL.SeqReader()

# ---- block layout (probe 2: task-specific keys for long-range analogs; local window / event-slot retrieval)
BLOCKS = []
for key in ("zd", "p"):
    for K in (25, 100):
        for wt in ("b30", "top32"):
            BLOCKS.append((f"{key}_{wt}_K{K}", 4))
BLOCKS += [("loc64_h_by_h_b10", 128), ("loc64_h_uniform", 128), ("ev16_h_by_h_b10", 128), ("ev16_h_uniform", 128),
           ("loc64_x_by_x_b10", 112), ("ev16_x_by_h_b10", 112)]
BASE_D = 1 + Hd + model.head_dim
offs = {}
o = BASE_D
for n_, d_ in BLOCKS:
    offs[n_] = (o, o + d_)
    o += d_
D = o
print("D", D, flush=True)


def soft_retrieve(qk, kk, V, jmax, beta=None, topk=None):
    """qk (nq,d) normalised, kk (T,d) normalised, V (T,v); jmax (nq,) last allowed key index (may be <0).
    returns (nq,v) retrieved values (0 when no key)."""
    out = torch.zeros(qk.shape[0], V.shape[1], device=dev)
    for s in range(0, qk.shape[0], QCH):
        q = qk[s:s + QCH]
        jm = jmax[s:s + QCH]
        Lmax = int(jm.max().item()) + 1
        if Lmax <= 0:
            continue
        sc = q @ kk[:Lmax].T                                       # (nq, Lmax)
        ar = torch.arange(Lmax, device=dev).view(1, -1)
        bad = ar > jm.view(-1, 1)
        has = (jm >= 0)
        if topk is None:
            sc = (beta * sc).masked_fill(bad, float("-inf"))
            sc = torch.where(has.view(-1, 1), sc, torch.zeros_like(sc))
            a = torch.softmax(sc, 1)
            r = a @ V[:Lmax]
        else:
            sc = sc.masked_fill(bad, float("-inf"))
            k = min(topk, Lmax)
            vals, idx = torch.topk(sc, k, dim=1)
            ok = torch.isfinite(vals).float()
            r = (V[idx] * ok.unsqueeze(-1)).sum(1) / ok.sum(1, keepdim=True).clamp_min(1.0)
        out[s:s + QCH] = torch.where(has.view(-1, 1), r, torch.zeros_like(r))
    return out


@torch.no_grad()
def seq_features(X, Y, S):
    Xt = torch.from_numpy(X).to(dev).unsqueeze(0)
    feats = NL.model_inputs_for(model, Xt, exact=False)
    hs = model.zero_hidden(1, dev)
    hl = []
    for s in range(0, T, 4000):
        h, hs = model.backbone(feats[:, s:s + 4000], hs)
        hl.append(h)
    h = torch.cat(hl, 1)[0]                                   # (T,Hd)
    zd = model.head_direct[1](model.head_direct[0](h))
    p = model.head_direct[3](zd)                              # (T,2)
    q = torch.from_numpy(np.nonzero(S)[0]).to(dev)
    nq = q.numel()
    F = torch.zeros(nq, D, device=dev)
    F[:, 0] = 1.0
    F[:, 1:1 + Hd] = h[q]
    F[:, 1 + Hd:BASE_D] = zd[q]
    hn = torch.nn.functional.normalize(h, dim=1)
    zn = torch.nn.functional.normalize(zd, dim=1)
    pn = torch.nn.functional.normalize(p - p.mean(0, keepdim=True), dim=1)
    x = Xt[0]
    xn = torch.nn.functional.normalize(x - x.mean(1, keepdim=True), dim=1)
    cs = torch.cat([torch.zeros(1, 2, device=dev), torch.cumsum(p.double(), 0).float()], 0)
    for K in (25, 100):
        j = torch.arange(T, device=dev)
        hi = torch.clamp(j + K + 1, max=T)
        fut = (cs[hi] - cs[j + 1]) / (hi - j - 1).clamp_min(1).view(-1, 1).float()
        V = torch.cat([fut - p, fut], 1)
        jmax = q - K
        for key, kk in (("zd", zn), ("p", pn)):
            for wt in ("b30", "top32"):
                r = soft_retrieve(kk[q], kk, V, jmax, topk=32) if wt == "top32" else                     soft_retrieve(kk[q], kk, V, jmax, beta=30.0)
                a_, b_ = offs[f"{key}_{wt}_K{K}"]
                F[:, a_:b_] = r
    # local window rows t-64..t (clamped at 0), attention by cosine
    W = 64
    off = torch.arange(-W, 1, device=dev).view(1, -1)
    for s in range(0, nq, QCH):
        qq = q[s:s + QCH]
        idx = (qq.view(-1, 1) + off).clamp_min(0)                       # (n,W+1)
        hk = hn[idx]                                                    # (n,W+1,128)
        att = torch.softmax(10.0 * (hk @ hn[qq].unsqueeze(-1)).squeeze(-1), 1)
        a_, b_ = offs["loc64_h_by_h_b10"]; F[s:s + QCH, a_:b_] = (att.unsqueeze(-1) * h[idx]).sum(1)
        a_, b_ = offs["loc64_h_uniform"]; F[s:s + QCH, a_:b_] = h[idx].mean(1)
        xk = xn[idx]
        attx = torch.softmax(10.0 * (xk @ xn[qq].unsqueeze(-1)).squeeze(-1), 1)
        a_, b_ = offs["loc64_x_by_x_b10"]; F[s:s + QCH, a_:b_] = (attx.unsqueeze(-1) * x[idx]).sum(1)
    # event slots: last 16 rows (<= t) with an i0 quote change or an a6 change marker
    ev = torch.zeros(T, dtype=torch.bool, device=dev)
    ev[1:] = (x[1:, :22] != x[:-1, :22]).any(-1)
    ev |= x[:, FLOOR_COL] < -5.19
    E = torch.nonzero(ev).view(-1)
    if E.numel() == 0:
        E = torch.zeros(1, dtype=torch.long, device=dev)
    cnt = torch.searchsorted(E.contiguous(), q.contiguous(), right=True)   # events <= t
    off16 = torch.arange(-16, 0, device=dev).view(1, -1)
    for s in range(0, nq, QCH):
        qq = q[s:s + QCH]
        ei = (cnt[s:s + QCH].view(-1, 1) + off16)
        okm = ei >= 0
        idx = E[ei.clamp_min(0)]
        sc = (hn[idx] @ hn[qq].unsqueeze(-1)).squeeze(-1) * 10.0
        sc = sc.masked_fill(~okm, float("-inf"))
        allbad = ~okm.any(1)
        sc[allbad] = 0.0
        att = torch.softmax(sc, 1)
        a_, b_ = offs["ev16_h_by_h_b10"]; F[s:s + QCH, a_:b_] = (att.unsqueeze(-1) * h[idx]).sum(1)
        okf = okm.float().unsqueeze(-1)
        a_, b_ = offs["ev16_h_uniform"]; F[s:s + QCH, a_:b_] = (okf * h[idx]).sum(1) / okf.sum(1).clamp_min(1)
        a_, b_ = offs["ev16_x_by_h_b10"]; F[s:s + QCH, a_:b_] = (att.unsqueeze(-1) * x[idx]).sum(1)
    return F.cpu().numpy(), p[q].cpu().numpy()


NMAX = 520000
F = np.zeros((NMAX, D), np.float32); Ys, Gs, Ps = [], [], []
pos = 0
t0 = time.time()
for i, g in enumerate(H):
    X, Y, S = reader.read("valid", g)
    Fi, pq_ = seq_features(X, Y, S)
    n = Fi.shape[0]
    F[pos:pos + n] = Fi; pos += n
    Ys.append(np.clip(Y[S], -2, 2).astype(np.float32)); Ps.append(pq_)
    Gs.append(np.full(n, g, np.int32))
    if i % 32 == 0:
        print(f"{i + 1}/{len(H)} {time.time() - t0:.0f}s rows {pos}", flush=True)
F = F[:pos]
Yc = np.concatenate(Ys); G = np.concatenate(Gs); P0 = np.concatenate(Ps)
print("rows", F.shape, f"{time.time() - t0:.0f}s", flush=True)

# ---- cross-fitted ridge
Hl = list(H)
fold = {g: k % 4 for k, g in enumerate(Hl)}
fr = np.array([fold[g] for g in G])
cls_r = cls_all[G]


# standardise in place (float32), then per-fold weighted Grams over ALL columns (sub-blocks are submatrices)
mu = F.mean(0, dtype=np.float64); sd = F.std(0, dtype=np.float64); mu[0] = 0; sd[0] = 1; sd[sd < 1e-8] = 1
for s in range(0, F.shape[0], 65536):
    F[s:s + 65536] = ((F[s:s + 65536] - mu) / sd).astype(np.float32)
GR = np.zeros((4, 2, D, D)); BV = np.zeros((4, 2, D))
for s in range(0, F.shape[0], 32768):
    Fc = F[s:s + 32768].astype(np.float64); fc = fr[s:s + 32768]; yc = Yc[s:s + 32768].astype(np.float64)
    for f in range(4):
        m = fc == f
        if not m.any():
            continue
        for k in range(2):
            w = np.abs(yc[m, k])
            A = Fc[m] * w[:, None]
            GR[f, k] += A.T @ Fc[m]
            BV[f, k] += A.T @ yc[m, k]


LAM = 1e-3

def fit_pred(cols, lam_rel=None):
    cols = np.asarray(cols)
    Pr = np.zeros((F.shape[0], 2), np.float64)
    for f in range(4):
        for k in range(2):
            Gm = (GR[:, k].sum(0) - GR[f, k])[np.ix_(cols, cols)].copy()
            bv = (BV[:, k].sum(0) - BV[f, k])[cols]
            lam = (LAM if lam_rel is None else lam_rel) * np.trace(Gm) / Gm.shape[0]
            Gm[np.diag_indices_from(Gm)] += lam
            beta = np.linalg.solve(Gm, bv)
            idx = np.nonzero(fr == f)[0]
            for s in range(0, len(idx), 65536):
                ii = idx[s:s + 65536]
                Pr[ii, k] = F[ii][:, cols].astype(np.float64) @ beta
    return Pr


def seq_stats(Pr):
    """per-sequence weighted sufficient stats (nseq, 2 targets, 6)."""
    gs = np.unique(G)
    idx = np.searchsorted(gs, G)
    out = np.zeros((len(gs), 2, 6))
    for k in range(2):
        y = Yc[:, k].astype(np.float64); p = np.clip(Pr[:, k], -2, 2); w = np.abs(y)
        for c, v in enumerate((w, w * y, w * p, w * y * y, w * p * p, w * y * p)):
            out[:, k, c] = np.bincount(idx, weights=v, minlength=len(gs))
    return gs, out


def wp_from(st):
    s = st.sum(0)
    r = []
    for k in range(2):
        W, Sy, Sp, Syy, Spp, Syp = s[k]
        my, mp = Sy / W, Sp / W
        cov = Syp / W - my * mp
        r.append(cov / np.sqrt((Syy / W - my * my) * (Spp / W - mp * mp)))
    return float(np.mean(r))


rng = np.random.default_rng(0)
gs_all = np.unique(G)
BOOT = rng.integers(0, len(gs_all), size=(2000, len(gs_all)))
no1652 = gs_all != 1652
coarse_seq = cls_all[gs_all] == 3


def compare(Pa, Pb):
    _, sa = seq_stats(Pa); _, sb = seq_stats(Pb)
    d = wp_from(sb) - wp_from(sa)
    d_n = wp_from(sb[no1652]) - wp_from(sa[no1652])
    d_c = wp_from(sb[coarse_seq]) - wp_from(sa[coarse_seq])
    bs = np.array([wp_from(sb[b]) - wp_from(sa[b]) for b in BOOT[:1000]])
    return dict(base=wp_from(sa), d=d, ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                d_no1652=d_n, coarse_base=wp_from(sa[coarse_seq]), d_coarse=d_c)


res = {}
base_cols = list(range(BASE_D))
for lam in (1e-3, 3e-2, 3e-1, 1.0):
    Pbase = fit_pred(base_cols, lam)
    _, sb_ = seq_stats(Pbase)
    print(f"lam {lam}: refit base {wp_from(sb_):.5f}", flush=True)
    for n_, _d in BLOCKS:
        if _d < 100:
            continue
        a_, b_ = offs[n_]
        r = compare(Pbase, fit_pred(base_cols + list(range(a_, b_)), lam))
        res[f"{n_}_lam{lam}"] = r
        print(f"  {n_:18s} dWP {r['d']:+.5f} CI [{r['ci'][0]:+.5f},{r['ci'][1]:+.5f}] no1652 {r['d_no1652']:+.5f} "
              f"coarse {r['d_coarse']:+.5f}", flush=True)
json.dump(res, open(os.path.join(OUT, f"analog_probe2_lam_{len(H)}.json"), "w"), indent=1)
print("done", f"{time.time() - t0:.0f}s")
