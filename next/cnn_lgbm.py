"""The '1D CNN + LightGBM gating' suggestion, built separately from the GRU. Trains on R (1,617 valid seqs), scores on H.
Stage 1  causal dilated 1D CNN (7 residual layers, kernel 2, dilations 1..64 -> 128-row receptive field) on the raw
         inputs + multi-scale EMA differences (x, dx, x-ema(.1), x-ema(.01), x-ema(.001); 560 features):
         head_g = per-target peak logit (|y| >= 1, BCE), head_y = per-target value (|y|-weighted MSE), so the CNN is
         also scored on its own.
Stage 2  LightGBM per target on the same 560 row features + tick-class one-hot (an oracle-ish extra the GRU infers):
         S = single regressor, A = baseline expert (|y| < 1 rows), B = peak expert (|y| >= 1 rows); |y|-weighted.
Outputs on H: CNN alone, LightGBM alone, CNN-gated experts (soft g*B + (1-g)*A, hard switch), and small blends with
the LB-best GRU.  Usage: python cnn_lgbm.py [--smoke]"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--epochs", type=int, default=4)
ap.add_argument("--lgb-seqs", type=int, default=350)
ap.add_argument("--rounds", type=int, default=300)
ap.add_argument("--load-cnn", action="store_true", help="reuse runs/cnn_lgbm_20261107/cnn.pt (no CNN training)")
ap.add_argument("--save-preds", action="store_true", help="save H gate / CNN / expert predictions (float16 npz)")
a = ap.parse_args()
t0 = time.time()
log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)  # noqa: E731
dev = "cuda"
torch.manual_seed(42)
np.random.seed(42)
ALPHAS = (0.1, 0.01, 0.001)
H = list(NL.heldout_groups())
Hs = set(H)
R = [g for g in range(NL.N_VALID) if g not in Hs]
if a.smoke:
    R, H, a.epochs, a.lgb_seqs, a.rounds = R[:32], H[:8], 1, 6, 20
cls_all = NL.valid_classes()
reader = NL.SeqReader()
TT, W0 = NL.SEQ_LEN, NL.WARMUP
OUT = NEXT / "runs" / "cnn_lgbm_20261107"
OUT.mkdir(parents=True, exist_ok=True)


def feats_of(X):
    return NL.multiscale_fast_torch(torch.from_numpy(np.asarray(X, np.float32)).to(dev), ALPHAS)


class CausalCNN(nn.Module):
    def __init__(self, din, c=64, dil=(1, 2, 4, 8, 16, 32, 64), drop=0.1):
        super().__init__()
        self.dil = dil
        self.norm = nn.LayerNorm(din)
        self.inp = nn.Linear(din, c)
        self.convs = nn.ModuleList([nn.Conv1d(c, c, 2, dilation=d) for d in dil])
        self.mix = nn.ModuleList([nn.Conv1d(c, c, 1) for _ in dil])
        self.drop = nn.Dropout(drop)
        self.out = nn.LayerNorm(c)
        self.head_g = nn.Linear(c, 2)
        self.head_y = nn.Linear(c, 2)
        nn.init.constant_(self.head_g.bias, -1.2)

    def forward(self, f):
        x = self.inp(self.norm(f)).transpose(1, 2)
        for conv, mix, d in zip(self.convs, self.mix, self.dil):
            x = x + self.drop(mix(F.gelu(conv(F.pad(x, (d, 0))))))
        x = self.out(x.transpose(1, 2))
        return self.head_g(x), self.head_y(x)


def wp(Y, P, M):
    return NL.wp_official(Y, P, M)["wp"]


def auc(score, lab):
    o = np.argsort(score, kind="stable")
    rk = np.empty(len(score))
    rk[o] = np.arange(1, len(score) + 1)
    npos = lab.sum()
    return (rk[lab].sum() - npos * (npos + 1) / 2) / (npos * (len(lab) - npos))


# ---------------------------------------------------------------------------------------------- stage 1: CNN
din = 112 * (2 + len(ALPHAS))
cnn = CausalCNN(din).to(dev)
opt = torch.optim.AdamW(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
nb_ep = math.ceil(len(R) / 16)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=a.epochs * nb_ep, pct_start=0.05)
scaler = torch.amp.GradScaler("cuda")
log(f"CNN params {sum(p.numel() for p in cnn.parameters()):,}; R {len(R)} seqs, H {len(H)} seqs")


@torch.no_grad()
def predict_cnn(groups):
    cnn.eval()
    G = np.zeros((len(groups), TT, 2), np.float32)
    Pv = np.zeros((len(groups), TT, 2), np.float32)
    Y = np.zeros((len(groups), TT, 2), np.float32)
    M = np.zeros((len(groups), TT), bool)
    i0 = 0
    for b in NL.BatchLoader(reader, [("valid", int(g)) for g in groups], 16, shuffle_seed=None, prefetch=1):
        B = b["X"].shape[0]
        with torch.autocast("cuda", dtype=torch.float16):
            lg, yp = cnn(feats_of(b["X"]))
        G[i0:i0 + B] = torch.sigmoid(lg.float()).cpu().numpy()
        Pv[i0:i0 + B] = yp.float().cpu().numpy()
        Y[i0:i0 + B], M[i0:i0 + B] = b["Y"], b["S"]
        i0 += B
    cnn.train()
    return G, Pv, Y, M


hist = []
if a.load_cnn:
    cnn.load_state_dict(torch.load(OUT / "cnn.pt", map_location=dev))
    hist = json.loads((OUT / "results.json").read_text())["cnn_history"]
    G, Pv, Yh, Mh = predict_cnn(H)
    log("CNN loaded from cnn.pt (no training)")
for ep in (range(1, a.epochs + 1) if not a.load_cnn else []):
    tl = 0.0
    nb = 0
    for b in NL.BatchLoader(reader, [("valid", int(g)) for g in R], 16, shuffle_seed=1000 + ep, prefetch=2):
        f = feats_of(b["X"])
        Y = torch.from_numpy(np.asarray(b["Y"], np.float32)).to(dev).clamp(-2, 2)
        S = torch.from_numpy(np.asarray(b["S"])).to(dev)
        s = NL.row_multiplier(S, torch.from_numpy(np.asarray(b["has_scored"])).to(dev), 0.1)
        with torch.autocast("cuda", dtype=torch.float16):
            lg, yp = cnn(f)
        big = (Y.abs() >= 1).float()
        bce = F.binary_cross_entropy_with_logits(lg.float(), big, reduction="none")
        l_g = (bce * s[..., None]).sum() / (2 * s.sum().clamp_min(1.0))
        w = Y.abs() * s[..., None]
        l_y = (w * (yp.float() - Y).square()).sum() / w.sum().clamp_min(1e-6)
        loss = l_g + l_y
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(cnn.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        tl += float(loss)
        nb += 1
    G, Pv, Yh, Mh = predict_cnn(H)
    big_h = (np.abs(np.clip(Yh, -2, 2)) >= 1)
    m3 = np.broadcast_to(Mh[..., None], Yh.shape)
    rec = dict(epoch=ep, loss=tl / max(nb, 1), gate_auc=float(auc(G[m3], big_h[m3])), cnn_wp=float(wp(Yh, Pv, Mh)))
    hist.append(rec)
    log(f"CNN epoch {ep}: train loss {rec['loss']:.4f} | H: peak-gate AUC {rec['gate_auc']:.3f}, CNN value head WP {rec['cnn_wp']:.4f}")
if not a.load_cnn:
    torch.save(cnn.state_dict(), OUT / "cnn.pt")

# ---------------------------------------------------------------------------------------------- stage 2: LightGBM
rng = np.random.default_rng(0)
lseqs = sorted(rng.choice(R, min(a.lgb_seqs, len(R)), replace=False).tolist())
EYE4 = np.eye(4, dtype=np.float32)


def row_features(b, groups_in_batch):
    """560 multi-scale features + tick-class one-hot for the scored rows of a batch (BatchLoader keeps item order)."""
    with torch.no_grad():
        f = feats_of(b["X"]).cpu().numpy()
    bi, ti = np.nonzero(np.asarray(b["S"]))
    oh = EYE4[cls_all[np.asarray(groups_in_batch)][bi]]
    return np.concatenate([f[bi, ti], oh], 1), bi, ti


Xl, Yl = [], []
j0 = 0
for b in NL.BatchLoader(reader, [("valid", int(g)) for g in lseqs], 16, shuffle_seed=None, prefetch=1):
    B = b["X"].shape[0]
    Xr, bi, ti = row_features(b, lseqs[j0:j0 + B])
    Xl.append(Xr)
    Yl.append(np.asarray(b["Y"], np.float32)[bi, ti])
    j0 += B
Xl = np.concatenate(Xl)
Yl = np.clip(np.concatenate(Yl), -2, 2)
log(f"LightGBM training rows {len(Xl):,} x {Xl.shape[1]} features from {len(lseqs)} R seqs")
PR = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=4, verbose=-1, seed=0)
boosters = {}
for k in (0, 1):
    yk = Yl[:, k]
    bigk = np.abs(yk) >= 1
    for name, msk in (("S", np.ones(len(yk), bool)), ("A", ~bigk), ("B", bigk)):
        ds = lgb.Dataset(Xl[msk], label=yk[msk], weight=np.abs(yk[msk]), free_raw_data=True)
        boosters[(name, k)] = lgb.train(PR, ds, a.rounds)
        del ds
        log(f"LightGBM {name} target t{k} trained on {msk.sum():,} rows")
del Xl

# ---------------------------------------------------------------------------------------------- H predictions
nH = len(H)
OUTP = {k: np.zeros((nH, TT, 2), np.float32) for k in ("S", "A", "B")}
i0 = 0
for b in NL.BatchLoader(reader, [("valid", int(g)) for g in H], 16, shuffle_seed=None, prefetch=1):
    B = b["X"].shape[0]
    Xr, bi, ti = row_features(b, H[i0:i0 + B])
    for (name, k), bst in boosters.items():
        OUTP[name][i0 + bi, ti, k] = bst.predict(Xr, num_threads=4)
    i0 += B
Pgru = np.asarray(T.load_src(*T.LBBEST["src"][0], H), np.float32)
res = {"LB-best GRU": wp(Yh, Pgru, Mh), "1D CNN alone (value head)": wp(Yh, Pv, Mh),
       "LightGBM alone (single regressor)": wp(Yh, OUTP["S"], Mh)}
mix = G * OUTP["B"] + (1 - G) * OUTP["A"]
res["CNN-gated LightGBM experts, soft"] = wp(Yh, mix, Mh)
for tau in (0.3, 0.5, 0.7):
    res[f"CNN-gated LightGBM experts, hard (gate > {tau})"] = wp(Yh, np.where(G > tau, OUTP["B"], OUTP["A"]), Mh)
for w_ in (0.1, 0.25):
    res[f"GRU + {w_} x (soft experts - GRU)"] = wp(Yh, Pgru + w_ * (mix - Pgru), Mh)
    res[f"GRU + {w_} x (CNN - GRU)"] = wp(Yh, Pgru + w_ * (Pv - Pgru), Mh)
m3 = np.broadcast_to(Mh[..., None], Yh.shape)
Yc = np.clip(Yh, -2, 2)
big_h = np.abs(Yc) >= 1
sg = np.sign(Yc)
reach = {nm: float(np.mean((sg * np.clip(Pp, -2, 2))[m3 & big_h]) / np.mean(np.abs(Yc)[m3 & big_h]))
         for nm, Pp in (("GRU", Pgru), ("CNN", Pv), ("LightGBM", OUTP["S"]), ("gated soft", mix),
                        ("gated hard 0.5", np.where(G > 0.5, OUTP["B"], OUTP["A"])))}
gm = G[m3]
print("\nH (256 held-out seqs; everything trained on R):")
for k_, v in res.items():
    print(f"   {k_:48s} WP {v:.4f}  ({v - res['LB-best GRU']:+.4f})")
print(f"   CNN peak gate: AUC {auc(gm, big_h[m3]):.3f}; when > 0.5 right {100 * big_h[m3][gm > 0.5].mean():.0f}% "
      f"(base {100 * big_h[m3].mean():.0f}%), flags {100 * (gm > 0.5).mean():.0f}% of scored rows")
print("   peak reach (average prediction on |y| >= 1 rows / average |y|): "
      + ", ".join(f"{k_} {v:.2f}" for k_, v in reach.items()))
if a.save_preds:
    np.savez_compressed(OUT / "h_preds.npz", G=G.astype(np.float16), CNN=Pv.astype(np.float16),
                        **{k_: v.astype(np.float16) for k_, v in OUTP.items()})
(OUT / ("results_smoke.json" if a.smoke else ("results_rerun.json" if a.load_cnn else "results.json"))).write_text(
    json.dumps(dict(cnn_history=hist, results=res, reach=reach), indent=1))
log("done")
