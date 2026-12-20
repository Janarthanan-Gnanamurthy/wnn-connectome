"""LightGBM gating / mixture of experts on the LB-best GRU's features (the '1D CNN + LightGBM gating' suggestion with the
GRU hidden state as the learned window summary). Cross-fitted within H (LB-best never trained on H):
  gate G   : P(|y| >= 1) classifier
  expert A : regressor on rows with |y| < 1      expert B : regressor on rows with |y| >= 1
  single S : one regressor on all rows (reference: can LightGBM fit E[y|x] better than the GRU head at all?)
Outputs on the held-out half: GRU p, S, soft MoE g*B + (1-g)*A, hard MoE (B if g > tau else A).
Training rows: all scored rows + 3% of unscored rows (weight 0.1), regressors |y|-weighted (the metric's weights)."""
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
import look_lab as LL  # noqa: E402

t_start = time.time()
log = lambda s: print(f"[{time.time() - t_start:6.0f}s] {s}", flush=True)  # noqa: E731
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
run, ep = T.LBBEST["src"][0]
model, _, _ = NL.load_checkpoint(run / "checkpoints" / f"epoch{ep:03d}.pt", weights="ema", device=dev)
model.eval()
H = NL.heldout_groups()
n, TT, W0 = len(H), NL.SEQ_LEN, NL.WARMUP
cls = NL.valid_classes()[H]
mk = LL.markers_H(H)
rng = np.random.default_rng(0)
feats_l, p_l, y_l, s_l, seq_l, row_l = [], [], [], [], [], []
i0 = 0
with torch.no_grad():
    for b in NL.BatchLoader(NL.SeqReader(), [("valid", int(g)) for g in H], 32, shuffle_seed=None, prefetch=1):
        Xn = b["X"]
        B = Xn.shape[0]
        fe = NL.model_inputs(torch.from_numpy(Xn).to(dev), model.input_variant, exact_ema=NL.ema_exact_np(Xn))
        hs = model.zero_hidden(B, dev)
        S = np.asarray(b["S"])
        for s in range(0, TT, 1000):
            h, hs = model.backbone(fe[:, s:s + 1000], hs)
            y = model.head_direct(h).float().cpu().numpy()
            hn = h.half().cpu().numpy()
            Sc = S[:, s:s + 1000]
            rows = np.arange(s, s + 1000)
            keep = Sc | ((rows[None] >= W0) & (rng.random(Sc.shape) < 0.03))
            bi, ti = np.nonzero(keep)
            feats_l.append(hn[bi, ti])
            p_l.append(y[bi, ti])
            y_l.append(np.asarray(b["Y"], np.float32)[bi, ti + s])
            s_l.append(Sc[bi, ti])
            seq_l.append(bi + i0)
            row_l.append(ti + s)
        i0 += B
Hf = np.concatenate(feats_l)
P = np.concatenate(p_l)
Yv = np.clip(np.concatenate(y_l), -2, 2)
Sv = np.concatenate(s_l)
seq = np.concatenate(seq_l)
row = np.concatenate(row_l)
del feats_l
log(f"rows {len(seq):,} ({Sv.sum():,} scored); GPU done")
since = np.zeros(len(seq), np.float32)                      # rows since the last quote change
for i in range(n):
    m = np.flatnonzero(mk[i])
    sel = seq == i
    r = row[sel]
    last = m[np.searchsorted(m, r, side="right") - 1].astype(np.float32) if m.size else np.zeros(len(r))
    since[sel] = np.log1p(np.maximum(r - last, 0))
onehot = np.eye(4, dtype=np.float32)[cls[seq]]


def design(k):
    return np.concatenate([Hf.astype(np.float32), P[:, [k, 1 - k]], since[:, None], onehot,
                           np.full((len(seq), 1), k, np.float32)], 1)


X2 = np.concatenate([design(0), design(1)], 0)                     # both targets stacked
y2 = np.concatenate([Yv[:, 0], Yv[:, 1]])
p2 = np.concatenate([P[:, 0], P[:, 1]])
s2 = np.concatenate([Sv, Sv])
q2 = np.concatenate([seq, seq])
tgt = np.r_[np.zeros(len(seq), int), np.ones(len(seq), int)]
del Hf
rw = np.where(s2, 1.0, 0.1)
big = np.abs(y2) >= 1
PR = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5,
          bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=4, verbose=-1, seed=0)
PC = dict(PR, objective="binary")
NR = 300
half_seq = np.arange(n) % 2 == 0
out = {k: np.zeros(len(y2), np.float32) for k in ("S", "G", "A", "B")}
for fold in (0, 1):
    tr = half_seq[q2] if fold == 0 else ~half_seq[q2]
    te = ~tr
    w_reg = rw * np.abs(y2)
    models = {
        "S": (PR, tr, w_reg, y2),
        "G": (PC, tr, rw, big.astype(np.float32)),
        "A": (PR, tr & ~big, w_reg, y2),
        "B": (PR, tr & big, w_reg, y2),
    }
    for name, (prm, msk, w, lab) in models.items():
        ds = lgb.Dataset(X2[msk], label=lab[msk], weight=w[msk], free_raw_data=True)
        bst = lgb.train(prm, ds, NR)
        out[name][te] = bst.predict(X2[te]).astype(np.float32)
        log(f"fold {fold} model {name} trained on {msk.sum():,} rows")
        del ds, bst


def wp(pred, sel):
    r = []
    for k in (0, 1):
        m = sel & (tgt == k)
        yy, pp = y2[m].astype(np.float64), np.clip(pred[m], -2, 2).astype(np.float64)
        w = np.abs(yy)
        ym, pm = (w * yy).sum() / w.sum(), (w * pp).sum() / w.sum()
        r.append((w * (yy - ym) * (pp - pm)).sum() / np.sqrt((w * (yy - ym) ** 2).sum() * (w * (pp - pm) ** 2).sum()))
    return float(np.mean(r))


sc = s2.astype(bool)
g = out["G"]
res = {"GRU output (LB-best)": wp(p2, sc), "single LightGBM regressor": wp(out["S"], sc),
       "soft mixture g*B + (1-g)*A": wp(g * out["B"] + (1 - g) * out["A"], sc)}
for tau in (0.3, 0.5, 0.7):
    res[f"hard switch (B if gate > {tau})"] = wp(np.where(g > tau, out["B"], out["A"]), sc)
for a in (0.25, 0.5):
    res[f"GRU + {a} x (soft mixture - GRU)"] = wp(p2 + a * (g * out["B"] + (1 - g) * out["A"] - p2), sc)
o = np.argsort(g[sc])
lab = big[sc][o]
rk = np.empty(len(o))
rk[o] = np.arange(1, len(o) + 1)
auc = (rk[big[sc]].sum() - lab.sum() * (lab.sum() + 1) / 2) / (lab.sum() * (len(lab) - lab.sum()))
prec_top = big[sc][g[sc] > 0.5].mean()
print("\nH scored rows, cross-fitted (each half predicted by models trained on the other half):")
for k, v in res.items():
    print(f"   {k:42s} WP {v:.4f}  ({v - res['GRU output (LB-best)']:+.4f})")
sgn = np.sign(y2)
for nm, pr in (("GRU", p2), ("soft mixture", g * out["B"] + (1 - g) * out["A"]), ("hard switch 0.5", np.where(g > 0.5, out["B"], out["A"]))):
    m = sc & big
    print(f"   peak reach ({nm:15s}): average prediction on |y|>=1 rows = {np.mean(sgn[m] * pr[m]) / np.mean(np.abs(y2[m])):.2f} of the target")
print(f"   gate: AUC {auc:.3f} for 'this row is a peak'; when it says > 0.5 it is right {100 * prec_top:.0f}% "
      f"(base rate {100 * big[sc].mean():.0f}%), and it flags {100 * (g[sc] > 0.5).mean():.0f}% of scored rows")
(NEXT / "runs" / "mtp_20261106" / "lgbm_gate.json").write_text(json.dumps(dict(res=res, gate_auc=auc, gate_prec=prec_top), indent=1))
log("done")
