"""Order-flow imbalance (OFI, Cont-Kukanov-Stoikov 2014) probe for coarse-tick move direction.
The i0 book is anonymised (explore2.py): a quote shift moves each 11-column price group along one fixed direction
(SVD share 0.7-0.9, |cos| 0.96-1.0 between sequences), volumes are per-column Gaussian quantiles. Per row (causal):
  dPb, dPa  = row-to-row change of the bid / ask price group projected on its pooled first change direction (signed shift)
  qb, qa    = side depth proxy = sum of ndtr(volume columns)
  e         = Cont OFI: [dPb>=0] qb_t - [dPb<=0] qb_t-1 - [dPa<=0] qa_t + [dPa>=0] qa_t-1   (0 when the book is unchanged)
  features  = e and its bid / ask parts summed over 1 / 5 / 20 / 100 / 500 rows and over the last 1 / 3 / 10 / 30 book
              events, the same divided by the mean depth, net shift counts over 20 / 100 / 500 rows, and the volume-change
              flow on the top-3 pooled volume-change components per side split by quote state (unchanged / up / down)
              over 5 / 20 / 100 rows.
Arms on the 697 coarse valid sequences (chain-grouped 2-fold, every 4th scored row; GRU = the LB-best pretrain e7,
out-of-sample on valid):
  GRU        the predicted move (t0 - t1) / 2 alone
  control    LightGBM on GRU outputs + raw i0 columns + a0-a7          (same learner, no order flow)
  ofi        control + the order-flow features
  ofi_only   the order-flow features alone
Direction AUC on BIG-move rows (|move| >= 4 ticks) and on all non-zero-move rows; coarse WP with the stacked move
blended into the GRU's move. GO: ofi - control >= +0.01 big-move AUC in both folds, or coarse WP >= +0.01 in both.
usage: python ofi_probe.py [--max-seqs N] [--workers 6] [--every 4]"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(NEXT))
HERE = Path(__file__).resolve().parent
PRE7 = Path(r"C:\Users\janag\AppData\Local\Temp\claude\8b04305891a6bd71\b073e63e-b889-470a-ae91-e69085291d85"
            r"\scratchpad\coarse_audit\pre7_valid_pred.npy")
RAWC = np.r_[0:52, 104:112]
WIN = (1, 5, 20, 100, 500)
EVW = (1, 3, 10, 30)


def roll_sum(x, k):
    c = np.cumsum(np.concatenate([np.zeros((1,) + x.shape[1:]), x]), 0)
    return c[1:] - c[np.maximum(np.arange(1, len(x) + 1) - k, 0)]


def ev_sum(x, ev, k):
    """sum of x over the last k event rows (ev bool), carried forward between events."""
    idx = np.flatnonzero(ev)
    out = np.zeros(len(x))
    if len(idx) == 0:
        return out
    cs = np.cumsum(x[idx])
    s = cs - np.concatenate([np.zeros(k), cs[:-k]]) if len(cs) > k else cs
    n_ev = np.cumsum(ev)
    has = n_ev > 0
    out[has] = s[n_ev[has] - 1]
    return out


def directions(rd, seqs):
    """pooled first change direction of the i0 bid / ask price groups and the top-3 volume-change components per side."""
    from scipy.special import ndtr
    acc = {k: [] for k in ("pb", "pa", "vb", "va")}
    for g in seqs:
        X = np.asarray(rd.read("valid", int(g), targets=False)[0], np.float64)
        for k, sl, f in (("pb", slice(0, 11), None), ("pa", slice(11, 22), None),
                         ("vb", slice(22, 33), ndtr), ("va", slice(33, 44), ndtr)):
            A = X[:, sl] if f is None else f(X[:, sl])
            D = np.diff(A, axis=0); D = D[np.abs(D).sum(1) > 1e-9]
            acc[k].append(D[:: max(1, len(D) // 4000)])
    out = {}
    for k, v in acc.items():
        _, _, vt = np.linalg.svd(np.concatenate(v), full_matrices=False)
        out[k] = vt[:1] if k in ("pb", "pa") else vt[:3]
    if np.median(np.concatenate(acc["pb"]) @ out["pb"][0]) < 0:      # cosmetic: keep the sign convention stable
        out["pb"] = -out["pb"]
    shifts = [(np.diff(np.asarray(rd.read("valid", int(g), targets=False)[0], np.float64)[:, 0:11], axis=0) @ out["pb"][0],
               np.diff(np.asarray(rd.read("valid", int(g), targets=False)[0], np.float64)[:, 11:22], axis=0) @ out["pa"][0])
              for g in seqs[:5]]
    b, a = np.concatenate([s[0] for s in shifts]), np.concatenate([s[1] for s in shifts])
    both = (np.abs(b) > 1e-6) & (np.abs(a) > 1e-6)
    if np.mean(np.sign(b[both]) == np.sign(a[both])) < 0.5:          # bid and ask shift the same way on whole-book moves
        out["pa"] = -out["pa"]
    return out


_W = {}


def _init(dirs):
    import nextlib as NL
    _W["NL"] = NL; _W["rd"] = NL.SeqReader(); _W["dirs"] = dirs
    _W["Yc"] = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r"); _W["Mc"] = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
    _W["Pm"] = np.load(PRE7, mmap_mode="r")


def build(args):
    g, every = args
    from scipy.special import ndtr
    NL, Yc, Mc, Pm, D = _W["NL"], _W["Yc"], _W["Mc"], _W["Pm"], _W["dirs"]
    U = NL.UNITS[3]
    m = np.asarray(Mc[g]).astype(bool)
    if not m.any():
        return None
    X = np.asarray(_W["rd"].read("valid", int(g), targets=False)[0], np.float64)
    T = len(X)
    dPb = np.diff(X[:, 0:11], axis=0, prepend=X[:1, 0:11]) @ D["pb"][0]
    dPa = np.diff(X[:, 11:22], axis=0, prepend=X[:1, 11:22]) @ D["pa"][0]
    tol = 1e-4
    upb, dnb, upa, dna = dPb > tol, dPb < -tol, dPa > tol, dPa < -tol
    Vb, Va = ndtr(X[:, 22:33]), ndtr(X[:, 33:44])
    qb, qa = Vb.sum(1), Va.sum(1)
    qb1, qa1 = np.concatenate([qb[:1], qb[:-1]]), np.concatenate([qa[:1], qa[:-1]])
    eb = np.where(upb, qb, 0) - np.where(dnb, qb1, 0) + np.where(~upb & ~dnb, qb - qb1, 0)
    ea = np.where(dna, qa, 0) - np.where(upa, qa1, 0) + np.where(~upa & ~dna, qa - qa1, 0)
    e = eb - ea
    ev = (np.abs(dPb) > tol) | (np.abs(dPa) > tol) | (np.abs(qb - qb1) > 1e-9) | (np.abs(qa - qa1) > 1e-9)
    depth = np.maximum(1e-3, roll_sum((qb + qa) / 2, 500) / np.minimum(np.arange(1, T + 1), 500))
    f = {}
    for w in WIN:
        f[f"ofi_{w}"] = roll_sum(e, w); f[f"ofib_{w}"] = roll_sum(eb, w); f[f"ofia_{w}"] = roll_sum(ea, w)
        f[f"ofin_{w}"] = f[f"ofi_{w}"] / depth
    for k in EVW:
        f[f"ofiev_{k}"] = ev_sum(e, ev, k)
        f[f"ofiev_n_{k}"] = f[f"ofiev_{k}"] / depth
    net = (upb.astype(float) + upa) - (dnb.astype(float) + dna)
    for w in (20, 100, 500):
        f[f"shift_{w}"] = roll_sum(net, w)
    dVb = np.diff(Vb, axis=0, prepend=Vb[:1]) @ D["vb"].T            # (T, 3)
    dVa = np.diff(Va, axis=0, prepend=Va[:1]) @ D["va"].T
    st = {"same": ~upb & ~dnb & ~upa & ~dna, "up": upb | upa, "dn": dnb | dna}
    for side, dV in (("b", dVb), ("a", dVa)):
        for sk, sm in st.items():
            for w in (5, 20, 100):
                R = roll_sum(dV * sm[:, None], w)
                for j in range(3):
                    f[f"vflow{side}{j}_{sk}_{w}"] = R[:, j]
    f["depth"] = depth; f["imb_now"] = (qb - qa) / np.maximum(qb + qa, 1e-3)
    idk = np.flatnonzero(m)[::every]
    y = np.asarray(Yc[g], np.float64)[idk]
    mt = np.round((y[:, 0] - y[:, 1]) / U)
    F = np.stack([f[k][idk] for k in f], 1).astype(np.float32)
    R0 = X[idk][:, RAWC].astype(np.float32)
    p = np.asarray(Pm[g], np.float32)[idk]
    return list(f), F, R0, p, np.clip(y, -2, 2).astype(np.float32), mt


def auc(lab, score):
    lab = np.asarray(lab, bool); score = np.asarray(score, np.float64)
    o = np.argsort(score, kind="mergesort"); sc, lb = score[o], lab[o]
    _, start = np.unique(sc, return_index=True)
    gn = np.add.reduceat((~lb).astype(float), start); gp = np.add.reduceat(lb.astype(float), start)
    return float((gp * (np.cumsum(gn) - gn + 0.5 * gn)).sum() / (gp.sum() * gn.sum()))


def wp_cls(Y, P):
    out = []
    for k in range(2):
        y, p, w = Y[:, k], np.clip(P[:, k], -2, 2), np.abs(Y[:, k])
        my, mp = (w * y).sum() / w.sum(), (w * p).sum() / w.sum()
        out.append((w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum()))
    return float(np.mean(out))


if __name__ == "__main__":
    import lightgbm as lgb
    import nextlib as NL
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seqs", type=int, default=0); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--every", type=int, default=4)
    a = ap.parse_args()
    vc = NL.valid_classes()
    fold = np.array(json.load(open(NEXT / "folds" / "folds_K5_chain2026.json"))["fold"])
    seqs = np.flatnonzero(vc == 3)
    if a.max_seqs:
        seqs = seqs[: a.max_seqs]
    t0 = time.time()
    dirs = directions(NL.SeqReader(), seqs[:20])
    print(f"directions from 20 seqs in {time.time() - t0:.0f}s", flush=True)
    with Pool(a.workers, initializer=_init, initargs=(dirs,)) as pool:
        res = [(g, r) for g, r in zip(seqs, pool.imap(build, [(int(g), a.every) for g in seqs], chunksize=4)) if r is not None]
    names = res[0][1][0]
    F = np.concatenate([r[1] for _, r in res]); R0 = np.concatenate([r[2] for _, r in res])
    PP = np.concatenate([r[3] for _, r in res]); YK = np.concatenate([r[4] for _, r in res])
    MT = np.concatenate([r[5] for _, r in res])
    S = np.concatenate([np.full(len(r[1]), fold[g] % 2) for g, r in res])
    del res
    G = np.stack([(PP[:, 0] - PP[:, 1]) / 2, (PP[:, 0] + PP[:, 1]) / 2], 1)
    B, NZ, DR = np.abs(MT) >= 4, MT != 0, MT > 0
    print(f"rows {len(F)} (big {B.mean():.2f}, non-zero {NZ.mean():.2f}), {F.shape[1]} order-flow features, "
          f"built in {time.time() - t0:.0f}s", flush=True)
    cls_p = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=5000, feature_fraction=0.7,
                 bagging_fraction=0.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, num_threads=16, seed=0)
    reg_p = dict(cls_p, objective="regression")
    arms = {"control": np.concatenate([G, R0], 1), "ofi": np.concatenate([G, R0, F], 1), "ofi_only": F}
    rng = np.random.default_rng(0); out = {}
    w = (np.abs(YK[:, 0]) + np.abs(YK[:, 1])) / 2; mv = (YK[:, 0] - YK[:, 1]) / 2
    uni = sorted(((abs(auc(DR[B], F[B, j]) - 0.5) + 0.5, names[j]) for j in range(F.shape[1])), reverse=True)
    print("single-feature big-move direction AUC (sign-free), best 12: "
          + ", ".join(f"{n} {v:.3f}" for v, n in uni[:12]), flush=True)
    for fo in (0, 1):
        tr, te = S != fo, S == fo
        r = {"big_gru": auc(DR[te & B], G[te & B, 0]), "nz_gru": auc(DR[te & NZ], G[te & NZ, 0])}
        base = wp_cls(YK[te], PP[te]); r["wp_gru"] = base
        for name, Xf in arms.items():
            mdl = lgb.train(cls_p, lgb.Dataset(Xf[tr & NZ], DR[tr & NZ], weight=np.abs(MT[tr & NZ])), num_boost_round=300)
            pr = mdl.predict(Xf[te & NZ])
            r[f"big_{name}"] = auc(DR[te & NZ][B[te & NZ]], pr[B[te & NZ]]); r[f"nz_{name}"] = auc(DR[te & NZ], pr)
            if name == "ofi_only":
                imp = mdl.feature_importance("gain"); top = np.argsort(-imp)[:12]
                r["top_ofi_only"] = [(names[t], round(float(imp[t] / imp.sum()), 3)) for t in top]
            if name == "ofi_only":
                continue
            sub = tr & (rng.random(len(tr)) < 0.7)
            reg = lgb.train(reg_p, lgb.Dataset(Xf[sub], mv[sub], weight=w[sub]), num_boost_round=300)
            mt_ = reg.predict(Xf[te]); sh, mh = G[te, 1], G[te, 0]
            sc = (w[te] * mh * mt_).sum() / max(1e-12, (w[te] * mt_ * mt_).sum())
            for al in (0.25, 0.5, 1.0):
                m2 = (1 - al) * mh + al * sc * mt_
                r[f"wp_{name}_a{al}"] = wp_cls(YK[te], np.stack([sh + m2, sh - m2], 1))
        out[fo] = r
        print(f"fold {fo}: BIG-move direction AUC  GRU {r['big_gru']:.4f} | control {r['big_control']:.4f} | ofi "
              f"{r['big_ofi']:.4f} | ofi only {r['big_ofi_only']:.4f}  -> ofi - control {r['big_ofi'] - r['big_control']:+.4f}, "
              f"ofi - GRU {r['big_ofi'] - r['big_gru']:+.4f}", flush=True)
        print(f"        non-zero-move direction AUC  GRU {r['nz_gru']:.4f} | control {r['nz_control']:.4f} | ofi "
              f"{r['nz_ofi']:.4f} | ofi only {r['nz_ofi_only']:.4f}", flush=True)
        for name in ("control", "ofi"):
            print(f"        COARSE WP {name}: GRU {base:.4f} | " + ", ".join(
                f"blend {al} {r[f'wp_{name}_a{al}']:.4f} ({r[f'wp_{name}_a{al}'] - base:+.4f})" for al in (0.25, 0.5, 1.0)),
                flush=True)
        print(f"        top order-flow features (ofi only): {r['top_ofi_only']}", flush=True)
    gd = [out[f]["big_ofi"] - out[f]["big_control"] for f in (0, 1)]
    gw = [max(out[f][f"wp_ofi_a{al}"] for al in (0.25, 0.5, 1.0)) - out[f]["wp_gru"] for f in (0, 1)]
    gwc = [max(out[f][f"wp_control_a{al}"] for al in (0.25, 0.5, 1.0)) - out[f]["wp_gru"] for f in (0, 1)]
    go = min(gd) >= 0.01 or min(gw) >= 0.01
    print(f"\nVERDICT: big-move direction ofi - control {gd[0]:+.4f} / {gd[1]:+.4f}; coarse WP best blend ofi "
          f"{gw[0]:+.4f} / {gw[1]:+.4f} (control {gwc[0]:+.4f} / {gwc[1]:+.4f}) -> " + ("GO" if go else "NO-GO"))
    json.dump({str(k): v for k, v in out.items()}, open(HERE / "ofi_probe.json", "w"), indent=1, default=str)
