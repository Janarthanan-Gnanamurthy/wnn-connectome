# D1: how much does the TARGET (privileged, available on train) tell about is_scored, beyond causal clocks?
# Uses cached valid y / mask (no model, no training). AUC via rank statistic, per tick class.
import numpy as np, os
S = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad"
Y = np.load(os.path.join(S, 'errors', 'cache', 'y.npy'), mmap_mode='r')
M = np.load(os.path.join(S, 'errors', 'cache', 'mask.npy'), mmap_mode='r')
cls = np.load(os.path.join(S, 'coarse', 'cache', 'valid_cls.npy'))
UNITS = [0.1254, 0.2413, 0.4685, 0.6569]
rng = np.random.default_rng(0)

def auc(score, lab):
    o = np.argsort(score, kind='mergesort'); r = np.empty(len(score)); r[o] = np.arange(1, len(score) + 1)
    # average ranks for ties
    s_sorted = score[o]; _, idx, cnt = np.unique(s_sorted, return_index=True, return_counts=True)
    for i, c in zip(idx, cnt):
        if c > 1: r[o[i:i + c]] = i + (c + 1) / 2.0
    n1 = lab.sum(); n0 = len(lab) - n1
    return (r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def feats(y, unit):
    k = np.round(y / unit).astype(int)
    ch = np.r_[True, np.any(k[1:] != k[:-1], axis=1)]
    idx = np.where(ch)[0]
    # rows since last change (causal: a6 floor marks these) and rows until next change (future)
    last = np.maximum.accumulate(np.where(ch, np.arange(len(k)), 0))
    nxt = np.empty(len(k), int); nxt_idx = np.r_[idx[1:], len(k)]
    seg = np.searchsorted(idx, np.arange(len(k)), side='right') - 1
    nxt = nxt_idx[seg] - np.arange(len(k))
    since = np.arange(len(k)) - last
    seglen = since + nxt
    return k, since, nxt, seglen

out = []
for c in range(4):
    gs = np.where(cls == c)[0]
    gs = rng.choice(gs, min(len(gs), 150), replace=False)
    K, SI, NX, SL, MM = [], [], [], [], []
    for g in gs:
        y = np.asarray(Y[g]); m = np.asarray(M[g])
        k, si, nx, sl = feats(y, UNITS[c])
        sl_ = slice(99, None)
        K.append(k[sl_]); SI.append(si[sl_]); NX.append(nx[sl_]); SL.append(sl[sl_]); MM.append(m[sl_])
    K = np.concatenate(K); SI = np.concatenate(SI); NX = np.concatenate(NX); SL = np.concatenate(SL); MM = np.concatenate(MM)
    kc = np.clip(K, -6, 9)
    # half split for out-of-sample lookup tables
    n = len(MM); half = np.zeros(n, bool); half[: n // 2] = True
    def lut_auc(keys):
        keys = np.asarray(keys)
        u, inv = np.unique(keys, return_inverse=True)
        num = np.bincount(inv[half], weights=MM[half], minlength=len(u)); den = np.bincount(inv[half], minlength=len(u))
        p = (num + 1) / (den + 2)
        sc = p[inv][~half]
        return auc(sc + 1e-9 * rng.random((~half).sum()), MM[~half])
    lb = lambda v: np.minimum(np.floor(np.log2(v + 1)).astype(int), 14)
    st = (kc[:, 0] + 6) * 16 + (kc[:, 1] + 6)
    r = dict(cls=c, rows=n, scored_frac=MM.mean(),
             auc_state=lut_auc(st),
             auc_since=lut_auc(lb(SI)),
             auc_since_state=lut_auc(st * 16 + lb(SI)),
             auc_until=lut_auc(lb(NX)),
             auc_seglen=lut_auc(lb(SL)),
             auc_since_until=lut_auc(lb(SI) * 16 + lb(NX)),
             auc_all=lut_auc((st * 16 + lb(SI)) * 16 + lb(NX)))
    # P(scored | spread-sum) table
    ssum = -(K[:, 0] + K[:, 1])
    tab = {int(v): (round(float(MM[ssum == v].mean()), 3), int((ssum == v).sum())) for v in np.unique(np.clip(ssum, -4, 6)) if (ssum == v).sum() > 1000}
    r['P_scored_by_sum'] = tab
    out.append(r); print(r, flush=True)
