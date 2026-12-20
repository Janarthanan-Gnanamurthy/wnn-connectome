# D3: is "objective diversity" a source of ensemble/distillation headroom for our models?
# Pairwise weighted prediction correlation (scored rows, metric weights) and equal-weight blend gain, cached predictions only.
import numpy as np, os, itertools
S = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad"
C = os.path.join(S, 'errors', 'cache')
Y = np.load(os.path.join(C, 'y.npy'), mmap_mode='r'); M = np.load(os.path.join(C, 'mask.npy'), mmap_mode='r')
H = np.load(os.path.join(S, 'coarse', 'cache', 'H.npy'))
names = {'ckbest': 'ckbest.npy', 'cklatest': 'cklatest.npy', 'mdn': 'mdn.npy', 'mdnfast': 'mdnfast.npy', 'aux': 'aux.npy',
         'auxfast': 'auxfast.npy', 'holdjump': 'holdjump.npy', 'latched': 'latched.npy', 'baseline': 'baseline.npy'}
P = {k: np.load(os.path.join(C, v), mmap_mode='r') for k, v in names.items()}
P['epoch5'] = np.load(r'D:\wnn_connectome_starterpack\next\cache\epoch5.npy', mmap_mode='r')
keys = list(P)
def gather(groups):
    ys, ms, ps = [], [], {k: [] for k in keys}
    for g in groups:
        m = np.asarray(M[g]); ys.append(np.asarray(Y[g])[m])
        for k in keys: ps[k].append(np.asarray(P[k][g])[m])
    y = np.concatenate(ys); return y, {k: np.concatenate(v) for k, v in ps.items()}
def wp(y, p):
    out = []
    for j in range(2):
        yy = np.clip(y[:, j], -2, 2); pp = np.clip(p[:, j], -2, 2); w = np.abs(yy); W = w.sum()
        my = (w * yy).sum() / W; mp = (w * pp).sum() / W
        out.append((w * (yy - my) * (pp - mp)).sum() / np.sqrt((w * (pp - mp) ** 2).sum() * (w * (yy - my) ** 2).sum()))
    return np.mean(out)
def wcorr(y, a, b):
    out = []
    for j in range(2):
        w = np.abs(np.clip(y[:, j], -2, 2)); W = w.sum(); aa = a[:, j]; bb = b[:, j]
        ma = (w * aa).sum() / W; mb = (w * bb).sum() / W
        out.append((w * (aa - ma) * (bb - mb)).sum() / np.sqrt((w * (aa - ma) ** 2).sum() * (w * (bb - mb) ** 2).sum()))
    return np.mean(out)
y, p = gather(H)
single = {k: wp(y, p[k]) for k in keys}
print('H singles:', {k: round(v, 5) for k, v in sorted(single.items(), key=lambda t: -t[1])})
rows = []
for a, b in itertools.combinations([k for k in keys if k != 'baseline'], 2):
    sa = p[a].std(0); sb = p[b].std(0)
    blend = 0.5 * (p[a] / sa + p[b] / sb) * (0.5 * (sa + sb))
    resid_a = y - p[a]; resid_b = y - p[b]
    rows.append((a, b, wcorr(y, p[a], p[b]), wcorr(y, resid_a, resid_b), wp(y, blend) - max(single[a], single[b])))
rows.sort(key=lambda r: r[2])
print('pair, pred corr, residual corr, blend - best single (H, scored rows, metric weights)')
for r in rows: print('%-9s %-9s pred_corr %.4f resid_corr %.4f blend_gain %+.5f' % r)
