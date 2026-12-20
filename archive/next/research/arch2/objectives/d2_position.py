# D2: does accuracy / calibration decay with position in the 20k-row sequence (dozken's 'recurrent-state degradation')?
# Cached predictions only. Weighted Pearson pooled across sequences, per position band; also weighted slope of y on p.
import numpy as np, os
S = r"C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad"
Y = np.load(os.path.join(S, 'errors', 'cache', 'y.npy'), mmap_mode='r')
M = np.load(os.path.join(S, 'errors', 'cache', 'mask.npy'), mmap_mode='r')
H = np.load(os.path.join(S, 'coarse', 'cache', 'H.npy'))
models = {'baseline': os.path.join(S, 'errors', 'cache', 'baseline.npy'),
          'ckbest': os.path.join(S, 'errors', 'cache', 'ckbest.npy'),
          'epoch5': r'D:\wnn_connectome_starterpack\next\cache\epoch5.npy',
          'mdn': os.path.join(S, 'errors', 'cache', 'mdn.npy')}
bands = [(99, 2500), (2500, 5000), (5000, 10000), (10000, 15000), (15000, 20000)]
def stats(y, p, w):
    W = w.sum(); my = (w * y).sum() / W; mp = (w * p).sum() / W
    cov = (w * (y - my) * (p - mp)).sum(); vp = (w * (p - mp) ** 2).sum(); vy = (w * (y - my) ** 2).sum()
    return cov / np.sqrt(vp * vy), cov / vp
for sel_name, groups in [('H', H), ('all', np.arange(1873))]:
    for name, f in models.items():
        P = np.load(f, mmap_mode='r')
        acc = {b: [[], [], []] for b in bands}
        for g in groups:
            y = np.clip(np.asarray(Y[g]), -2, 2); p = np.clip(np.asarray(P[g]), -2, 2); m = np.asarray(M[g])
            for b in bands:
                mm = m[b[0]:b[1]]
                acc[b][0].append(y[b[0]:b[1]][mm]); acc[b][1].append(p[b[0]:b[1]][mm])
        line = []
        for b in bands:
            y = np.concatenate(acc[b][0]); p = np.concatenate(acc[b][1])
            r = [stats(y[:, j], p[:, j], np.abs(y[:, j])) for j in range(2)]
            line.append('%5d-%5d WP %.4f slope %.2f/%.2f' % (b[0], b[1], (r[0][0] + r[1][0]) / 2, r[0][1], r[1][1]))
        print(sel_name, name, ' | '.join(line), flush=True)
