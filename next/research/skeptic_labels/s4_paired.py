"""DIAGNOSTIC: paired (same-sample) differences between checkpoints of one run: does extra memorisation of R cost H?"""
import numpy as np, random, json
mom = dict(np.load(r"D:\wnn_connectome_starterpack\next\research\skeptic_labels\s1_moments.npz"))
H = np.array(sorted(random.Random(42).sample(range(1873), 256))); R = np.array([g for g in range(1873) if g not in set(H)])
def wp(Ms):
    s = Ms.sum(0); r = []
    for j in range(2):
        W, Sy, Sp, Syy, Spp, Syp = s[j]; r.append((Syp - Sy*Sp/W)/np.sqrt((Syy - Sy*Sy/W)*(Spp - Sp*Sp/W)))
    return float(np.mean(r))
rng = np.random.RandomState(1)
for a, b in [("cklatest", "ckbest"), ("epoch5", "ckbest"), ("cklatest", "epoch5")]:
    dH = wp(mom[a][H]) - wp(mom[b][H]); dR = wp(mom[a][R]) - wp(mom[b][R])
    bs = []
    for _ in range(1000):
        h = rng.choice(H, len(H)); r = rng.choice(R, len(R))
        bs.append((wp(mom[a][h]) - wp(mom[b][h]), (wp(mom[a][r]) - wp(mom[b][r])) - (wp(mom[a][h]) - wp(mom[b][h]))))
    bs = np.array(bs)
    print(f"{a}-{b}: dH {dH:+.4f} (se {bs[:,0].std():.4f})  d_optimism {dR-dH:+.4f} (se {bs[:,1].std():.4f})")
