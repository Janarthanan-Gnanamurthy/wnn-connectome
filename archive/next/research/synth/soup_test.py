"""DIAGNOSTIC (inference only, no training): within-run weight soups of m1 (H192) EMA checkpoints, scored on H.
Compares soup(ep4,ep5), soup(ep3,ep4,ep5) against ep5 EMA with paired bootstrap, with and without group 1652."""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, r"D:\wnn_connectome_starterpack\next")
import nextlib as NL

RUN = Path(r"D:\wnn_connectome_starterpack\next\runs\m1_h192_s2_20261026_135613")
OUT = Path(__file__).resolve().parent
dev = "cuda" if torch.cuda.is_available() else "cpu"
groups = np.load(RUN / "oof" / "groups.npy")
reader = NL.SeqReader()

def load_ema(ep):
    m, ck, meta = NL.load_checkpoint(RUN / "checkpoints" / f"epoch{ep:03d}.pt", weights="ema", device="cpu")
    return m

def soup(eps):
    ms = [load_ema(e) for e in eps]
    base = ms[0]
    with torch.no_grad():
        ps = [list(m.parameters()) for m in ms]
        for j, p in enumerate(ps[0]):
            p.copy_(torch.stack([pp[j] for pp in ps]).mean(0))
        # buffers (non-param) must be identical across epochs; check
        for (n, b), *others in zip(base.named_buffers(), *[list(m.named_buffers()) for m in ms[1:]]):
            for (_, o) in others:
                assert torch.equal(b, o), n
    return base

res = {}
Yr = Mr = None
P5 = np.load(RUN / "oof" / "ema_epoch05_pred.npy")
variants = {"ep5_recomputed": [5], "soup45": [4, 5], "soup345": [3, 4, 5]}
preds = {}
for name, eps in variants.items():
    t = time.time()
    m = soup(eps).to(dev)
    P, Y, M = NL.predict_groups(m, reader, groups, batch=16, device=dev)
    preds[name] = P
    Yr, Mr = Y, M
    print(name, "pred done", round(time.time() - t), "s", flush=True)
    del m; torch.cuda.empty_cache()

keep = np.array([g != 1652 for g in groups])
M5 = NL.seq_moments(Yr, P5, Mr)
print("cached ep5 vs recomputed max|d|", float(np.abs(preds["ep5_recomputed"] - P5).max()))
for name, P in preds.items():
    Ms = NL.seq_moments(Yr, P, Mr)
    a = NL.paired_bootstrap(Ms, M5, n_boot=4000)
    b = NL.paired_bootstrap(Ms[keep], M5[keep], n_boot=4000)
    res[name] = dict(all=a, no1652=b)
    print(f"{name}: H {a['wp_a']:.5f} vs ep5 {a['wp_b']:.5f} d={a['delta']:+.5f} se={a['boot_se']:.5f} | no1652 d={b['delta']:+.5f} se={b['boot_se']:.5f} ci={b['ci95']}", flush=True)
json.dump(res, open(OUT / "soup_test.json", "w"), indent=1)
