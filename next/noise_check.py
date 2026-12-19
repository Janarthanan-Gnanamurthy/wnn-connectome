"""How much noisier is an H-only (256) comparison than a full-valid (1,873) OOF comparison?
Paired bootstrap SE of WP differences between existing cached models (inference caches only)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL  # noqa: E402

Y = np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")
M = np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")
H = NL.heldout_groups()
allg = list(range(NL.N_VALID))
mom = {}
for name in ("ckbest", "epoch5", "cklatest", "mdn"):
    P = np.load(NL.find_base_cache(name), mmap_mode="r")
    mom[name] = np.stack([NL.seq_moments(np.asarray(Y[g])[None], np.asarray(P[g])[None], np.asarray(M[g])[None])[0]
                          for g in allg])
inH = np.zeros(NL.N_VALID, bool)
inH[H] = True
out = {}
for a, b in (("ckbest", "epoch5"), ("cklatest", "ckbest"), ("mdn", "ckbest")):
    for tag, sel in (("H256", inH), ("all1873", np.ones(NL.N_VALID, bool)), ("R1617", ~inH)):
        r = NL.paired_bootstrap(mom[a][sel], mom[b][sel], 2000, seed=0)
        out[f"{a}-{b} {tag}"] = r
        print(f"{a:9s}-{b:7s} {tag:8s} n={r['n_seqs']:5d} delta {r['delta']:+.5f} SE {r['boot_se']:.5f} CI [{r['ci95'][0]:+.5f},{r['ci95'][1]:+.5f}]")
run = NL.RunDir("noise_check")
run.save_json("noise.json", out)
