"""Step-1 coarse specialist report: coarse H (96 seqs) and unchained coarse H (58), paired bootstrap vs the D1 control."""
import json, sys
from pathlib import Path
import numpy as np
NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
R = NEXT / "runs"
H = list(NL.heldout_groups())
vc = NL.valid_classes()
CH = [g for g in H if vc[g] == 3]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
unch = np.array([not cat[g]["chained"] for g in CH])
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[CH], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[CH]).astype(bool)
def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None
ctrl = np.asarray(T.load_src(R / "ftD1_H_hard_20261027_015623", 6, CH), np.float32)
Mc = NL.seq_moments(Y, ctrl, M)
rng = np.random.default_rng(0)
def boot(Ma, Mb, sel, B=4000):
    idx = np.flatnonzero(sel); d = []
    for _ in range(B):
        ii = rng.choice(idx, len(idx)); d.append(NL.wp_from_moments(Ma[ii].sum(0))[0] - NL.wp_from_moments(Mb[ii].sum(0))[0])
    return np.mean(d), np.percentile(d, [2.5, 97.5])
allsel = np.ones(len(CH), bool)
print(f"coarse H: {len(CH)} seqs ({unch.sum()} unchained). Control D1 (all-class pretrain + all-R fine-tune) e6: "
      f"coarse {NL.wp_from_moments(Mc.sum(0))[0]:.4f}, unchained coarse {NL.wp_from_moments(Mc[unch].sum(0))[0]:.4f}")
print("pre-registered comparison: fine-tune epoch 6 (D1's protocol); epoch 3 shown for reference; gate +0.011 coarse, CI > 0\n")
for tag, prefix in (("1c  D1 pretrain -> coarse-only fine-tune", "ftCO_1c_H"),
                    ("1a  coarse-only pretrain + joint head -> coarse fine-tune", "ftCO_1a_H"),
                    ("1b  coarse-only pretrain, plain head -> coarse fine-tune", "ftCO_1b_H")):
    run = latest(prefix)
    if run is None:
        print(f"{tag}: missing"); continue
    for ep in (3, 6):
        P = np.asarray(T.load_src(run, ep, CH), np.float32)
        Mx = NL.seq_moments(Y, P, M)
        a, ca = boot(Mx, Mc, allsel)
        u, cu = boot(Mx, Mc, unch)
        print(f"{tag:58s} e{ep}: coarse {NL.wp_from_moments(Mx.sum(0))[0]:.4f} ({a:+.4f} [{ca[0]:+.4f},{ca[1]:+.4f}]) | "
              f"unchained {NL.wp_from_moments(Mx[unch].sum(0))[0]:.4f} ({u:+.4f} [{cu[0]:+.4f},{cu[1]:+.4f}])")
