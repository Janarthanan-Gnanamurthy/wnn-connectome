"""Coarse MIX report: all-class model + coarse joint head (blended by a tick-class head) vs D1, on H."""
import json, sys
from pathlib import Path
import numpy as np
NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import plot_top3 as T  # noqa: E402
R = NEXT / "runs"
H = list(NL.heldout_groups()); vc = NL.valid_classes()[H]
cat = {c["g"]: c for c in json.loads((R / "seq_categories_H.json").read_text())}
unch = np.array([not cat[g]["chained"] for g in H]); co = vc == 3
Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], np.float32)
M = np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[H]).astype(bool)
rng = np.random.default_rng(0)
def boot(Ma, Mb, sel, B=4000):
    idx = np.flatnonzero(sel); d = []
    for _ in range(B):
        ii = rng.choice(idx, len(idx)); d.append(NL.wp_from_moments(Ma[ii].sum(0))[0] - NL.wp_from_moments(Mb[ii].sum(0))[0])
    return np.percentile(d, [2.5, 97.5])
def latest(prefix):
    c = sorted(R.glob(prefix + "_2*")); return c[-1] if c else None
D1 = R / "ftD1_H_hard_20261027_015623"
subsets = (("all H", np.ones(len(H), bool)), ("coarse", co), ("other classes", ~co), ("unchained H", unch), ("unchained coarse", unch & co))
for ep in (3, 6):
    Mc = NL.seq_moments(Y, np.asarray(T.load_src(D1, ep, H), np.float32), M)
    print(f"\nfine-tune epoch {ep}" + ("  (pre-registered)" if ep == 6 else ""))
    print("   D1 control: " + " | ".join(f"{nm} {NL.wp_from_moments(Mc[s].sum(0))[0]:.4f}" for nm, s in subsets))
    for tag, prefix in (("M1 D1 pretrain -> fine-tune with mixed heads", "ftCMIX_ft_H"),
                        ("M2 mixed-head pretrain -> fine-tune", "ftCMIX_pre_H")):
        run = latest(prefix)
        if run is None:
            print(f"   {tag}: missing"); continue
        Mx = NL.seq_moments(Y, np.asarray(T.load_src(run, ep, H), np.float32), M)
        parts = []
        for nm, s in subsets:
            d = NL.wp_from_moments(Mx[s].sum(0))[0] - NL.wp_from_moments(Mc[s].sum(0))[0]
            ci = boot(Mx, Mc, s)
            parts.append(f"{nm} {NL.wp_from_moments(Mx[s].sum(0))[0]:.4f} ({d:+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}])")
        print(f"   {tag}:\n      " + "\n      ".join(parts))
pre = latest("CMIX_s42")
if pre is not None:
    h = json.loads((pre / "summary.json").read_text())["history"] if (pre / "summary.json").exists() else []
    print("\npretrain H by epoch: mixed " + " ".join(f"{x['wp']:.4f}" for x in h) + " | D1 0.6684 0.6718 0.6719 0.6724 0.6723")
