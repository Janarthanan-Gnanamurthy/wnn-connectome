"""Post-training weight quantisation probe (2026-11-10): fake-quantise the LB-best fine-tuned model's matrices in torch
(symmetric, per output row, optional groups along the input dim) and score H. Tells whether int4 / int5 / int6 weights
are viable WITHOUT quantisation-aware training before any int4 kernel is written (int8 per column = the shipped engine).
usage: python int4_probe.py [--ckpt runs/ftDBT_L3H320_H_20261108_012924/checkpoints/epoch002.pt] [--n 256] [--batch 32]"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", default="runs/ftDBT_L3H320_H_20261108_012924/checkpoints/epoch002.pt")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--batch", type=int, default=32)
ap.add_argument("--out", default="runs/int4_probe_20261110.json")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base, _, meta = NL.load_checkpoint(NEXT / a.ckpt, weights="auto", device=dev)
base.eval()
print(f"model {meta['arch']} ({meta['weights_used']} weights)", flush=True)
# matrices the C engine stores quantised (per OUTPUT column there == per output row of torch's [out, in] weights);
# head_direct.3 (2 x 64) stays float32 in the engine, the aux heads are not exported
MATS = [n for n, p in base.named_parameters() if p.dim() == 2 and ("weight" in n.split(".")[-1])
        and (n.startswith(("input_proj", "blocks")) or n == "head_direct.0.weight")]
# (2026-11-10 03:25 fix: the first version required n.endswith("weight"), which excluded the GRU matrices weight_ih_l0 /
#  weight_hh_l0 -- 78% of the parameters -- so its "int4" rows only quantised the input projection, gates and head)
assert any("weight_hh" in n for n in MATS), MATS
print("quantised matrices:", MATS, flush=True)


def fake_quant(w: torch.Tensor, qmax: int, group: int | None):
    """symmetric round-to-nearest, scale = max|w| / qmax per output row (group=None) or per group of `group` inputs
    (the last group may be shorter: the input dim is zero-padded to a multiple of `group`)."""
    out = w.detach().clone().float()
    O, I = out.shape
    g = I if group is None else group
    pad = (-I) % g
    if pad:
        out = torch.nn.functional.pad(out, (0, pad))
    v = out.view(O, (I + pad) // g, g)
    s = v.abs().amax(dim=2, keepdim=True) / qmax
    s = torch.where(s > 0, s, torch.ones_like(s))
    q = torch.clamp(torch.round(v / s), -qmax, qmax)
    return (q * s).view(O, I + pad)[:, :I]


def kind(name):
    if name.startswith("input_proj"):
        return "IP"
    if "weight_ih" in name:
        return "IH"
    if "weight_hh" in name:
        return "HH"
    if "highway_gate" in name:
        return "G"
    return "HD"


# (label, default (qmax, group), overrides {kind: (qmax, group)}); qmax None = keep float
CONFIGS = [("fp32 (torch reference)", None, {}), ("int8 col", (127, None), {}), ("int4 col", (7, None), {}),
           ("int4 g128", (7, 128), {}), ("int4 g64", (7, 64), {}), ("int4 g32", (7, 32), {}), ("int4 g16", (7, 16), {}),
           ("int5 g64", (15, 64), {}), ("int3 g32", (3, 32), {}),
           ("int4 g64, IP int8", (7, 64), {"IP": (127, None)}),
           ("int4 g64, IP+HD int8", (7, 64), {"IP": (127, None), "HD": (127, None)}),
           ("int4 g64, IP+G int8", (7, 64), {"IP": (127, None), "G": (127, None)}),
           ("int4 g64 on IH+HH only, rest int8", (127, None), {"IH": (7, 64), "HH": (7, 64)}),
           ("int4 g32 on IH+HH only, rest int8", (127, None), {"IH": (7, 32), "HH": (7, 32)}),
           ("int4 g64 on HH only, rest int8", (127, None), {"HH": (7, 64)})]
H = list(NL.heldout_groups())[: a.n]
cls = np.load(NEXT / "folds" / "valid_unit_class.npy")[H]
reader = NL.SeqReader()
res = {}
ref_mom = None
for name, default, over in CONFIGS:
    m = copy.deepcopy(base)
    qmax = default
    if default is not None:
        with torch.no_grad():
            for n, p in m.named_parameters():
                if n in MATS:
                    qm, gr = over.get(kind(n), default)
                    p.copy_(fake_quant(p, qm, gr))
    t0 = time.time()
    P, Y, M = NL.predict_groups(m, reader, H, batch=a.batch, device=dev)
    mom = NL.seq_moments(Y, P, M)
    if ref_mom is None:
        ref_mom = mom
    r = dict(all=float(NL.wp_from_moments(mom.sum(0))[0]), nonfine=float(NL.wp_from_moments(mom[cls != 0].sum(0))[0]),
             coarse=float(NL.wp_from_moments(mom[cls == 3].sum(0))[0]), fine=float(NL.wp_from_moments(mom[cls == 0].sum(0))[0]),
             seconds=round(time.time() - t0, 1))
    if qmax is not None:
        b = NL.paired_bootstrap(mom, ref_mom, 1000)
        r["d_all"], r["ci_all"], r["d_nonfine"] = b["delta"], b["ci95"], float(
            NL.wp_from_moments(mom[cls != 0].sum(0))[0] - NL.wp_from_moments(ref_mom[cls != 0].sum(0))[0])
    res[name] = r
    print(f"{name:24s} all {r['all']:.5f}  non-fine {r['nonfine']:.5f}  coarse {r['coarse']:.5f}  fine {r['fine']:.5f}"
          + (f"  d_all {r['d_all']:+.5f} CI[{r['ci_all'][0]:+.4f},{r['ci_all'][1]:+.4f}]  d_nonfine {r['d_nonfine']:+.5f}" if qmax else "")
          + f"  ({r['seconds']}s)", flush=True)
    del m
    torch.cuda.empty_cache()
json.dump(dict(ckpt=a.ckpt, n=len(H), mats=MATS, results=res), open(NEXT / a.out, "w"), indent=1)
print("INT4_PROBE_DONE")
