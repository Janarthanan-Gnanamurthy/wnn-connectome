"""final_round: CPU INFERENCE ONLY (no training). Weight soup of two existing fine-tune checkpoints from the same pretrain:
ftCTRL6 e2 (u=0.1) and ftU1 e2 (u=1.0). Predict a few H sequences and save. Usage: soup_cpu.py START COUNT [mode]"""
import sys, time, random, os
sys.dont_write_bytecode = True
from pathlib import Path
import numpy as np, torch
NEXT = Path("D:/wnn_connectome_starterpack/next"); sys.path.insert(0, str(NEXT))
import nextlib as NL
OUT = Path(__file__).resolve().parent
start, count = int(sys.argv[1]), int(sys.argv[2]); mode = sys.argv[3] if len(sys.argv) > 3 else "soup"
torch.set_num_threads(4)
H = sorted(random.Random(42).sample(range(1873), 256))
pos = list(range(256))[start:start + count]
groups = [H[p] for p in pos]
A = NEXT / "runs/ftCTRL6_L3H320_H_20261110_024646/checkpoints/epoch002.pt"
B = NEXT / "runs/ftU1_L3H320_H_20261110_021203/checkpoints/epoch002.pt"
t0 = time.time()
ma, _, meta_a = NL.load_checkpoint(A, weights="ema", device="cpu")
mb, _, meta_b = NL.load_checkpoint(B, weights="ema", device="cpu")
print("weights", meta_a["weights_used"], meta_b["weights_used"], "arch", meta_a["arch"])
sa, sb = ma.state_dict(), mb.state_dict()
if mode == "soup":
    w = 0.5
    sd = {k: ((1 - w) * sa[k].float() + w * sb[k].float()) if sa[k].is_floating_point() else sa[k] for k in sa}
    d2 = sum(float(((sa[k].float() - sb[k].float()) ** 2).sum()) for k in sa if sa[k].is_floating_point())
    n2 = sum(float((sa[k].float() ** 2).sum()) for k in sa if sa[k].is_floating_point())
    print("relative weight distance |a-b|/|a| = %.5f" % (d2 ** 0.5 / n2 ** 0.5))
    ma.load_state_dict(sd)
model = ma if mode in ("soup", "a") else mb
reader = NL.SeqReader()
P, Y, M = NL.predict_groups(model, reader, groups, batch=4, device="cpu")
np.savez_compressed(OUT / f"soupcpu_{mode}_{start}_{count}.npz", P=P.astype(np.float32), pos=np.array(pos), groups=np.array(groups))
print("done", mode, pos, "sec %.0f" % (time.time() - t0))
