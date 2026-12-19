"""Does carrying the model's state across time-chained sequences help? (top-10 hunt, 2026-11-08; inference only)
For every H sequence b with a known predecessor a (folds_K5_chain2026 links: a's last row -> b's first row), run the
LB-best model (ftDBT_L3H320_H epoch 2, EMA weights) on concat(X_a, X_b) as ONE 40,000-row sequence (GRU state and the
stream EMA features carry over the junction), and compare b's predictions with the normal reset run on b alone.
Reports WP on those b sequences (all rows, early rows 99-4000, later rows) for both, and the paired gain."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

R = NEXT / "runs"
links = json.loads((NEXT / "folds" / "folds_K5_chain2026.json").read_text())["links"]
H = list(NL.heldout_groups()); Hs = set(H)
pairs = [(a, b) for a, b in links if b in Hs]
print(f"{len(links)} chain links in valid; {len(pairs)} H sequences have a predecessor")
ck = sorted(R.glob("ftDBT_L3H320_H_2*"))[-1] / "checkpoints" / "epoch002.pt"
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, _, _ = NL.load_checkpoint(ck, weights="ema", device=dev)
model.eval()
reader = NL.SeqReader()
SEQ = NL.SEQ_LEN
Yb, Mb, Pr, Pc = [], [], [], []
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def run(X):
    """X (B,T,112) float32 -> predictions (B,T,2), exactly as predict_groups (exact EMA features, chunked state)."""
    with torch.no_grad():
        E = NL.ema_exact_np(X)
        feats = NL.model_inputs(torch.from_numpy(X).to(dev), model.input_variant, exact_ema=E)
        hs = model.zero_hidden(X.shape[0], dev); outs = []
        for s in range(0, X.shape[1], 1000):
            y, _, _, hs = model.forward_seq(feats[:, s:s + 1000], hs)
            outs.append(y.float().cpu().numpy())
    return np.concatenate(outs, 1)


B = 8
for i in range(0, len(pairs), B):
    chunk = pairs[i:i + B]
    Xa = np.stack([np.asarray(reader.read("valid", a, targets=False)[0], np.float32) for a, _ in chunk])
    rb = [reader.read("valid", b) for _, b in chunk]
    Xb = np.stack([np.asarray(r[0], np.float32) for r in rb])
    Pr.append(run(Xb))                                            # reset (normal)
    Pc.append(run(np.concatenate([Xa, Xb], 1))[:, SEQ:])          # carried over from the predecessor
    for _, b in chunk:
        Yb.append(np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[b], np.float32))
        Mb.append(np.asarray(np.load(NL.ERR_CACHE / "mask.npy", mmap_mode="r")[b]).astype(bool))
    print(f"   {min(i + B, len(pairs))}/{len(pairs)} pairs", flush=True)
Y, M, Pr, Pc = np.stack(Yb), np.stack(Mb), np.concatenate(Pr), np.concatenate(Pc)


def wp(P, a=0, b=SEQ, idx=None):
    m = M.copy(); m[:, :a] = False; m[:, b:] = False
    mo = NL.seq_moments(Y, P, m)
    return NL.wp_from_moments((mo if idx is None else mo[idx]).sum(0))[0], mo


print(f"\n{'rows of the successor':24s} {'reset (normal)':>14s} {'carried over':>13s} {'gain':>8s}")
for a, b in ((NL.WARMUP, SEQ), (NL.WARMUP, 500), (500, 2000), (2000, 4000), (4000, SEQ)):
    r, mr = wp(Pr, a, b); c, mc = wp(Pc, a, b)
    print(f"{f'{a}-{b}':24s} {r:14.4f} {c:13.4f} {c - r:+8.4f}")
_, mr = wp(Pr); _, mc = wp(Pc)
g = np.array([NL.wp_from_moments(mc[i:i + 1].sum(0))[0] - NL.wp_from_moments(mr[i:i + 1].sum(0))[0] for i in range(len(pairs))])
print(f"\nper-sequence WP change (all rows): mean {np.nanmean(g):+.4f}, median {np.nanmedian(g):+.4f}, improved {100 * np.mean(g > 0):.0f}% of {len(g)}")
print(f"max |pred change| on rows 99-500: {np.abs(Pc[:, NL.WARMUP:500] - Pr[:, NL.WARMUP:500]).max():.3f}; rows 4000+: {np.abs(Pc[:, 4000:] - Pr[:, 4000:]).max():.3f}")
