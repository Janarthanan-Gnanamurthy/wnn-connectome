"""Inference only: predictions of a checkpoint for all 1,873 valid sequences x 20,000 steps (row-group order),
raw direct head (no alpha/beta, no clip), float32 -> cache/<name>.npy (memmap, ~300 MB). Used as the gate base.

  python make_base_cache.py --ckpt epoch5 --name epoch5            # LB-best weights (0.65662)
  python make_base_cache.py --ckpt runs/<run>/checkpoints/epoch006.pt --name ft_final_e6
Refuses to overwrite an existing cache file.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
from ft_valid import ALIASES  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--weights", default="auto", choices=["auto", "ema", "raw"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--groups", default="all", help="all | H | first:N")
    a = ap.parse_args()
    NL.seed_everything(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, meta = NL.load_checkpoint(Path(ALIASES.get(a.ckpt, a.ckpt)), weights=a.weights, device=dev)
    out = NL.assert_safe_output(NL.LOCAL_CACHE / f"{a.name}.npy")
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.groups == "all":
        groups = list(range(NL.N_VALID))
    elif a.groups == "H":
        groups = NL.heldout_groups()
    else:
        groups = list(range(int(a.groups.split(":")[1])))
    mm = np.lib.format.open_memmap(out, mode="w+", dtype=np.float32, shape=(NL.N_VALID, NL.SEQ_LEN, 2))
    reader = NL.SeqReader()
    t0 = time.time()
    for b0 in range(0, len(groups), a.batch):
        gs = groups[b0:b0 + a.batch]
        P, _, _ = NL.predict_groups(model, reader, gs, batch=a.batch, device=dev, want_targets=False)
        mm[gs] = P
        print(f"{b0 + len(gs)}/{len(groups)} {time.time() - t0:.0f}s", flush=True)
    mm.flush()
    (out.with_suffix(".json")).write_text(__import__("json").dumps(dict(meta=meta, groups=a.groups, seconds=time.time() - t0)))
    print("wrote", out, f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
