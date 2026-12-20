"""Checkpoint 2 of the instrument-swap recipe: run the LB-best's label teachers on instrument-swapped train sequences.
Same teachers and weights as labels/trainBig2 (causal mean of D256L3 + D256L4, EMA) and labels/trainLA_LAe2e
(look-ahead LAe2e K=25, raw), in ONE pass, through iswap_lib.SwapReader (needs cache/iswap_a6_train.npy).
Writes labels/trainSWAP_causal_mean.npy + labels/trainSWAP_la.npy (+ done / manifest / log).
usage: python write_labels_swap.py [--groups all|first:N] [--resume] [--batch 32]"""
import argparse
import datetime as _dt
import sys
from pathlib import Path

import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import iswap_lib as IL  # noqa: E402
import nextlib as NL  # noqa: E402
import write_labels as WL  # noqa: E402

CAUSAL = ["runs/D256L3_s42_20261027_200905/checkpoints/epoch007.pt",
          "runs/D256L4_s42_20261107_212944/checkpoints/epoch007.pt"]
LA = "runs/LAe2e_s44_20261027_000640/checkpoints/epoch005.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", default="all")
    ap.add_argument("--tag", default="trainSWAP")
    ap.add_argument("--out-dir", default=str(NEXT / "labels"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    out_dir = NL.assert_safe_output(Path(a.out_dir))
    logf = open(out_dir / f"{a.tag}_log.txt", "a", encoding="utf-8")

    def log(*m):
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] " + " ".join(str(x) for x in m)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    dev = torch.device("cuda")
    log(f"write_labels_swap {' '.join(sys.argv)}  (instrument-swapped train, a6 cache {IL.A6_CACHE})")
    causal = []
    for p in CAUSAL:
        t = WL.CausalTeacher(NEXT / p, weights="ema", device=dev)
        log(f"causal teacher {p} weights {t.weights} md5 {t.meta['md5']}")
        causal.append(t)
    la = WL.LookAheadTeacher(NEXT / LA, None, weights="raw", device=dev)
    log(f"look-ahead teacher {LA} ({la.weights}) teacher md5 {la.tmeta.get('md5')} K {la.teacher.K}")
    groups = WL.parse_groups(a.groups, "train")
    try:
        WL.write_labels("train", groups, causal, la, out_dir, a.tag, a.batch, 1000, a.resume,
                        reader=IL.SwapReader(), log=log, argv=sys.argv)
    finally:
        logf.close()


if __name__ == "__main__":
    main()
