"""Instrument-swap helpers (recipe v2, research/clean_v2_20261111/DESIGN.md).

swap_X(X, a6)      : columns 0-51 (i0 book + trades) <-> 52-103 (i1), col 110 (a6) replaced by the rebuilt a6.
rebuild_a6(X, base): a6 for the instrument whose block starts at `base` (52 = i1), from the checkpoint-1 models
                     (runs/iswap_g0_20261111/marker_rule.lgb + a6_reg.lgb): predicted markers -> -5.19934, other rows
                     = regression on rows since the predicted marker and shared a-feature differences.
SwapReader         : NL.SeqReader whose train sequences come back swapped, with a6 from the precomputed cache
                     cache/iswap_a6_train.npy (iswap_build_a6.py). Y / S are the real-i0 ones (not used for train labels).
"""
import sys
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
from iswap_g0b_marker import MK, a6_feats, marker_feats  # noqa: E402

G0 = NEXT / "runs" / "iswap_g0_20261111"
A6_CACHE = NEXT / "cache" / "iswap_a6_train.npy"
_models = {}


def models(threads=1):
    if "bst" not in _models:
        import lightgbm as lgb
        _models["bst"] = lgb.Booster(model_file=str(G0 / "marker_rule.lgb"))
        _models["reg"] = lgb.Booster(model_file=str(G0 / "a6_reg.lgb"))
    return _models["bst"], _models["reg"]


def rebuild_a6(X, base=52, threads=1):
    """-> (a6 float32 [T], predicted marker bool [T]) for the instrument block at `base`."""
    bst, reg = models()
    T = len(X)
    ch, F = marker_feats(X, base)
    mk = np.zeros(T, bool)
    if len(ch):
        mk[ch[bst.predict(F, num_threads=threads) > 0.5]] = True
    mk_feat = mk.copy()
    mk_feat[0] = True                     # rows before the first marker: count from row 0
    Fa, _ = a6_feats(X, mk_feat)
    a6 = reg.predict(Fa, num_threads=threads).astype(np.float32)
    a6[mk] = MK
    return a6, mk


def swap_X(X, a6):
    Xs = X.copy()
    Xs[:, 0:52] = X[:, 52:104]
    Xs[:, 52:104] = X[:, 0:52]
    Xs[:, 110] = a6
    return Xs


class SwapReader(NL.SeqReader):
    """train sequences come back instrument-swapped (a6 from the precomputed cache); valid is never swapped."""

    def __init__(self, a6_path=A6_CACHE):
        super().__init__()
        self.a6 = np.load(a6_path, mmap_mode="r")

    def read(self, kind, g, targets=True):
        X, Y, S = super().read(kind, g, targets)
        if kind != "train":
            raise ValueError("SwapReader is for train sequences only")
        a6 = np.asarray(self.a6[int(g)], np.float32)
        if not np.isfinite(a6).all():
            raise ValueError(f"no rebuilt a6 for train group {g}")
        return swap_X(X, a6), Y, S
