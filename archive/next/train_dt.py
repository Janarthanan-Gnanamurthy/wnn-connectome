"""Deep-transition GRU: train_distill.py with NL.ResConnectomeAuxiliaryGRU replaced by a subclass that runs the
unchanged highway blocks DT_DEPTH times per row (micro-step k input = u + step_emb[k-1], step_emb zero-initialised;
the hidden state is carried through every micro-step) and feeds only the last micro-step to the heads. Depth sits on
the h_{t-1} -> h_t path (two nonlinear updates per row), not bottom-up like a deeper stack. Weights are tied across
micro-steps, so the parameter count is the base model's + (DT_DEPTH-1)*hidden.

usage: python train_dt.py [train_distill.py args...]      env DT_DEPTH (default 2; 1 == the base model exactly)
nextlib.py and train_distill.py are not modified; checkpoints carry arch['transition_depth'] and load only through
this module (DeepTransitionGRU(**arch)). No C-engine path yet: inference would run the block loop DT_DEPTH times/row.
"""
import os
import runpy
import sys
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402

DEPTH = int(os.environ.get("DT_DEPTH", 2))
_Base = NL.ResConnectomeAuxiliaryGRU


class DeepTransitionGRU(_Base):
    def __init__(self, *args, transition_depth: int = DEPTH, **kw):
        super().__init__(*args, **kw)
        assert transition_depth >= 1, transition_depth
        self.transition_depth = transition_depth
        self.step_emb = nn.Parameter(torch.zeros(max(transition_depth - 1, 1), self.hidden_dim))

    def arch(self) -> dict:
        d = super().arch()
        d["transition_depth"] = self.transition_depth
        return d

    def backbone(self, feats, hs):
        u = self.input_proj(self.in_norm(self.prep(feats)))
        k = self.transition_depth
        if k == 1:
            x = u
        else:
            B, T, H = u.shape
            x = torch.stack([u] + [u + self.step_emb[i] for i in range(k - 1)], 2).reshape(B, T * k, H)
        nhs = []
        for blk, h in zip(self.blocks, hs):
            x, nh = blk(x, h)
            nhs.append(nh)
        return self.out_norm(x[:, k - 1::k]), nhs


if __name__ == "__main__":
    NL.ResConnectomeAuxiliaryGRU = DeepTransitionGRU
    print(f"[train_dt] transition_depth={DEPTH}", flush=True)
    sys.argv = [str(HERE / "train_distill.py")] + sys.argv[1:]
    runpy.run_path(str(HERE / "train_distill.py"), run_name="__main__")
