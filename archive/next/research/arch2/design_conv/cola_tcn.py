"""CoLA-TCN (design_conv) -- SKETCH for a pilot. Nothing here trains, steps an optimizer or saves weights.

Two convolutional pieces around the unchanged highway GRU student (nextlib.ResConnectomeAuxiliaryGRU):

  (A) CoTeacher  [training only, dropped at export]
      teacher m_t = head_T( sg(z_t) + Up( FutureReader([x, dx, valid] rows t+1 .. t+K) ) ),  K = 25
      z_t = the student's out_norm output (stop-gradient, so the trunk is trained ONLY by the student loss).
      FutureReader = Conv1x1 225->64 -> 5 gated residual convs (k=2, dilations 1,2,4,8,9, anti-causal,
      WaveNet res+skip) -> GELU(skip sum) -> Up: Linear 64->128 (zero-init).  1 + sum(d) = 25 rows exactly.
      student target  y~ = a*clip(y) + (1-a)*clip(sg(m)),  a ramps 1 -> 0.5 over epoch 1;
      weights stay on the hard y (|clip y| + 0.1); jump/delta aux heads stay on hard y.
      teacher loss = trainy level + 0.15*corr on hard y (no aux heads); grads reach reader + head_T only.

  (B) CausalTCNBranch  [deployed variant "GRU+TCN-skip", stage-2 diversity member]
      LN'd stream features (336) -> Linear 336->64 -> 8 gated residual causal convs (k=2, d=1..128, RF 256)
      -> GELU(skip sum) -> LayerNorm(64) -> concatenated with z_t into the head (192->64->2).
      Streaming == ring buffers (feas_infer blocks.c step_tcn). Training: chunk 0 uses per-layer zero
      left-padding (== zero rings at sequence start); later chunks recompute a P = 255-row prefix ('valid' convs).

Run `python cola_tcn.py` for the CPU self-test (tiny random tensors; causality, chunk equivalence, loss identity).
"""
from __future__ import annotations

import copy
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NEXT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
if NEXT not in sys.path:
    sys.path.insert(0, NEXT)


# ------------------------------------------------------------------------------------------- conv layers
class GatedResConv(nn.Module):
    """WaveNet layer, kernel 2, 'valid' mode. Conv1d(valid) computes out[i] = W0 x[i] + W1 x[i+d].
    anti=True : row i reads rows i, i+d   (residual base x[i])      -> look-ahead reader
    anti=False: row i+d reads rows i, i+d (residual base x[i+d])    -> causal branch"""

    def __init__(self, C: int, d: int, anti: bool):
        super().__init__()
        self.d, self.anti = d, anti
        self.conv = nn.Conv1d(C, 2 * C, kernel_size=2, dilation=d)
        self.out = nn.Conv1d(C, 2 * C, kernel_size=1)

    def forward(self, x, pad: bool = False):
        if pad:  # causal zero history (== zero ring buffer at sequence start)
            assert not self.anti
            x = F.pad(x, (self.d, 0))
        a, b = self.conv(x).chunk(2, dim=1)
        r, s = self.out(torch.tanh(a) * torch.sigmoid(b)).chunk(2, dim=1)
        L = x.shape[-1] - self.d
        base = x[..., :L] if self.anti else x[..., self.d:]
        return base + r, s


class FutureReader(nn.Module):
    """U (B, T+K-1, in_dim) = rows c0+1 .. c1+K-1 (zero rows + valid=0 past the sequence end)
    -> (B, T, out_dim) for rows c0 .. c1-1; row t sees exactly rows t+1 .. t+K."""

    def __init__(self, in_dim: int = 225, C: int = 64, dilations=(1, 2, 4, 8, 9), out_dim: int = 128):
        super().__init__()
        self.K = 1 + sum(dilations)
        self.inp = nn.Conv1d(in_dim, C, kernel_size=1)
        self.layers = nn.ModuleList([GatedResConv(C, d, anti=True) for d in dilations])
        self.up = nn.Linear(C, out_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, U):
        x = self.inp(U.transpose(1, 2))
        T = x.shape[-1] - (self.K - 1)
        skip = 0.0
        for lyr in self.layers:
            x, s = lyr(x)
            skip = skip + s[..., :T]
        return self.up(F.gelu(skip).transpose(1, 2))


class CoTeacher(nn.Module):
    def __init__(self, hidden: int = 128, head_dim: int = 64, C: int = 64, dilations=(1, 2, 4, 8, 9), in_dim: int = 224):
        super().__init__()
        self.in_dim = in_dim
        self.reader = FutureReader(in_dim + 1, C, dilations, hidden)
        self.K = self.reader.K
        self.head = nn.Sequential(nn.Linear(hidden, head_dim), nn.GELU(), nn.Linear(head_dim, 2))

    def window(self, feats, c0: int, c1: int):
        """[x, dx, valid] for rows c0+1 .. c1+K-1 of the full-sequence stream features (B, N, 336)."""
        B, N, _ = feats.shape
        hi = min(c1 + self.K - 1, N)
        U = feats[:, c0 + 1: hi, : self.in_dim]
        U = torch.cat([U, torch.ones_like(U[..., :1])], dim=-1)
        need = (c1 - c0) + self.K - 1 - U.shape[1]
        if need > 0:
            U = F.pad(U, (0, 0, 0, need))       # zero rows, valid channel 0
        return U

    def forward(self, z, feats, c0: int, c1: int):
        return self.head(z.detach() + self.reader(self.window(feats, c0, c1)))


class CausalTCNBranch(nn.Module):
    def __init__(self, in_dim: int = 336, C: int = 64, L: int = 8):
        super().__init__()
        self.dil = [2 ** l for l in range(L)]
        self.P = sum(self.dil)                  # 255 prefix rows; RF = P + 1 = 256
        self.inp = nn.Linear(in_dim, C)
        self.layers = nn.ModuleList([GatedResConv(C, d, anti=False) for d in self.dil])
        self.norm = nn.LayerNorm(C)

    def forward(self, xn, pad: bool):
        """xn: per-row-normalised features. pad=True: xn = rows 0..c1-1 (sequence start), output all of them.
        pad=False: xn = rows c0-P .. c1-1, output rows c0 .. c1-1."""
        x = self.inp(xn).transpose(1, 2)
        T = x.shape[-1] if pad else x.shape[-1] - self.P
        skip = 0.0
        for lyr in self.layers:
            x, s = lyr(x, pad=pad)
            skip = skip + s[..., -T:]
        return self.norm(F.gelu(skip).transpose(1, 2))


# ------------------------------------------------------------------------------------------- student glue
def student_forward(model, feats_chunk, hs):
    """== model.forward_seq, but also returns z (out_norm output) for the co-teacher."""
    z, nhs = model.backbone(feats_chunk, hs)
    y = model.head_direct(z)
    p = model.head_p(z)
    d = model.head_delta(z) if model.training else None
    return y, p, d, nhs, z


def alpha_at(step: int, steps_per_epoch: int, a_final: float = 0.5) -> float:
    return 1.0 - (1.0 - a_final) * min(1.0, step / max(1, steps_per_epoch))


def compute_loss_soft(pred, p_logits, delta, y_hard, y_tgt, s, cfg, aux_mask=None):
    """nextlib.compute_loss with the regression target y_tgt but weights / aux targets from y_hard.
    y_tgt == y_hard reproduces compute_loss exactly (self-test)."""
    import nextlib as NL
    eps = cfg.eps
    yh = y_hard.clamp(-2.0, 2.0)
    yt = y_tgt.clamp(-2.0, 2.0)
    m = s.unsqueeze(-1).to(pred.dtype)
    err = (pred - yt).square()
    w = (yh.abs() + cfg.w_floor) * m
    den = w.sum(dim=(0, 1)).clamp_min(eps)
    level = 0.5 * ((w[..., 0] * err[..., 0]).sum() / den[0] + (w[..., 1] * err[..., 1]).sum() / den[1])
    cl = []
    wc = yh.abs() * m
    for j in range(2):
        wj = wc[..., j]
        W = wj.sum().clamp_min(eps)
        a = yt[..., j] - (wj * yt[..., j]).sum() / W
        b = pred[..., j] - (wj * pred[..., j]).sum() / W
        cl.append(1.0 - (wj * a * b).sum() / (torch.sqrt((wj * b * b).sum() * (wj * a * a).sum() + eps) + eps))
    corr = 0.5 * (cl[0] + cl[1])
    aux_cfg = copy.copy(cfg)
    aux_cfg.lambda_corr = 0.0
    _, parts = NL.compute_loss(pred, p_logits, delta, y_hard, s, aux_cfg, None, aux_mask)  # jump/delta on hard y
    total = level + cfg.lambda_corr * corr + cfg.lambda_jump * parts["jump"] + cfg.lambda_delta * parts["delta"]
    return total, dict(level=level, corr=corr, jump=parts["jump"], delta=parts["delta"])


def teacher_loss(m, y_hard, s, cfg):
    import nextlib as NL
    c = copy.copy(cfg)
    c.lambda_jump = c.lambda_delta = 0.0
    return NL.compute_loss(m, None, None, y_hard, s, c)[0]


def cola_chunk_loss(model, teacher, feats, Y, s, aux_mask, c0, c1, hs, alpha, cfg):
    """One TBPTT chunk of the pilot arm. Replace the forward/loss lines of trainloop.fit with this; the
    optimizer must hold model + teacher parameters (teacher lr 1e-3 suggested). Returns loss, parts, nhs."""
    sl = slice(c0, c1)
    y, p_log, dlt, nhs, z = student_forward(model, feats[:, sl], hs)
    m = teacher(z, feats, c0, c1)
    lt = teacher_loss(m, Y[:, sl], s[:, sl], cfg)
    y_soft = alpha * Y[:, sl].clamp(-2, 2) + (1.0 - alpha) * m.detach().float().clamp(-2, 2)
    ls, parts = compute_loss_soft(y, p_log, dlt, Y[:, sl], y_soft, s[:, sl], cfg, aux_mask[:, sl])
    parts["teacher"] = lt
    return ls + lt, parts, nhs


# ------------------------------------------------------------------------------------------- MAC counts
def macs():
    H, C, hd = 128, 64, 64
    reader = 225 * C + 5 * (2 * C * 2 * C + C * 2 * C) + C * H
    t_head = H * hd + hd * 2
    branch = 336 * C + 8 * (2 * C * 2 * C + C * 2 * C)
    head_extra = C * hd
    return dict(reader_plus_teacher_head=reader + t_head, tcn_branch=branch + head_extra)


# ------------------------------------------------------------------------------------------- self-test
def _selftest():
    torch.manual_seed(0)
    torch.set_num_threads(2)
    import nextlib as NL
    B, N = 2, 700
    model = NL.ResConnectomeAuxiliaryGRU(dropout=0.0).eval()
    teacher = CoTeacher().eval()
    nn.init.normal_(teacher.reader.up.weight, std=0.1)       # un-zero so the perturbation test can see the reader
    feats = torch.randn(B, N, 336)
    c0, c1 = 300, 500
    hs = model.zero_hidden(B, "cpu")
    with torch.no_grad():
        # 1) the student is unchanged by the co-teacher; 2) the teacher window is exactly rows t+1..t+25
        y0, _, _, _, z = student_forward(model, feats[:, c0:c1], hs)
        ref, *_ = model.forward_seq(feats[:, c0:c1], hs)
        assert torch.equal(y0, ref)
        m0 = teacher(z, feats, c0, c1)
        t = 400
        res = {}
        for off in (0, 1, 25, 26):
            f2 = feats.clone()
            f2[:, t + off, :224] += 1.0
            res[off] = (teacher(z, f2, c0, c1)[:, t - c0] - m0[:, t - c0]).abs().max().item()
        assert res[0] == 0 and res[26] == 0 and res[1] > 0 and res[25] > 0, res
        # 3) sequence end: the last chunk pads with valid=0 rows
        mE = teacher(model.backbone(feats[:, 600:700], hs)[0], feats, 600, 700)
        assert mE.shape == (B, 100, 2)
        # 4) causal TCN branch: chunked (pad chunk 0, prefix chunk 1) == full sequence; RF = 256
        br = CausalTCNBranch().eval()
        xn = torch.randn(B, N, 336)
        full = br(xn, pad=True)
        ch0 = br(xn[:, :300], pad=True)
        ch1 = br(xn[:, 300 - br.P: 600], pad=False)
        assert (ch0 - full[:, :300]).abs().max() < 1e-5 and (ch1 - full[:, 300:600]).abs().max() < 1e-5
        r = {}
        for lag in (0, 255, 256):
            x2 = xn.clone()
            x2[:, 500 - lag] += 1.0
            r[lag] = (br(x2, pad=True)[:, 500] - full[:, 500]).abs().max().item()
        x3 = xn.clone()
        x3[:, 501] += 1.0
        assert (br(x3, pad=True)[:, :501] - full[:, :501]).abs().max() == 0
        assert r[0] > 0 and r[255] > 0 and r[256] == 0, r
        # 5) loss identity: y_tgt == y_hard reproduces trainy's compute_loss
        cfg = NL.LossCfg()
        Y = torch.randn(B, 200, 2)
        sm = torch.ones(B, 200)
        pred = torch.randn(B, 200, 2)
        pl = torch.randn(B, 200, 2)
        dl = torch.randn(B, 200, 2)
        a, _ = NL.compute_loss(pred, pl, dl, Y, sm, cfg)
        b, _ = compute_loss_soft(pred, pl, dl, Y, Y, sm, cfg)
        assert abs(a.item() - b.item()) < 1e-6, (a.item(), b.item())
    np_ = lambda mod: sum(p.numel() for p in mod.parameters())
    print("teacher window test |dm| at offsets", {k: f"{v:.2e}" for k, v in res.items()})
    print("TCN branch RF test |ds| at lags", {k: f"{v:.2e}" for k, v in r.items()})
    print("params: student", np_(model), "co-teacher", np_(teacher), "tcn branch", np_(br))
    print("MACs/row", macs())
    print("SELFTEST OK")


if __name__ == "__main__":
    _selftest()
