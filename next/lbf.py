"""Lattice belief head ("LBF", hold-accumulator variant) for the highway-ResGRU backbone.

Targets are integer ticks x a per-sequence unit (NL.UNITS) and the a6 sentinel (a6 == -5.19934) marks exactly the rows
where t0 or t1 changes (verified on all 1873 valid sequences: 0 mismatches). Per target the head keeps unnormalised
log-beliefs ell over a joint (unit class, tick level) lattice of S = 72 states and runs, row by row,

    ell_t = a_t * ell_{t-1} + e_t          a_t = sigmoid(z_hold)  on rows without the marker (target held)
                                           a_t = sigmoid(z_mark)  on marker rows (target may have changed)
    b_t   = softmax(ell_t)                 belief over states
    f_t   = sum_s b_t(s)|v_s| v_s / sum_s b_t(s)|v_s|      |y|-tilted mean = the weighted-Pearson-optimal point

with e_t (S evidence logits), z_hold, z_mark from a small MLP on [h_t, marker_t]. mode 'cls' forces a_t = 0 (a per-row
lattice classifier with the same readout). The recurrence is linear in ell, so training uses a chunked parallel scan
(block-lower-triangular decay matrices, as in SSD/Mamba-2); inference is O(S) per row and target.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL

MARKER_VALUE = -5.19934
MARKER_TOL = 1e-3
A6_COL = NL.FEATURE_COLUMNS.index("a6")
KMAX = (16, 9, 5, 4)                       # per unit class: smallest K with K*u >= 2 (values beyond clip to +-2)


def _tables():
    unit, kk, val, start = [], [], [], []
    for c, (u, K) in enumerate(zip(NL.UNITS, KMAX)):
        start.append(len(unit))
        for k in range(-K, K + 1):
            unit.append(c)
            kk.append(k)
            val.append(float(np.clip(k * u, -2.0, 2.0)))
    return np.array(unit), np.array(kk), np.array(val, np.float32), np.array(start)


STATE_UNIT, STATE_K, STATE_V, BLOCK_START = _tables()
S = len(STATE_V)                           # 72


def marker_from_raw(X: torch.Tensor) -> torch.Tensor:
    """X (B,T,112) raw features -> (B,T) float marker (1 where a target changed)."""
    return ((X[..., A6_COL] - MARKER_VALUE).abs() < MARKER_TOL).float()


def chunk_stream_feats(X: torch.Tensor, E: torch.Tensor, s: int, e: int) -> torch.Tensor:
    """Rows s..e-1 of NL.stream_from_ema(X, E) = [x, dx, x - ema] without materialising the full (B,T,336) tensor."""
    Xc = X[:, s:e]
    prev = X[:, s - 1:e - 1] if s > 0 else torch.cat([X[:, :1], X[:, :e - 1]], 1)
    return torch.cat([Xc, Xc - prev, Xc - E[:, s:e]], -1)


def linear_scan(e: torch.Tensor, la: torch.Tensor, ell0: torch.Tensor, L: int = 50) -> Tuple[torch.Tensor, torch.Tensor]:
    """ell_t = exp(la_t) * ell_{t-1} + e_t.  e (B,T,C,S), la (B,T,C) <= 0 (log decay), ell0 (B,C,S).
    Returns ell (B,T,C,S) and ell_T (B,C,S). Chunked: exact lower-triangular decay inside blocks of L rows,
    sequential carry across the T/L blocks. All weights exp(G_t - G_tau) are <= 1 (stable)."""
    B, T, C, Sd = e.shape
    nb = (T + L - 1) // L
    pad = nb * L - T
    if pad:
        e = F.pad(e, (0, 0, 0, 0, 0, pad))
        la = F.pad(la, (0, 0, 0, pad))
    eb = e.reshape(B, nb, L, C, Sd)
    G = torch.cumsum(la.reshape(B, nb, L, C), dim=2)                          # (B,nb,L,C)
    D = G[:, :, :, None, :] - G[:, :, None, :, :]                              # (B,nb,t,tau,C)
    tri = torch.ones(L, L, dtype=torch.bool, device=e.device).tril()
    W = torch.where(tri[None, None, :, :, None], D, torch.full_like(D, -float("inf"))).exp()
    intra = torch.einsum("bntuc,bnucs->bntcs", W, eb)                          # (B,nb,L,C,S)
    decay = G.exp()                                                            # (B,nb,L,C): prod of a up to t
    carry = ell0
    outs = []
    for n in range(nb):
        o = intra[:, n] + decay[:, n, :, :, None] * carry[:, None]
        outs.append(o)
        carry = o[:, -1]
    ell = torch.stack(outs, 1).reshape(B, nb * L, C, Sd)[:, :T]
    return ell, ell[:, -1]


def linear_scan_ref(e, la, ell0):
    """Sequential reference of linear_scan (tests only)."""
    ell = ell0
    out = []
    for t in range(e.shape[1]):
        ell = la[:, t, :, None].exp() * ell + e[:, t]
        out.append(ell)
    return torch.stack(out, 1), ell


class LatticeHead(nn.Module):
    def __init__(self, in_dim: int = 128, mid: int = 128, mode: str = "hold", n_targets: int = 2,
                 a_hold0: float = 0.5, a_mark0: float = 0.1, dropout: float = 0.0):
        super().__init__()
        assert mode in ("hold", "cls")
        self.mode, self.C, self.in_dim, self.mid = mode, n_targets, in_dim, mid
        self.net = nn.Sequential(nn.Linear(in_dim + 1, mid), nn.GELU(),
                                 nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                 nn.Linear(mid, n_targets * (S + 2)))
        last = self.net[-1]
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)
        with torch.no_grad():
            b = last.bias.view(n_targets, S + 2)
            b[:, S] = math.log(a_hold0 / (1 - a_hold0))
            b[:, S + 1] = math.log(a_mark0 / (1 - a_mark0))
        v = torch.from_numpy(STATE_V)
        self.register_buffer("v", v)
        self.register_buffer("absv_v", v.abs() * v)
        self.register_buffer("absv", v.abs())

    def arch(self) -> dict:
        return dict(in_dim=self.in_dim, mid=self.mid, mode=self.mode, n_targets=self.C)

    def zero_state(self, B: int, device) -> torch.Tensor:
        return torch.zeros(B, self.C, S, device=device)

    def forward(self, h: torch.Tensor, marker: torch.Tensor, ell0: torch.Tensor):
        """h (B,T,H), marker (B,T) float, ell0 (B,C,S) -> f (B,T,C), logb (B,T,C,S), ell_T (B,C,S)."""
        with torch.autocast(device_type=h.device.type, enabled=False):
            z = self.net(torch.cat([h.float(), marker[..., None]], -1))
            B, T = z.shape[:2]
            z = z.view(B, T, self.C, S + 2)
            e = z[..., :S]
            if self.mode == "cls":
                ell, ellT = e, e[:, -1]
            else:
                m = marker[..., None]
                la = m * F.logsigmoid(z[..., S + 1]) + (1.0 - m) * F.logsigmoid(z[..., S])
                ell, ellT = linear_scan(e, la, ell0)
            logb = torch.log_softmax(ell, -1)
            b = logb.exp()
            f = (b * self.absv_v).sum(-1) / ((b * self.absv).sum(-1) + 1e-6)
        return f, logb, ellT

    def decays(self, h, marker):
        z = self.net(torch.cat([h.float(), marker[..., None]], -1)).view(*h.shape[:2], self.C, S + 2)
        return torch.sigmoid(z[..., S]), torch.sigmoid(z[..., S + 1])


class LBFModel(nn.Module):
    """Backbone (NL.ResConnectomeAuxiliaryGRU; its own heads are unused) + LatticeHead."""

    def __init__(self, backbone: NL.ResConnectomeAuxiliaryGRU, mode: str = "hold", mid: int = 128,
                 head_dropout: float = 0.0):
        super().__init__()
        self.bb = backbone
        self.head = LatticeHead(backbone.hidden_dim, mid, mode, dropout=head_dropout)

    def zero_state(self, B, device):
        return self.bb.zero_hidden(B, device), self.head.zero_state(B, device)

    def forward_seq(self, feats, marker, state, frozen_backbone: bool = False):
        hs, ell = state
        if frozen_backbone:
            with torch.no_grad():
                h, nhs = self.bb.backbone(feats, hs)
        else:
            h, nhs = self.bb.backbone(feats, hs)
        f, logb, ellT = self.head(h, marker, ell)
        return f, logb, (nhs, ellT)


# ----------------------------------------------------------------------------------------------- loss
def unit_classes_from_Y(Y: np.ndarray) -> np.ndarray:
    """Y (B,T,2) -> (B,) unit class per sequence (-1 if undeterminable)."""
    return np.array([NL.unit_class_from_targets(Y[i]) for i in range(Y.shape[0])])


def lattice_targets(Y: torch.Tensor, cls: torch.Tensor, sigma: float = 0.0) -> torch.Tensor:
    """Soft target distribution over the S states. Y (B,T,C) raw targets, cls (B,) long (>=0).
    sigma > 0: Gaussian smoothing over ticks inside the true unit block (HL-Gauss); 0: one-hot."""
    units = torch.as_tensor(NL.UNITS, dtype=torch.float32, device=Y.device)
    Kmax = torch.as_tensor(KMAX, dtype=torch.float32, device=Y.device)
    u = units[cls][:, None, None]
    K = Kmax[cls][:, None, None]
    k = torch.round(Y / u).clamp(-K, K)                                        # (B,T,C)
    st_unit = torch.as_tensor(STATE_UNIT, device=Y.device)
    st_k = torch.as_tensor(STATE_K, dtype=torch.float32, device=Y.device)
    inblock = (st_unit[None, :] == cls[:, None]).float()                       # (B,S)
    d = st_k[None, None, None, :] - k[..., None]                               # (B,T,C,S)
    if sigma > 0:
        q = torch.exp(-0.5 * (d / sigma) ** 2) * inblock[:, None, None, :]
    else:
        q = (d.abs() < 0.5).float() * inblock[:, None, None, :]
    return q / q.sum(-1, keepdim=True).clamp_min(1e-12)


def lattice_ce(logb: torch.Tensor, q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum w * CE(q, b) / sum w ; logb,q (B,T,C,S), w (B,T,C)."""
    ce = -(q * logb).sum(-1)
    return (w * ce).sum() / w.sum().clamp_min(1e-6)
