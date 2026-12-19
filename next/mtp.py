"""MTP -- multi-token prediction for the highway GRU (LLM-style auxiliary heads that predict ahead).

Heads on the GRU state h_t (all new, after the base modules so the AdamW moments of the base remap cleanly):
  head_mtp_y : the TARGETS at rows t+k, k in mtp_offsets (default 8, 32, 128 rows ~ 1, 5, 20 quote changes ahead)
  head_mtp_x : the change of the 112 raw INPUTS over the next k rows, k in mtp_x_offsets (default 8, 32), in units of
               a per-feature scale measured on training sequences (mtp_x_scale buffer). Inputs, unlike targets, are
               observed at test time, so this head is the hook for test-time training later.
  head_cmp   : Arm B only ("compare"): y = head_direct(h) + head_cmp([y0, f_k, f_k - y0]) where f_k are the DETACHED
               future-target forecasts; zero-initialised, so the model starts exactly at the init checkpoint.

Training objective (fine-tune):  main loss (unchanged: |y|*s-weighted MSE + 0.15 * (1 - weighted Pearson))
  + lambda_y * sum_k a_k * MSE_k   MSE_k: (|y_{t+k}| + floor) * s_{t+k}-weighted squared error of the k-ahead
                                   forecast (metric weights of the FUTURE row), rows with t+k past the end masked
  + lambda_x * mean_k Huber_k      Huber(1) on the standardised input change, clipped to +-5, rows t >= warm-up.
Forecast heads get no gradient from the main loss in Arm B (detached), so they stay honest forecasts.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL

MON: dict = dict(log=None, every=200, n=0, acc={})


class MTPGRU(NL.ResConnectomeAuxiliaryGRU):
    is_mtp = True

    def __init__(self, *args, mtp_offsets: Sequence[int] = (8, 32, 128), mtp_x_offsets: Sequence[int] = (8, 32),
                 mtp_compare: bool = False, mtp_mid: int = 64, **kw):
        super().__init__(*args, **kw)
        self.mtp_offsets = tuple(int(k) for k in mtp_offsets)
        self.mtp_x_offsets = tuple(int(k) for k in mtp_x_offsets)
        self.mtp_compare = bool(mtp_compare)
        self.mtp_mid = int(mtp_mid)
        K, KX, Hd, D = len(self.mtp_offsets), len(self.mtp_x_offsets), self.hidden_dim, self.raw_input_dim
        assert K >= 1
        self.head_mtp_y = nn.Sequential(nn.Linear(Hd, self.mtp_mid), nn.GELU(), nn.Linear(self.mtp_mid, 2 * K))
        if KX:
            self.head_mtp_x = nn.Sequential(nn.Linear(Hd, 2 * self.mtp_mid), nn.GELU(),
                                            nn.Linear(2 * self.mtp_mid, KX * D))
        if self.mtp_compare:
            self.head_cmp = nn.Sequential(nn.Linear(2 + 4 * K, 32), nn.GELU(), nn.Linear(32, 2))
            nn.init.zeros_(self.head_cmp[-1].weight)
            nn.init.zeros_(self.head_cmp[-1].bias)
        self.register_buffer("mtp_x_scale", torch.ones(max(KX, 1), D))
        self.register_buffer("mtp_x_valid", torch.ones(max(KX, 1), D))
        # loss settings (plain attributes, set by the trainer)
        self.mtp_lambda_y, self.mtp_wy, self.mtp_lambda_x, self.mtp_floor = 0.2, None, 0.05, 0.0
        self.mtp_eval_x = False
        self._last: dict = {}

    def mtp_arch(self) -> dict:
        return dict(mtp_offsets=list(self.mtp_offsets), mtp_x_offsets=list(self.mtp_x_offsets),
                    mtp_compare=self.mtp_compare, mtp_mid=self.mtp_mid)

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        y0 = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        fy = self.head_mtp_y(h)                                   # (B, L, 2K): [k0:t0,t1, k1:t0,t1, ...]
        y = y0
        if self.mtp_compare:
            fd = fy.detach()
            y = y0 + self.head_cmp(torch.cat([y0, fd, fd - y0.repeat(1, 1, len(self.mtp_offsets))], -1))
        fx = self.head_mtp_x(h) if (self.mtp_x_offsets and (self.training or self.mtp_eval_x)) else None
        self._last = dict(fy=fy, fx=fx, y0=y0)
        return y, p, d, nhs


def from_base(model: NL.ResConnectomeAuxiliaryGRU, **mtp_kw) -> MTPGRU:
    m = MTPGRU(**model.arch(), **mtp_kw)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    new = ("head_mtp_y.", "head_mtp_x.", "head_cmp.", "mtp_x_scale", "mtp_x_valid")
    assert not unexpected and all(k.startswith(new) for k in missing), (missing, unexpected)
    return m


def fit_x_scale(model: MTPGRU, reader, groups: Sequence[int], kind: str = "valid") -> dict:
    """Per-feature RMS of x[t+k] - x[t] (rows >= warm-up) on a few training sequences -> mtp_x_scale / mtp_x_valid."""
    acc = np.zeros((len(model.mtp_x_offsets), model.raw_input_dim))
    cnt = 0
    for g in groups:
        X = np.asarray(reader.read(kind, int(g))[0], np.float64)[:, : model.raw_input_dim]
        for j, k in enumerate(model.mtp_x_offsets):
            d = X[NL.WARMUP + k:] - X[NL.WARMUP:-k]
            acc[j] += (d * d).mean(0)
        cnt += 1
    rms = np.sqrt(acc / max(cnt, 1))
    valid = (rms > 1e-6).astype(np.float32)
    with torch.no_grad():
        model.mtp_x_scale.copy_(torch.from_numpy(np.maximum(rms, 1e-6).astype(np.float32)))
        model.mtp_x_valid.copy_(torch.from_numpy(valid))
    return dict(n_seqs=cnt, valid_dims=valid.sum(1).astype(int).tolist(),
                rms_median=np.median(rms, 1).round(4).tolist())


def mtp_loss(model: MTPGRU, Y: torch.Tensor, s: torch.Tensor, X: torch.Tensor, sl: slice) -> torch.Tensor:
    """MTP terms for the chunk `sl` of the last forward call. Y (B,T,2) hard targets, s (B,T) row multiplier
    (0 on warm-up), X (B,T,112) raw inputs -- all FULL sequences, so forecasts can reach past the chunk end."""
    fy = model._last["fy"].float()
    B, L = fy.shape[:2]
    T = Y.shape[1]
    dev = Y.device
    t = torch.arange(sl.start, sl.stop, device=dev)
    K = len(model.mtp_offsets)
    wy = model.mtp_wy if model.mtp_wy is not None else [1.0 / K] * K
    cur_ok = (t >= NL.WARMUP)
    zero = torch.zeros((), device=dev)
    ly_parts = []
    for j, k in enumerate(model.mtp_offsets):
        tt = t + k
        ok = (tt < T) & cur_ok
        idx = tt.clamp(max=T - 1)
        yk = Y[:, idx].float().clamp(-2.0, 2.0)                     # (B, L, 2)
        sk = s[:, idx].float() * ok[None, :].float()
        w = (yk.abs() + model.mtp_floor) * sk.unsqueeze(-1)
        den = w.sum(dim=(0, 1)).clamp_min(1e-6)
        err = (fy[..., 2 * j:2 * j + 2] - yk).square()
        ly_parts.append(0.5 * ((w[..., 0] * err[..., 0]).sum() / den[0] + (w[..., 1] * err[..., 1]).sum() / den[1]))
    ly = sum(a * l for a, l in zip(wy, ly_parts))
    lx = zero
    fx = model._last.get("fx")
    lx_parts = []
    if model.mtp_lambda_x > 0 and fx is not None:
        D = model.raw_input_dim
        fx = fx.float().view(B, L, len(model.mtp_x_offsets), D)
        Xc = X[:, sl, :D].float()
        for j, k in enumerate(model.mtp_x_offsets):
            tt = t + k
            ok = (tt < T) & cur_ok
            idx = tt.clamp(max=T - 1)
            dx = ((X[:, idx, :D].float() - Xc) / model.mtp_x_scale[j]).clamp(-5.0, 5.0)
            m = (ok[None, :, None].float() * model.mtp_x_valid[j][None, None, :]).expand(B, L, D)
            hub = F.huber_loss(fx[:, :, j], dx, delta=1.0, reduction="none")
            lx_parts.append((m * hub).sum() / m.sum().clamp_min(1.0))      # mean over (sequence, row, feature)
        lx = sum(lx_parts) / len(lx_parts)
    total = model.mtp_lambda_y * ly + model.mtp_lambda_x * lx
    if torch.is_grad_enabled():
        _monitor(model, ly_parts, lx_parts)
    model._last = {}                    # graph tensors must not outlive the step (the eval deep-copies the model)
    return total


def _monitor(model, ly_parts, lx_parts):
    acc = MON["acc"]
    for k, v in zip(model.mtp_offsets, ly_parts):
        acc[f"y+{k}"] = acc.get(f"y+{k}", 0.0) + float(v)
    for k, v in zip(model.mtp_x_offsets, lx_parts):
        acc[f"x+{k}"] = acc.get(f"x+{k}", 0.0) + float(v)
    MON["n"] += 1
    if MON["log"] is not None and MON["n"] % MON["every"] == 0:
        MON["log"]("  mtp (mean of last %d chunks): " % MON["every"]
                   + " ".join(f"{k} {v / MON['every']:.4f}" for k, v in acc.items()))
        MON["acc"] = {}


def has_mtp(path) -> bool:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    return isinstance(ck, dict) and "mtp" in ck


def load_mtp_checkpoint(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """A checkpoint written by ft_valid --mtp (keys arch + mtp). weights: 'ema' | 'raw' | 'auto'."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = dict(ck["arch"], dropout=dropout)
    m = MTPGRU(**arch, **ck["mtp"])
    m.load_state_dict(ck["model_state_dict"], strict=True)
    used = "raw"
    if weights in ("ema", "auto") and "ema_state_dict" in ck:
        params = list(m.parameters())
        shadow = ck["ema_state_dict"]["shadow"]
        assert len(params) == len(shadow), (len(params), len(shadow))
        with torch.no_grad():
            for p, sh in zip(params, shadow):
                p.copy_(sh)
        used = "ema"
    elif weights == "ema":
        raise ValueError(f"{path} has no EMA shadow")
    meta = dict(path=str(path), md5=NL.md5_file(path), format="next+mtp", weights_used=used, arch=arch, mtp=ck["mtp"],
                epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"), has_optimizer="optimizer_state_dict" in ck)
    return m.to(device), ck, meta
