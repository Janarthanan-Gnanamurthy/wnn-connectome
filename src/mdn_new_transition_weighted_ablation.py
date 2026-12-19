"""
Transition-Weighted Mixture-Density + Direct-Regression Edge-Aware Highway ResGRU.

The shared recurrent backbone feeds a single fused feature trunk connected to:
  (1) a quantile-anchored Gaussian-mixture prediction head with jump-gated residual,
  (2) a lightweight direct-regression head, and
  (3) dilated jump-probability and 3-step shock-velocity auxiliary heads.
Training combines weighted level loss, decoupled mixture NLL, anti-symmetric cross-target
coupling loss, and dilated jump/delta losses. Validation fits per-target MDN/direct blend
weights, a 2x2 cross-target affine calibration matrix, and a corrected predictor-corrector
dead-zone plateau filter. Validation also reports direct-only, MDN-only, blend, and
jump-gated-delta branch ablations; these diagnostics do not change the exported model.
The exported single-step ONNX model embeds the selected blend and calibration weights
and is parity-checked before submission packaging.
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import random
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx.external_data_helper import convert_model_from_external_data
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

# Cap TorchInductor compiler worker processes to prevent RAM spikes
try:
    import torch._inductor.config as inductor_config
    inductor_config.compile_threads = min(4, os.cpu_count() or 2)
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    validate_sequence,
    weighted_pearson,
)

EMA_ALPHA_FEAT = 0.10  # Fast 10-step feature EMA for local baseline deviation
JUMP_COUPLE_GAIN = 0.65  # Cross-channel jump probability coupling factor
READ_COLUMNS = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS)


# ==============================================================================
# 1. Exact Chunked-GEMM Stream Feature Expansion (336 Dims, Zero Python Loops)
# ==============================================================================

_CHUNK_EMA_CACHE: Dict[
    Tuple[int, float, torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]
] = {}


def _get_chunk_ema_kernels(
    L: int,
    alpha: float,
    device: torch.device,
    dtype: torch.dtype,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Precomputes the exact (L, L) causal EMA matrix W (4 MB for L=1000) and
    state-carry decay vector d_vec (1, L, 1) so any chunk of length L computes:
      ema_chunk = d_vec * ema_prev + W @ x_chunk
    in a single GPU GEMM with 100% mathematical parity to `trainer.py`'s loop.
    """
    key = (L, alpha, device, dtype)
    if key not in _CHUNK_EMA_CACHE:
        decay = 1.0 - alpha
        idx = torch.arange(L, device=device, dtype=torch.float64)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # (L, L)
        tril_mask = diff >= 0
        W = alpha * torch.pow(decay, diff.clamp_min(0.0))
        W = torch.where(tril_mask, W, torch.zeros_like(W)).to(dtype=dtype)
        d_vec = torch.pow(decay, idx + 1.0).view(1, L, 1).to(dtype=dtype)
        _CHUNK_EMA_CACHE[key] = (W, d_vec)
    return _CHUNK_EMA_CACHE[key]


def compute_chunk_stream_features(
    x_chunk: torch.Tensor,
    prev_x: torch.Tensor,
    ema_state: torch.Tensor,
    alpha: float = EMA_ALPHA_FEAT,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Vectorized chunk computation of [x_t, dx_t, x_t - ema_t] (B, L, 112) -> (B, L, 336).
    """
    x_with_prev = torch.cat([prev_x, x_chunk[:, :-1, :]], dim=1)
    dx = x_chunk - x_with_prev

    W, d_vec = _get_chunk_ema_kernels(x_chunk.shape[1], alpha, x_chunk.device, x_chunk.dtype)
    ema_chunk = d_vec * ema_state + torch.matmul(W, x_chunk)
    dev = x_chunk - ema_chunk

    stream_chunk = torch.cat([x_chunk, dx, dev], dim=-1)
    next_prev_x = x_chunk[:, -1:, :]
    next_ema_state = ema_chunk[:, -1:, :]
    return stream_chunk, next_prev_x, next_ema_state


# ==============================================================================
# 2. Highway-Gated Model Architecture (Fused Trunk + Quantile-Anchored MDN)
# ==============================================================================

class HighwayGRUBlock(nn.Module):
    """
    Pre-Norm GRU block with a learned Highway Gate instead of an un-gated sum.
    Prevents raw instantaneous feature noise from leaking straight into the output head
    during flat target plateaus.
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.highway_gate.bias, 0.5)  # Favor recurrent state initially

    def forward(
        self, x: torch.Tensor, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        mixed = (1.0 - g) * res + g * out_d
        return mixed, next_h, out


class ResConnectomeAuxiliaryGRU(nn.Module):
    """Shared Highway ResGRU with fused feature trunk, quantile-anchored MDN, and direct heads.

    - Single shared MLP trunk (`shared_trunk`) eliminates 3 redundant (readout -> head_dim)
      projections during single-step CPU inference.
    - Mixture centers are parameterized as static learned quantile anchors + bounded
      local offsets, keeping predictions piecewise-flat during plateau holds.
    - `_decode_mixture` detaches `mix_means` in the straight-through path so MSE level
      loss trains the mode selector (`mix_logits`) while NLL alone shapes the mode centers.
    """
    def __init__(
        self,
        raw_input_dim: int = 112,
        hidden_dim: int = 96,
        head_dim: int = 64,
        output_dim: int = 2,
        dropout: float = 0.10,
        n_mixtures: int = 7,
        train_mdn_blend: float = 0.75,
    ):
        super().__init__()
        if n_mixtures < 2:
            raise ValueError("n_mixtures must be >= 2")
        if not 0.0 <= train_mdn_blend <= 1.0:
            raise ValueError("train_mdn_blend must be in [0, 1]")
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_mixtures = n_mixtures
        self.train_mdn_blend = float(train_mdn_blend)

        self.in_norm = nn.LayerNorm(self.stream_input_dim)
        self.input_proj = nn.Linear(self.stream_input_dim, hidden_dim)
        self.blocks = nn.ModuleList([
            HighwayGRUBlock(hidden_dim, dropout=dropout),
            HighwayGRUBlock(hidden_dim, dropout=dropout),
        ])
        readout_dim = hidden_dim * 2
        self.out_norm = nn.LayerNorm(readout_dim)

        # Single fused feature trunk shared by MDN, residual, direct, jump, and delta heads
        self.shared_trunk = nn.Sequential(
            nn.Linear(readout_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

        if n_mixtures == 7:
            init_anchors = torch.tensor(
                [-1.45, -0.85, -0.40, -0.10, 0.20, 0.65, 1.35], dtype=torch.float32
            )
        else:
            init_anchors = torch.linspace(-1.45, 1.45, n_mixtures, dtype=torch.float32)
        self.mix_anchors = nn.Parameter(init_anchors.unsqueeze(0).repeat(output_dim, 1))
        self.anchor_offset_scale = 0.12

        self.head_mix_logits = nn.Linear(head_dim, output_dim * n_mixtures)
        self.head_mix_offsets = nn.Linear(head_dim, output_dim * n_mixtures)
        self.head_mix_log_scales = nn.Linear(head_dim, output_dim * n_mixtures)

        self.head_residual = nn.Linear(head_dim, output_dim)
        self.head_direct = nn.Linear(head_dim, output_dim)
        self.head_p = nn.Linear(head_dim, output_dim)
        self.head_delta = nn.Linear(head_dim, output_dim)

        self.delta_assist_scale = nn.Parameter(torch.zeros(1, 1, output_dim))
        self.residual_scale = 0.25

        with torch.no_grad():
            self.head_mix_offsets.weight.zero_()
            self.head_mix_offsets.bias.zero_()
            self.head_mix_log_scales.weight.zero_()
            self.head_mix_log_scales.bias.fill_(math.log(0.22))
            self.head_residual.weight.zero_()
            self.head_residual.bias.zero_()
            nn.init.normal_(self.head_direct.weight, mean=0.0, std=0.02)
            self.head_direct.bias.zero_()
            nn.init.constant_(self.head_p.bias, -2.5)
            self.head_delta.weight.zero_()
            self.head_delta.bias.zero_()

    @staticmethod
    def _decode_mixture(mix_logits: torch.Tensor, mix_means: torch.Tensor) -> torch.Tensor:
        """Hard MAP mode in forward; temperature-sharpened straight-through gradient to logits.
        Detaching mix_means prevents MSE from collapsing discrete mode centers toward 0.
        """
        soft = torch.softmax(mix_logits / 0.70, dim=-1)
        idx = torch.argmax(mix_logits, dim=-1, keepdim=True)
        hard_mean = torch.gather(mix_means, dim=-1, index=idx).squeeze(-1)
        soft_mean = (soft * mix_means.detach()).sum(dim=-1)
        return hard_mean.detach() - soft_mean.detach() + soft_mean

    def forward_from_stream_features(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ):
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0, _ = self.blocks[0](x, hidden_0)
        x, next_h1, gru1_out = self.blocks[1](x, hidden_1)
        h = self.out_norm(torch.cat([x, gru1_out], dim=-1))

        trunk_h = self.shared_trunk(h)
        shape = (*trunk_h.shape[:-1], self.output_dim, self.n_mixtures)

        mix_logits = self.head_mix_logits(trunk_h).reshape(shape)
        mix_offsets = self.anchor_offset_scale * torch.tanh(
            self.head_mix_offsets(trunk_h).reshape(shape)
        )
        mix_means = (self.mix_anchors + mix_offsets).clamp(-2.5, 2.5)
        mix_log_scales = self.head_mix_log_scales(trunk_h).reshape(shape).clamp(-3.2, 0.5)

        p_logits = self.head_p(trunk_h)
        p_prob = torch.sigmoid(p_logits)
        delta = self.head_delta(trunk_h)

        mode_mean = self._decode_mixture(mix_logits, mix_means)
        # Gate continuous residual by jump probability so flat plateaus stay quantized
        residual = self.residual_scale * p_prob.detach() * torch.tanh(self.head_residual(trunk_h))
        jump_assist = (
            torch.tanh(self.delta_assist_scale)
            * p_prob.detach()
            * delta.detach()
        )
        mdn_pred = mode_mean + residual + jump_assist
        direct_pred = 2.0 * torch.tanh(self.head_direct(trunk_h))
        pred = self.train_mdn_blend * mdn_pred + (1.0 - self.train_mdn_blend) * direct_pred

        return (
            pred, p_logits, delta, mix_logits, mix_means, mix_log_scales,
            mdn_pred, direct_pred, next_h0, next_h1,
        )


class ExportHighwayGRUCell(nn.Module):
    """
    Pure 2D `(1, H)` ONNX-Export replacement for `HighwayGRUBlock`:
      - Clones `block.gru` weights into standard 2D `nn.Linear` layers, eliminating
        PyTorch 2.6+ / Python 3.14 `nn.GRU._flat_weights` export bugs and 3D Reshape ops.
    """
    def __init__(self, block: HighwayGRUBlock, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.norm = copy.deepcopy(block.norm)
        self.w_ih = nn.Linear(hidden_dim, 3 * hidden_dim, bias=True)
        self.w_hh = nn.Linear(hidden_dim, 3 * hidden_dim, bias=True)
        self.highway_gate = copy.deepcopy(block.highway_gate)

        with torch.no_grad():
            self.w_ih.weight.copy_(block.gru.weight_ih_l0)
            self.w_ih.bias.copy_(block.gru.bias_ih_l0)
            self.w_hh.weight.copy_(block.gru.weight_hh_l0)
            self.w_hh.bias.copy_(block.gru.bias_hh_l0)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.hidden_dim
        xn = self.norm(x)
        gi = self.w_ih(xn)
        gh = self.w_hh(h)

        rz = torch.sigmoid(gi[:, : 2 * H] + gh[:, : 2 * H])
        r = rz[:, :H]
        z = rz[:, H : 2 * H]
        n = torch.tanh(gi[:, 2 * H :] + r * gh[:, 2 * H :])

        next_h = n + z * (h - n)
        g = torch.sigmoid(self.highway_gate(torch.cat([x, next_h], dim=-1)))
        mixed = (1.0 - g) * x + g * next_h
        return mixed, next_h, next_h


class CalibratedStepModel(nn.Module):
    """Single-step ONNX model embedding fused trunk, gather decode, and 2x2 calibration."""
    def __init__(
        self,
        model: ResConnectomeAuxiliaryGRU,
        blend_weights: np.ndarray | torch.Tensor,
        cal_matrix: np.ndarray | torch.Tensor,
        beta: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        H = model.hidden_dim
        self.output_dim = model.output_dim
        self.n_mixtures = model.n_mixtures
        self.residual_scale = model.residual_scale
        self.anchor_offset_scale = model.anchor_offset_scale

        self.in_norm = copy.deepcopy(model.in_norm)
        self.input_proj = copy.deepcopy(model.input_proj)
        self.cell0 = ExportHighwayGRUCell(model.blocks[0], H)
        self.cell1 = ExportHighwayGRUCell(model.blocks[1], H)
        self.out_norm = copy.deepcopy(model.out_norm)

        # Copy single fused trunk (dropping training Dropout layer if present)
        self.shared_trunk = nn.Sequential(
            copy.deepcopy(model.shared_trunk[0]),
            copy.deepcopy(model.shared_trunk[1]),
        )
        self.mix_logits_head = copy.deepcopy(model.head_mix_logits)
        self.mix_offsets_head = copy.deepcopy(model.head_mix_offsets)
        self.residual_head = copy.deepcopy(model.head_residual)
        self.direct_head = copy.deepcopy(model.head_direct)
        self.p_head = copy.deepcopy(model.head_p)
        self.delta_head = copy.deepcopy(model.head_delta)

        for p in self.parameters():
            p.requires_grad = False

        def as_tensor(value):
            if isinstance(value, np.ndarray):
                return torch.from_numpy(value.astype(np.float32))
            return value.detach().float().clone()

        blend_t = as_tensor(blend_weights).reshape(1, model.output_dim)
        cal_mat_t = as_tensor(cal_matrix).reshape(model.output_dim, model.output_dim)
        cal_diag_t = torch.diagonal(cal_mat_t).reshape(1, model.output_dim).clone()
        beta_t = as_tensor(beta).reshape(1, model.output_dim)
        with torch.no_grad():
            assist = torch.tanh(model.delta_assist_scale.float()).view(1, model.output_dim)
            anchors = model.mix_anchors.detach().float().view(1, model.output_dim, model.n_mixtures)

        self.register_buffer("mix_anchors", anchors)
        self.register_buffer("blend_weights", blend_t.clamp(0.0, 1.0))
        self.register_buffer("cal_matrix", cal_mat_t)
        self.register_buffer("cal_alpha_diag", cal_diag_t)
        self.register_buffer("cal_beta", beta_t)
        self.register_buffer("assist_scale", assist)

    def forward(self, stream_features, hidden_0, hidden_1):
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0, _ = self.cell0(x, hidden_0)
        x, next_h1, gru1_out = self.cell1(x, hidden_1)
        h = self.out_norm(torch.cat([x, gru1_out], dim=-1))

        trunk_h = self.shared_trunk(h)
        shape = (h.shape[0], self.output_dim, self.n_mixtures)
        mix_logits = self.mix_logits_head(trunk_h).reshape(shape)
        mix_offsets = self.anchor_offset_scale * torch.tanh(
            self.mix_offsets_head(trunk_h).reshape(shape)
        )
        mix_means = torch.clamp(self.mix_anchors + mix_offsets, -2.5, 2.5)
        idx = torch.argmax(mix_logits, dim=-1, keepdim=True)
        mode_mean = torch.gather(mix_means, dim=-1, index=idx).squeeze(-1)

        p_logits = self.p_head(trunk_h)
        jump_prob = torch.sigmoid(p_logits)
        delta = self.delta_head(trunk_h)
        residual = self.residual_scale * jump_prob * torch.tanh(self.residual_head(trunk_h))
        mdn_pred = mode_mean + residual + self.assist_scale * jump_prob * delta
        direct_pred = 2.0 * torch.tanh(self.direct_head(trunk_h))
        raw_pred = self.blend_weights * mdn_pred + (1.0 - self.blend_weights) * direct_pred

        calibrated = torch.clamp(torch.matmul(raw_pred, self.cal_matrix) + self.cal_beta, -2.0, 2.0)
        calibrated_delta = delta * self.cal_alpha_diag
        return calibrated, jump_prob, calibrated_delta, next_h0, next_h1


def _combine_target_losses(
    loss_0: torch.Tensor,
    loss_1: torch.Tensor,
    target0_loss_weight: float,
    target1_loss_weight: float,
) -> torch.Tensor:
    """Combine per-target objectives, preserving overall loss scale while weighting t0/t1."""
    denom = max(float(target0_loss_weight) + float(target1_loss_weight), 1e-8)
    return (float(target0_loss_weight) * loss_0 + float(target1_loss_weight) * loss_1) / denom


def auxiliary_mdn_jump_loss(
    pred: torch.Tensor,
    direct_pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    mix_logits: torch.Tensor,
    mix_means: torch.Tensor,
    mix_log_scales: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
    lambda_mdn: float = 0.25,
    lambda_direct: float = 0.20,
    lambda_jump: float = 0.06,
    lambda_delta: float = 0.08,
    lambda_step: float = 0.05,
    lambda_corr: float = 0.20,
    lambda_antisym: float = 0.15,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    weighted_level: bool = True,
    transition_level_boost: float = 1.0,
    target0_loss_weight: float = 1.20,
    target1_loss_weight: float = 1.00,
    eps: float = 1e-6,
):
    """MDN/direct objective with transition-weighted level loss and auxiliary shock objectives."""
    if target0_loss_weight <= 0.0 or target1_loss_weight <= 0.0:
        raise ValueError("Target loss weights must both be positive")
    if transition_level_boost < 0.0:
        raise ValueError("transition_level_boost must be >= 0")

    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)
    mask_f = mask.to(pred.dtype)
    w_corr = target_clip.abs() * m

    # Training-only emphasis on the destination sample of a real one-step jump.
    # boost=1.0 means jump steps receive 2x base level-loss weight; boost=0.0
    # reproduces the original level weighting. This adds no inference operations.
    dy1_for_weight = target_clip[:, 1:] - target_clip[:, :-1]
    jump_now_for_level = (dy1_for_weight.abs() > tau).to(pred.dtype)
    transition_weight = torch.ones_like(target_clip)
    transition_weight[:, 1:, :] = transition_weight[:, 1:, :] + (
        float(transition_level_boost) * jump_now_for_level
    )
    level_mask_weight = m * transition_weight
    w_mse = (target_clip.abs() + 0.10) * level_mask_weight
    combine = lambda l0, l1: _combine_target_losses(
        l0, l1, target0_loss_weight, target1_loss_weight
    )

    # 1. Competition-aligned weighted level loss, channel by channel.
    level_err = (pred - target_clip).square()
    direct_err = (direct_pred - target_clip).square()
    if weighted_level:
        den0 = w_mse[..., 0].sum().clamp_min(eps)
        den1 = w_mse[..., 1].sum().clamp_min(eps)
        level0 = (w_mse[..., 0] * level_err[..., 0]).sum() / den0
        level1 = (w_mse[..., 1] * level_err[..., 1]).sum() / den1
        direct_level0 = (w_mse[..., 0] * direct_err[..., 0]).sum() / den0
        direct_level1 = (w_mse[..., 1] * direct_err[..., 1]).sum() / den1
    else:
        den0 = level_mask_weight[..., 0].sum().clamp_min(eps)
        den1 = level_mask_weight[..., 1].sum().clamp_min(eps)
        level0 = (level_mask_weight[..., 0] * level_err[..., 0]).sum() / den0
        level1 = (level_mask_weight[..., 1] * level_err[..., 1]).sum() / den1
        direct_level0 = (level_mask_weight[..., 0] * direct_err[..., 0]).sum() / den0
        direct_level1 = (level_mask_weight[..., 1] * direct_err[..., 1]).sum() / den1
    loss_level = combine(level0, level1)
    loss_direct_level = combine(direct_level0, direct_level1)

    # 2. Masked Gaussian-mixture negative log-likelihood, weighted per target.
    log_scales = mix_log_scales.clamp(-3.2, 0.5)
    inv_sigma = torch.exp(-log_scales)
    z = (target_clip.unsqueeze(-1) - mix_means) * inv_sigma
    component_log_prob = -0.5 * z.square() - log_scales - 0.9189385332046727
    log_mix_prob = F.log_softmax(mix_logits, dim=-1) + component_log_prob
    nll = -torch.logsumexp(log_mix_prob, dim=-1)
    den = mask_f.sum().clamp_min(eps)
    nll0 = (nll[..., 0] * mask_f).sum() / den
    nll1 = (nll[..., 1] * mask_f).sum() / den
    loss_mdn = combine(nll0, nll1)

    # 3. Direct-branch correlation auxiliary objective per target.
    direct_corr_terms = []
    for j in range(2):
        w_j = w_corr[..., j]
        W_j = w_j.sum().clamp_min(eps)
        y_j = target_clip[..., j]
        p_j = direct_pred[..., j]
        y_c = y_j - (w_j * y_j).sum() / W_j
        p_c = p_j - (w_j * p_j).sum() / W_j
        cov = (w_j * p_c * y_c).sum()
        var_p = (w_j * p_c.square()).sum()
        var_y = (w_j * y_c.square()).sum()
        corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
        direct_corr_terms.append(1.0 - corr)
    loss_direct_corr = combine(direct_corr_terms[0], direct_corr_terms[1])
    loss_direct = loss_direct_level + 0.20 * loss_direct_corr

    # 4. Causal 3-Step Dilated Jump & Velocity Supervision with Cross-Target Jump Coupling.
    dy1 = target_clip[:, 1:] - target_clip[:, :-1]
    # Align dy3 to destination times t=1..T-1. For t=1,2 a true t-3
    # target does not exist, so fall back to dy1; from t=3 onward use y[t]-y[t-3].
    dy3 = dy1.clone()
    if target_clip.shape[1] > 3:
        dy3[:, 2:] = target_clip[:, 3:] - target_clip[:, :-3]
    dpred = pred[:, 1:] - pred[:, :-1]

    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)
    q1 = (dy1.abs() > tau).to(pred.dtype)
    q3 = (dy3.abs() > (tau * 1.2)).to(pred.dtype)
    q = torch.maximum(q1, q3)
    q_joint = torch.maximum(q, 0.5 * q.flip(-1))

    pw = pos_weight.to(pred.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q_joint, pos_weight=pw, reduction="none"
    )
    den_adj = adj_valid.sum().clamp_min(eps)
    jump0 = (adj_valid * bce_raw[..., 0]).sum() / den_adj
    jump1 = (adj_valid * bce_raw[..., 1]).sum() / den_adj
    loss_jump = combine(jump0, jump1)

    # Supervise delta against the 3-step net level shift dy3 during shock windows
    huber_err = F.huber_loss(delta[:, 1:], dy3, delta=huber_delta, reduction="none")
    w_delta = q * adj_valid.unsqueeze(-1)
    den_d0 = w_delta[..., 0].sum().clamp_min(eps)
    den_d1 = w_delta[..., 1].sum().clamp_min(eps)
    delta0 = (w_delta[..., 0] * huber_err[..., 0]).sum() / den_d0
    delta1 = (w_delta[..., 1] * huber_err[..., 1]).sum() / den_d1
    loss_delta = combine(delta0, delta1)

    step_jump_err = F.huber_loss(dpred, dy1, delta=huber_delta, reduction="none")
    w_step_q1 = q1 * adj_valid.unsqueeze(-1)
    den_s0 = w_step_q1[..., 0].sum().clamp_min(eps)
    den_s1 = w_step_q1[..., 1].sum().clamp_min(eps)
    step_jump0 = (w_step_q1[..., 0] * step_jump_err[..., 0]).sum() / den_s0
    step_jump1 = (w_step_q1[..., 1] * step_jump_err[..., 1]).sum() / den_s1
    loss_step_jump = combine(step_jump0, step_jump1)

    w_hold = (1.0 - q) * adj_valid.unsqueeze(-1)
    den_h0 = w_hold[..., 0].sum().clamp_min(eps)
    den_h1 = w_hold[..., 1].sum().clamp_min(eps)
    hold_err = F.huber_loss(dpred, dy1, delta=0.06, reduction="none")
    step_hold0 = (w_hold[..., 0] * hold_err[..., 0]).sum() / den_h0
    step_hold1 = (w_hold[..., 1] * hold_err[..., 1]).sum() / den_h1
    loss_step_hold = combine(step_hold0, step_hold1)
    loss_step = 0.65 * loss_step_jump + 0.35 * loss_step_hold

    # 5. Differentiable weighted Pearson objective on the training blend.
    corr_terms = []
    for j in range(2):
        w_j = w_corr[..., j]
        W_j = w_j.sum().clamp_min(eps)
        y_j = target_clip[..., j]
        p_j = pred[..., j]
        y_c = y_j - (w_j * y_j).sum() / W_j
        p_c = p_j - (w_j * p_j).sum() / W_j
        cov = (w_j * p_c * y_c).sum()
        var_p = (w_j * p_c.square()).sum()
        var_y = (w_j * y_c.square()).sum()
        corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
        corr_terms.append(1.0 - corr)
    loss_corr = combine(corr_terms[0], corr_terms[1])

    # 6. Anti-Symmetric Cross-Target Coupling Objective on (t0 - t1).
    t_diff = target_clip[..., 0] - target_clip[..., 1]
    p_diff = pred[..., 0] - pred[..., 1]
    w_diff = t_diff.abs() * mask_f
    W_diff = w_diff.sum().clamp_min(eps)
    td_c = t_diff - (w_diff * t_diff).sum() / W_diff
    pd_c = p_diff - (w_diff * p_diff).sum() / W_diff
    corr_diff = (w_diff * pd_c * td_c).sum() / (
        torch.sqrt((w_diff * pd_c.square()).sum() * (w_diff * td_c.square()).sum() + eps) + eps
    )
    loss_antisym = 1.0 - corr_diff

    total_loss = (
        loss_level
        + lambda_mdn * loss_mdn
        + lambda_direct * loss_direct
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_step * loss_step
        + lambda_corr * loss_corr
        + lambda_antisym * loss_antisym
    )
    return total_loss, loss_level, loss_mdn, loss_direct, loss_jump, loss_delta, loss_corr


def read_sequence(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if validate:
        table = pf.read_row_group(group, use_threads=True)
        _, _ = validate_sequence(table)
    else:
        cols = READ_COLUMNS + (["is_scored"] if with_scored else [])
        table = pf.read_row_group(group, columns=cols, use_threads=True)

    features = np.column_stack(
        [table[c].to_numpy(zero_copy_only=False) for c in FEATURE_COLUMNS]
    ).astype(np.float32, copy=False)
    targets = np.column_stack(
        [table[c].to_numpy(zero_copy_only=False) for c in TARGET_COLUMNS]
    ).astype(np.float32, copy=False)

    if not with_scored:
        return features, targets, None

    scored_mask = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool)
    warmup_mask = np.arange(SEQUENCE_LENGTH) >= WARMUP
    mask = scored_mask & warmup_mask
    return features, targets, mask


class ParquetRowGroupDataset(Dataset):
    """
    Streams row groups directly from compressed Parquet files in background workers.
    Requires zero extra disk space and <500 MB RAM.
    """
    def __init__(self, sources: List[Tuple[str, int]]):
        self.sources = sources
        self._pf_cache: Dict[str, pq.ParquetFile] = {}

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path_str, group = self.sources[idx]
        pf = self._pf_cache.get(path_str)
        if pf is None:
            pf = pq.ParquetFile(path_str)
            self._pf_cache[path_str] = pf
        f, t, _ = read_sequence(pf, group, with_scored=False, validate=False)
        return torch.from_numpy(f), torch.from_numpy(t)


def load_cached_validation(
    valid_parquet_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    valid_str = str(valid_parquet_path)
    pf = pq.ParquetFile(valid_str)
    num_groups = pf.num_row_groups
    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(num_groups), min(n_seqs, num_groups)))

    def _load_one(g_idx: int):
        local_pf = pq.ParquetFile(valid_str)
        return read_sequence(local_pf, g_idx, with_scored=True, validate=True)

    max_workers = min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(_load_one, sampled_indices))

    val_feats = [r[0] for r in results]
    val_targs = [r[1] for r in results]
    val_masks = [r[2] for r in results]
    return val_feats, val_targs, val_masks, sampled_indices


class ModelEMA:
    """
    GPU-resident ModelEMA using fused `torch._foreach_lerp_`.
    """
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        cur_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        m_params = []
        s_params = []
        for name, param in model.named_parameters():
            if name in self.shadow:
                m_params.append(param.detach())
                s_params.append(self.shadow[name])
        torch._foreach_lerp_(s_params, m_params, 1.0 - cur_decay)

    def apply_to(self, model: nn.Module):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name].to(param.device))


# ==============================================================================
# 5. Batched Validation, 2x2 Cross-Calibration & Corrected Jump Filter Tuning
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    forward_fn,
    hidden_dim: int,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    val_batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
):
    """Evaluate both heads separately so blend weights can be fitted on validation."""
    n_val = len(val_feats)
    T = val_feats[0].shape[0]
    full_preds_all = np.empty((n_val, T, 2), dtype=np.float32)
    full_mdn_all = np.empty((n_val, T, 2), dtype=np.float32)
    full_direct_all = np.empty((n_val, T, 2), dtype=np.float32)
    full_probs_all = np.empty((n_val, T, 2), dtype=np.float32)
    full_deltas_all = np.empty((n_val, T, 2), dtype=np.float32)

    for b_start in range(0, n_val, val_batch_size):
        b_end = min(b_start + val_batch_size, n_val)
        actual_B = b_end - b_start
        f_batch = np.stack(val_feats[b_start:b_end], axis=0)
        if actual_B < val_batch_size:
            f_batch = np.pad(
                f_batch, ((0, val_batch_size - actual_B), (0, 0), (0, 0)), mode="edge"
            )
        feats_b = torch.from_numpy(f_batch).to(device, non_blocking=True)
        h0 = torch.zeros(1, val_batch_size, hidden_dim, device=device)
        h1 = torch.zeros(1, val_batch_size, hidden_dim, device=device)
        prev_x = feats_b[:, 0:1, :]
        ema_state = feats_b[:, 0:1, :]

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            stream_chunk, prev_x, ema_state = compute_chunk_stream_features(
                feats_b[:, s:e], prev_x, ema_state, EMA_ALPHA_FEAT
            )
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                (
                    pred_chunk, p_logits_chunk, delta_chunk, _, _, _,
                    mdn_chunk, direct_chunk, h0, h1,
                ) = forward_fn(stream_chunk, h0, h1)
            sl = slice(b_start, b_end)
            full_preds_all[sl, s:e] = pred_chunk[:actual_B].float().cpu().numpy()
            full_mdn_all[sl, s:e] = mdn_chunk[:actual_B].float().cpu().numpy()
            full_direct_all[sl, s:e] = direct_chunk[:actual_B].float().cpu().numpy()
            full_probs_all[sl, s:e] = torch.sigmoid(p_logits_chunk[:actual_B]).float().cpu().numpy()
            full_deltas_all[sl, s:e] = delta_chunk[:actual_B].float().cpu().numpy()

    val_targs_arr = np.stack(val_targs, axis=0)
    val_masks_arr = np.stack(val_masks, axis=0)
    p0 = full_preds_all[:, :, 0][val_masks_arr]
    t0 = val_targs_arr[:, :, 0][val_masks_arr]
    p1 = full_preds_all[:, :, 1][val_masks_arr]
    t1 = val_targs_arr[:, :, 1][val_masks_arr]
    r0 = weighted_pearson(t0, p0)
    r1 = weighted_pearson(t1, p1)
    wp = 0.5 * (r0 + r1)
    return (
        wp, r0, r1, full_preds_all, full_mdn_all, full_direct_all,
        full_probs_all, full_deltas_all, val_targs_arr, val_masks_arr,
    )


def fit_blend_weights(
    mdn_preds: np.ndarray,
    direct_preds: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> Tuple[np.ndarray, float, float, float]:
    """Fit independent MDN weights per target using held-out weighted Pearson WP."""
    grid = np.linspace(1.0, 0.0, 21, dtype=np.float32)  # prefer MDN on exact ties
    weights = np.ones(2, dtype=np.float32)
    best_scores = []
    for j in range(2):
        target_j = targets[:, :, j][masks]
        best_score = -np.inf
        best_w = 1.0
        for w in grid:
            blend = w * mdn_preds[:, :, j] + (1.0 - w) * direct_preds[:, :, j]
            score = weighted_pearson(target_j, blend[masks])
            if np.isfinite(score) and score > best_score + 1e-8:
                best_score = float(score)
                best_w = float(w)
        weights[j] = best_w
        best_scores.append(best_score)
    return weights, 0.5 * (best_scores[0] + best_scores[1]), best_scores[0], best_scores[1]


def report_branch_ablation(
    mdn_preds: np.ndarray,
    direct_preds: np.ndarray,
    jump_probs: np.ndarray,
    deltas: np.ndarray,
    targets: np.ndarray,
    masks: np.ndarray,
) -> None:
    """Report a validation-only branch ablation without changing the exported model.

    The four comparisons are direct-only, MDN-only, the existing tuned blend, and
    direct + gain * jump_probability * delta. The correction gain is swept per target
    for diagnosis only; it is not automatically deployed or used for checkpointing.
    """
    def score_prediction(pred: np.ndarray) -> Tuple[float, float, float]:
        r = []
        for j in range(2):
            r.append(float(weighted_pearson(targets[:, :, j][masks], pred[:, :, j][masks])))
        return 0.5 * (r[0] + r[1]), r[0], r[1]

    variants = [
        ("Direct-only", direct_preds),
        ("MDN-only", mdn_preds),
    ]
    # A common per-target blend is fitted separately below, matching the normal path.
    blend_w, _, _, _ = fit_blend_weights(mdn_preds, direct_preds, targets, masks)
    blend = (blend_w.reshape(1, 1, 2) * mdn_preds
             + (1.0 - blend_w.reshape(1, 1, 2)) * direct_preds).astype(np.float32, copy=False)
    variants.append(("Validation-tuned blend", blend))

    best_gain = np.zeros(2, dtype=np.float32)
    direct_jump = direct_preds.copy()
    gain_grid = np.linspace(-0.50, 1.00, 31, dtype=np.float32)
    for j in range(2):
        target_j = targets[:, :, j][masks]
        best_score = -np.inf
        for gain in gain_grid:
            candidate_j = np.clip(
                direct_preds[:, :, j] + gain * jump_probs[:, :, j] * deltas[:, :, j],
                -2.0, 2.0,
            )
            score = weighted_pearson(target_j, candidate_j[masks])
            if np.isfinite(score) and score > best_score:
                best_score = float(score)
                best_gain[j] = gain
                direct_jump[:, :, j] = candidate_j
    variants.append(("Direct + jump-gated delta (diagnostic gain fit)", direct_jump))

    print("\n--- Branch ablation (validation diagnostics only; no retraining) ---")
    for name, pred in variants:
        wp, r0, r1 = score_prediction(pred)
        print(f"  {name}: WP={wp:.6f} (t0={r0:.6f}, t1={r1:.6f})")
    print(
        "  Direct+jump delta gains fitted on this validation set: "
        f"t0={best_gain[0]:.2f}, t1={best_gain[1]:.2f} "
        "(diagnostic only; may overfit and is not exported)"
    )


def apply_predictor_corrector_filter_batch(
    preds_2d: np.ndarray,
    probs_2d: np.ndarray,
    deltas_2d: np.ndarray,
    base_rate: float,
    jump_gain: float,
    theta: float,
    delta_gain: float,
) -> np.ndarray:
    """
    Corrected Predictor-Corrector Dead-Zone Plateau Filter vectorized across N_val sequences:
      p_eff[t]  = clip((p_joint[t] - theta) / (1.0 - theta), 0.0, 1.0)
      p_gate[t] = p_eff[t] ^ 2
      g[t]      = clip(base_rate + jump_gain * p_gate[t], 0.001, 1.0)
      y_filt[t] = clip((1 - g[t]) * y_filt[t-1] + g[t] * y_cal[t] + delta_gain * p_gate[t] * d_cal[t], -2, 2)
    Notice `step_kick` is no longer multiplied by `(1 - g[t])`, preventing shock cancellation.
    """
    if base_rate >= 0.999 and theta <= 0.0 and delta_gain == 0.0:
        return preds_2d

    if theta > 0.0:
        inv_d = np.float32(1.0 / max(1.0 - theta, 1e-6))
        p_eff = np.clip((probs_2d - np.float32(theta)) * inv_d, 0.0, 1.0)
    else:
        p_eff = probs_2d

    p_gate = p_eff * p_eff
    g = np.clip(np.float32(base_rate) + np.float32(jump_gain) * p_gate, 0.001, 1.0)
    one_minus_g = np.float32(1.0) - g

    out = np.empty_like(preds_2d)
    cur = preds_2d[:, 0].copy()
    out[:, 0] = cur
    T = preds_2d.shape[1]

    if delta_gain != 0.0:
        step_kick = np.float32(delta_gain) * p_gate * deltas_2d
        for t in range(1, T):
            gt = g[:, t]
            cur = np.clip(
                one_minus_g[:, t] * cur + gt * preds_2d[:, t] + step_kick[:, t], -2.0, 2.0
            )
            out[:, t] = cur
    else:
        for t in range(1, T):
            gt = g[:, t]
            cur = one_minus_g[:, t] * cur + gt * preds_2d[:, t]
            out[:, t] = cur

    return out


def fit_calibration_and_filter(
    full_preds_all: np.ndarray,
    full_probs_all: np.ndarray,
    full_deltas_all: np.ndarray,
    val_targs_arr: np.ndarray,
    val_masks_arr: np.ndarray,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    float,
    float,
]:
    """
    Jointly tunes:
      1. Corrected Predictor-Corrector Dead-Zone Jump Filter: (base_rate, jump_gain, theta, delta_gain)
      2. 2x2 Cross-Target Affine Calibration Matrix: cal_matrix (2, 2) and beta (2,)
    Evaluates the exact pre-calibrated filter pipeline used at inference in `solution.py`.
    """
    cal_matrix = np.eye(2, dtype=np.float32)
    best_betas = [0.0, 0.0]
    best_base_rates = [1.0, 1.0]
    best_jump_gains = [0.0, 0.0]
    best_thetas = [0.0, 0.0]
    best_delta_gains = [0.0, 0.0]
    best_rs = []

    # Coupled jump probabilities across t0 and t1 (matching solution.py)
    coupled_probs = np.empty_like(full_probs_all)
    coupled_probs[:, :, 0] = np.maximum(
        full_probs_all[:, :, 0], np.float32(JUMP_COUPLE_GAIN) * full_probs_all[:, :, 1]
    )
    coupled_probs[:, :, 1] = np.maximum(
        full_probs_all[:, :, 1], np.float32(JUMP_COUPLE_GAIN) * full_probs_all[:, :, 0]
    )

    filter_candidates = [
        # Unfiltered & light smoothing baselines
        (1.000, 0.000, 0.00, 0.00),
        (0.600, 0.400, 0.00, 0.00),
        (0.300, 0.700, 0.00, 0.00),
        (0.120, 0.880, 0.15, 0.00),
        (0.050, 0.950, 0.18, 0.00),
        # Long-plateau Dead-Zone Hold candidates (half-life 46 to 230 steps)
        (0.015, 0.985, 0.18, 0.00),
        (0.008, 0.992, 0.22, 0.00),
        (0.003, 0.997, 0.25, 0.00),
        # Corrected Predictor-Corrector candidates (step_kick not canceled by 1 - g_t)
        (0.050, 0.850, 0.18, 0.15),
        (0.020, 0.900, 0.20, 0.20),
        (0.008, 0.920, 0.22, 0.25),
        (0.004, 0.950, 0.25, 0.30),
    ]

    alpha_grid = np.linspace(0.75, 1.65, 37)
    gamma_grid = np.linspace(-0.35, 0.10, 19)
    beta_grid = np.linspace(-0.15, 0.15, 31)
    zero_deltas = np.zeros_like(full_deltas_all[:, :, 0])

    for j in range(2):
        other_j = 1 - j
        t_j = val_targs_arr[:, :, j][val_masks_arr]
        preds_j = full_preds_all[:, :, j]
        preds_other = full_preds_all[:, :, other_j]
        probs_j = coupled_probs[:, :, j]
        deltas_j = full_deltas_all[:, :, j]

        best_r = -1.0
        best_a, best_g, best_b = 1.0, 0.0, 0.0
        best_br, best_jg, best_th, best_dg = 1.0, 0.0, 0.0, 0.0

        for br, jg, th, dg in filter_candidates:
            filt_self_2d = apply_predictor_corrector_filter_batch(
                preds_j, probs_j, deltas_j, br, jg, th, dg
            )
            filt_other_2d = apply_predictor_corrector_filter_batch(
                preds_other, probs_j, zero_deltas, br, jg, th, 0.0
            )
            p_self = filt_self_2d[val_masks_arr]
            p_other = filt_other_2d[val_masks_arr]

            cur_a, cur_g, cur_b = 1.0, 0.0, 0.0
            cur_r = weighted_pearson(t_j, np.clip(p_self, -2.0, 2.0))

            for a_cand in alpha_grid:
                r_cand = weighted_pearson(t_j, np.clip(p_self * a_cand + cur_b, -2.0, 2.0))
                if r_cand > cur_r:
                    cur_r = r_cand
                    cur_a = float(a_cand)

            for g_cand in gamma_grid:
                r_cand = weighted_pearson(
                    t_j, np.clip(p_self * cur_a + p_other * g_cand + cur_b, -2.0, 2.0)
                )
                if r_cand > cur_r:
                    cur_r = r_cand
                    cur_g = float(g_cand)

            for b_cand in beta_grid:
                r_cand = weighted_pearson(
                    t_j, np.clip(p_self * cur_a + p_other * cur_g + b_cand, -2.0, 2.0)
                )
                if r_cand > cur_r:
                    cur_r = r_cand
                    cur_b = float(b_cand)

            # Verify exact inference order: 2x2 calibration inside ONNX -> temporal filter in solution.py
            y_cal_2d = np.clip(preds_j * cur_a + preds_other * cur_g + cur_b, -2.0, 2.0)
            d_cal_2d = deltas_j * np.float32(cur_a)
            exact_filt_2d = apply_predictor_corrector_filter_batch(
                y_cal_2d, probs_j, d_cal_2d, br, jg, th, dg
            )
            exact_r = weighted_pearson(t_j, exact_filt_2d[val_masks_arr])

            if exact_r > best_r:
                best_r = float(exact_r)
                best_a, best_g, best_b = cur_a, cur_g, cur_b
                best_br, best_jg, best_th, best_dg = br, jg, th, dg

        cal_matrix[j, j] = best_a
        cal_matrix[other_j, j] = best_g
        best_betas[j] = best_b
        best_base_rates[j] = best_br
        best_jump_gains[j] = best_jg
        best_thetas[j] = best_th
        best_delta_gains[j] = best_dg
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        cal_matrix,
        np.array(best_betas, dtype=np.float32),
        np.array(best_base_rates, dtype=np.float32),
        np.array(best_jump_gains, dtype=np.float32),
        np.array(best_thetas, dtype=np.float32),
        np.array(best_delta_gains, dtype=np.float32),
        cal_wp,
        best_rs[0],
        best_rs[1],
    )


# ==============================================================================
# 6. ONNX Export & Packaging (Opset 18, Fused Trunk + Gather, 1-vCPU Fast Step)
# ==============================================================================

def export_submission_package(
    model: ResConnectomeAuxiliaryGRU,
    blend_weights: np.ndarray,
    cal_matrix: np.ndarray,
    beta: np.ndarray,
    base_rates: np.ndarray,
    jump_gains: np.ndarray,
    thetas: np.ndarray,
    delta_gains: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"
    onnx_data_file = art_path / "model.onnx.data"
    if onnx_file.exists():
        onnx_file.unlink()
    if onnx_data_file.exists():
        onnx_data_file.unlink()

    step_model = CalibratedStepModel(model, blend_weights, cal_matrix, beta).cpu().eval()
    H = model.hidden_dim
    dummy_stream_x = torch.zeros(1, 336, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, H, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, H, dtype=torch.float32)
    export_kwargs = dict(
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=["stream_features", "hidden_0", "hidden_1"],
        output_names=["prediction", "jump_prob", "delta_pred", "next_hidden_0", "next_hidden_1"],
    )
    try:
        torch.onnx.export(
            step_model, (dummy_stream_x, dummy_h0, dummy_h1), str(onnx_file),
            dynamo=False, **export_kwargs,
        )
    except TypeError:
        torch.onnx.export(
            step_model, (dummy_stream_x, dummy_h0, dummy_h1), str(onnx_file), **export_kwargs,
        )

    onnx_model = onnx.load(str(onnx_file), load_external_data=True)
    convert_model_from_external_data(onnx_model)
    onnx.save_model(onnx_model, str(onnx_file), save_as_external_data=False)
    if onnx_data_file.exists():
        onnx_data_file.unlink()
    onnx.checker.check_model(str(onnx_file))

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "stream_features": np.zeros((1, 336), dtype=np.float32),
        "hidden_0": np.zeros((1, H), dtype=np.float32),
        "hidden_1": np.zeros((1, H), dtype=np.float32),
    }
    for _ in range(200):
        session.run(None, ort_inputs)
    bench_steps = 3000
    t0 = time.time()
    for _ in range(bench_steps):
        session.run(None, ort_inputs)
    us_per_step = ((time.time() - t0) / bench_steps) * 1e6

    # Parity test: compare the calibrated single-step PyTorch wrapper directly against ONNX
    model.eval()
    with torch.no_grad():
        seq_test = torch.randn(1, 10, 112, dtype=torch.float32)
        stream_test, _, _ = compute_chunk_stream_features(
            seq_test, seq_test[:, 0:1, :], seq_test[:, 0:1, :], EMA_ALPHA_FEAT
        )
    pt_h0 = np.zeros((1, H), dtype=np.float32)
    pt_h1 = np.zeros((1, H), dtype=np.float32)
    ort_h0 = np.zeros((1, H), dtype=np.float32)
    ort_h1 = np.zeros((1, H), dtype=np.float32)
    pt_preds, ort_preds = [], []
    with torch.no_grad():
        for t in range(10):
            sf_t = stream_test[0, t:t + 1, :]
            p_pt, _, _, h0_pt, h1_pt = step_model(
                sf_t, torch.from_numpy(pt_h0), torch.from_numpy(pt_h1)
            )
            pt_h0 = h0_pt.detach().numpy()
            pt_h1 = h1_pt.detach().numpy()
            pt_preds.append(p_pt.detach().numpy()[0])
            p_ort, _, _, ort_h0, ort_h1 = session.run(
                None,
                {
                    "stream_features": sf_t.numpy(),
                    "hidden_0": ort_h0,
                    "hidden_1": ort_h1,
                },
            )
            ort_preds.append(p_ort[0])
    max_diff = float(np.max(np.abs(np.vstack(pt_preds) - np.vstack(ort_preds))))
    if (not np.isfinite(max_diff)) or max_diff > 1e-4:
        raise RuntimeError(
            f"ONNX parity check failed (max abs diff={max_diff:.8g} > 1e-4); "
            "refusing to package an invalid submission."
        )

    inv_denoms = 1.0 / np.maximum(1.0 - thetas, 1e-6)
    solution_code = f'''# Competition submission solution: Quantile-Anchored MDN + Direct Highway ResGRU.
# Uses a fused trunk, 2x2 cross-target calibration, and quadratic jump-gated plateau filter.
# Single-threaded ONNX Runtime; state resets at each sequence boundary.
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = {EMA_ALPHA_FEAT:.6f}
JUMP_COUPLE_GAIN = np.float32({JUMP_COUPLE_GAIN:.6f})
BASE_RATES = np.array([{base_rates[0]:.6f}, {base_rates[1]:.6f}], dtype=np.float32)
JUMP_GAINS = np.array([{jump_gains[0]:.6f}, {jump_gains[1]:.6f}], dtype=np.float32)
THETAS = np.array([{thetas[0]:.6f}, {thetas[1]:.6f}], dtype=np.float32)
INV_DENOMS = np.array([{inv_denoms[0]:.6f}, {inv_denoms[1]:.6f}], dtype=np.float32)
DELTA_GAINS = np.array([{delta_gains[0]:.6f}, {delta_gains[1]:.6f}], dtype=np.float32)


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(options, "use_per_session_threads"):
            options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        model_path = Path(__file__).resolve().parent / "model.onnx"
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._run = self.session.run
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, {H}), dtype=np.float32)
        self.hidden_1 = np.zeros((1, {H}), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 336), dtype=np.float32)
        self.filt_y = np.zeros((2,), dtype=np.float32)
        self.ort_inputs = {{
            "stream_features": self.stream_buf,
            "hidden_0": self.hidden_0,
            "hidden_1": self.hidden_1,
        }}

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
            self.filt_y.fill(0.0)
        else:
            if self.previous_step is not None and step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.ema_x += EMA_ALPHA * (state - self.ema_x)
        self.previous_step = step
        self.stream_buf[0, :112] = state
        self.stream_buf[0, 112:224] = state - self.prev_x
        self.stream_buf[0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)
        self.ort_inputs["hidden_0"] = self.hidden_0
        self.ort_inputs["hidden_1"] = self.hidden_1
        prediction, jump_prob, delta_pred, self.hidden_0, self.hidden_1 = self._run(
            None, self.ort_inputs
        )
        y_cal = prediction[0]
        p_jmp = jump_prob[0]
        d_cal = delta_pred[0]
        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            p_joint = np.maximum(p_jmp, JUMP_COUPLE_GAIN * p_jmp[::-1])
            p_eff = np.clip((p_joint - THETAS) * INV_DENOMS, 0.0, 1.0)
            p_gate = p_eff * p_eff
            g = np.clip(BASE_RATES + JUMP_GAINS * p_gate, 0.001, 1.0)
            self.filt_y = np.clip(
                (1.0 - g) * self.filt_y + g * y_cal + DELTA_GAINS * p_gate * d_cal,
                -2.0,
                2.0,
            )
        if not data_point.need_prediction:
            return None
        return np.asarray(self.filt_y, dtype=np.float32)
'''
    sol_file = art_path / "solution.py"
    sol_file.write_text(solution_code, encoding="utf-8")
    zip_dst = Path(output_zip_path)
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sol_file, arcname="solution.py")
        zf.write(onnx_file, arcname="model.onnx")
    onnx_mb = onnx_file.stat().st_size / (1024 * 1024)
    zip_mb = zip_dst.stat().st_size / (1024 * 1024)
    est_total_min = (us_per_step * 25.6e6) / 1e6 / 60
    print(f"ONNX vs. PyTorch Parity Max Diff: {max_diff:.8f}")
    print(
        f"Exported ONNX Size: {onnx_mb:.2f} MB (Self-Contained) | "
        f"ZIP Size: {zip_mb:.2f} MB / 20.00 MB limit"
    )
    print(f"Single-step Inference Latency: {us_per_step:.2f} microseconds / step")
    print(f"Estimated Test Set (25.6M steps) Runtime: {est_total_min:.1f} mins / 60.0 mins limit")
    if est_total_min >= 60.0:
        print("WARNING: estimated inference runtime meets/exceeds the 60-minute limit; do not submit without a faster benchmark.")
    print(f"Successfully packaged -> {zip_dst.resolve()}")
    return zip_dst, us_per_step


def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_mdn_resgru_transition_weighted",
    epochs: int = 4,
    batch_size: int = 16,
    val_batch_size: int = 64,
    num_workers: int = 4,
    chunk_len: int = 1000,
    lr: float = 4e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    lambda_mdn: float = 0.25,
    lambda_direct: float = 0.20,
    n_mixtures: int = 7,
    hidden_dim: int = 96,
    head_dim: int = 64,
    train_mdn_blend: float = 0.75,
    target0_loss_weight: float = 1.20,
    target1_loss_weight: float = 1.00,
    early_stopping_patience: int = 3,
    early_stopping_min_delta: float = 1e-4,
    lambda_jump: float = 0.06,
    lambda_delta: float = 0.08,
    lambda_step: float = 0.05,
    lambda_corr: float = 0.20,
    lambda_antisym: float = 0.15,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    transition_level_boost: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    use_compile: bool = True,
    smoke_test: bool = False,
):
    if target0_loss_weight <= 0.0 or target1_loss_weight <= 0.0:
        raise ValueError("Target loss weights must both be positive")
    if transition_level_boost < 0.0:
        raise ValueError("transition_level_boost must be >= 0")
    if early_stopping_patience < 0:
        raise ValueError("early_stopping_patience must be >= 0 (0 disables early stopping)")
    if early_stopping_min_delta < 0.0:
        raise ValueError("early_stopping_min_delta must be >= 0")

    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    cpu_cores = os.cpu_count() or 4
    torch.set_num_threads(min(8, cpu_cores))

    print("=" * 70)
    print(" Alfa Connectome: Quantile-Anchored Mixture Highway ResGRU (Fused Trunk)")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Stream Input Features: 336 ([x_t, dx_t, x_t - EMA(x_t)]) | Readout: {hidden_dim * 2}d")
    print(f" Compact architecture: hidden_dim={hidden_dim}, shared_head_dim={head_dim}, mixtures={n_mixtures}")
    print(f" MDN head: {n_mixtures} anchored Gaussian modes/target | training MDN blend: {train_mdn_blend:.2f}")
    print(f" Direct regression + Anti-Symmetric coupling: lambda_direct={lambda_direct:.2f}, lambda_antisym={lambda_antisym:.2f}")
    print(f" Target loss weights: t0={target0_loss_weight:.2f}, t1={target1_loss_weight:.2f}")
    print(f" Transition level-loss boost: {transition_level_boost:.2f} (jump steps weighted by 1 + boost)")
    print(f" Early stopping: patience={early_stopping_patience}, min_delta={early_stopping_min_delta:.5f} on blended raw WP")
    print(f" Batch Size: {batch_size} | Workers: {num_workers} | torch.compile: {use_compile}")
    print("=" * 70)

    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=16 if smoke_test else n_val_seqs, seed=42
    )

    train_str = str(train_path)
    valid_str = str(valid_path)
    pf_train = pq.ParquetFile(train_str)
    train_sources: List[Tuple[str, int]] = [
        (train_str, g) for g in range(pf_train.num_row_groups)
    ]
    if include_valid:
        pf_valid = pq.ParquetFile(valid_str)
        held_out_set = set(held_out_groups)
        valid_sources = [
            (valid_str, g) for g in range(pf_valid.num_row_groups) if g not in held_out_set
        ]
        train_sources.extend(valid_sources)

    if smoke_test:
        train_sources = train_sources[:batch_size]

    total_seqs = len(train_sources)
    print(f"Total training sequences: {total_seqs}")

    dataset = ParquetRowGroupDataset(train_sources)
    use_workers = 0 if smoke_test else num_workers
    train_loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=use_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(use_workers > 0),
        prefetch_factor=2 if use_workers > 0 else None,
        drop_last=False,
    )

    model = ResConnectomeAuxiliaryGRU(
        raw_input_dim=112,
        hidden_dim=hidden_dim,
        head_dim=head_dim,
        output_dim=2,
        dropout=dropout,
        n_mixtures=n_mixtures,
        train_mdn_blend=train_mdn_blend,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Mixture-Density Highway ResGRU parameters: {n_params:,}")

    pos_weight_tensor = torch.tensor([pos_weight_0, pos_weight_1], device=device, dtype=torch.float32)

    def chunk_forward_and_loss(
        x_chunk_raw: torch.Tensor,
        prev_x: torch.Tensor,
        ema_state: torch.Tensor,
        y_chunk: torch.Tensor,
        m_chunk: torch.Tensor,
        h0: torch.Tensor,
        h1: torch.Tensor,
    ):
        stream_chunk, next_prev_x, next_ema_state = compute_chunk_stream_features(
            x_chunk_raw, prev_x, ema_state, EMA_ALPHA_FEAT
        )
        (
            pred_chunk, p_logits, delta_chunk, mix_logits, mix_means, mix_log_scales,
            mdn_pred_chunk, direct_pred_chunk, next_h0, next_h1,
        ) = model.forward_from_stream_features(stream_chunk, h0, h1)
        tot_loss, _, _, _, _, _, l_corr = auxiliary_mdn_jump_loss(
            pred_chunk,
            direct_pred_chunk,
            p_logits,
            delta_chunk,
            mix_logits,
            mix_means,
            mix_log_scales,
            y_chunk,
            m_chunk,
            pos_weight=pos_weight_tensor,
            lambda_mdn=lambda_mdn,
            lambda_direct=lambda_direct,
            lambda_jump=lambda_jump,
            lambda_delta=lambda_delta,
            lambda_step=lambda_step,
            lambda_corr=lambda_corr,
            lambda_antisym=lambda_antisym,
            tau=tau,
            huber_delta=huber_delta,
            weighted_level=weighted_level,
            transition_level_boost=transition_level_boost,
            target0_loss_weight=target0_loss_weight,
            target1_loss_weight=target1_loss_weight,
        )
        return tot_loss, l_corr, next_prev_x, next_ema_state, next_h0, next_h1

    if use_compile and hasattr(torch, "compile"):
        compiled_chunk_step = torch.compile(chunk_forward_and_loss, mode="default", dynamic=False)
    else:
        compiled_chunk_step = chunk_forward_and_loss

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=(device.type == "cuda"),
    )

    batches_per_epoch = len(train_loader)
    chunks_per_seq = SEQUENCE_LENGTH // chunk_len
    total_steps = epochs * batches_per_epoch * chunks_per_seq
    warmup_steps = int(total_steps * 0.05)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * (1.0 - 0.03) + 0.03

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=0.999)

    best_blend_wp = -float("inf")
    best_significant_blend_wp = -float("inf")
    best_calibrated_wp = -float("inf")
    epochs_without_improvement = 0
    global_step = 0

    scored_mask_np = np.ones(SEQUENCE_LENGTH, dtype=bool)
    scored_mask_np[:WARMUP] = False
    need_mask = torch.from_numpy(scored_mask_np).to(device)

    val_model = copy.deepcopy(model).to(device)
    val_forward_fn = (
        torch.compile(val_model.forward_from_stream_features, mode="default", dynamic=False)
        if (use_compile and hasattr(torch, "compile"))
        else val_model.forward_from_stream_features
    )

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()

        epoch_loss_gpu = torch.zeros((), device=device)
        epoch_corr_gpu = torch.zeros((), device=device)
        n_batches = 0

        for feats_cpu, targs_cpu in train_loader:
            actual_B = feats_cpu.shape[0]
            feats_b = feats_cpu.to(device, non_blocking=True)
            targs_b = targs_cpu.to(device, non_blocking=True)

            if actual_B < batch_size:
                pad_b = batch_size - actual_B
                feats_b = F.pad(feats_b, (0, 0, 0, 0, 0, pad_b))
                targs_b = F.pad(targs_b, (0, 0, 0, 0, 0, pad_b))
                batch_valid_mask = torch.arange(batch_size, device=device).unsqueeze(1) < actual_B
            else:
                batch_valid_mask = None

            h0 = torch.zeros(1, batch_size, hidden_dim, device=device)
            h1 = torch.zeros(1, batch_size, hidden_dim, device=device)
            prev_x = feats_b[:, 0:1, :]
            ema_state = feats_b[:, 0:1, :]

            batch_tot_loss = torch.zeros((), device=device)
            batch_tot_corr = torch.zeros((), device=device)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk_raw = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(batch_size, -1)
                if batch_valid_mask is not None:
                    m_chunk = m_chunk & batch_valid_mask

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    tot_loss, l_corr, next_prev_x, next_ema_state, next_h0, next_h1 = (
                        compiled_chunk_step(
                            x_chunk_raw, prev_x, ema_state, y_chunk, m_chunk, h0, h1
                        )
                    )

                scaler.scale(tot_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                if scale_before <= scale_after:
                    scheduler.step()

                ema.update(model, global_step)
                global_step += 1

                prev_x = next_prev_x.detach()
                ema_state = next_ema_state.detach()
                h0 = next_h0.detach()
                h1 = next_h1.detach()
                batch_tot_loss += tot_loss.detach()
                batch_tot_corr += l_corr.detach()

            n_batches += 1
            epoch_loss_gpu += batch_tot_loss / chunks_per_seq
            epoch_corr_gpu += batch_tot_corr / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_loss = (epoch_loss_gpu / n_batches).item()
                avg_corr = (epoch_corr_gpu / n_batches).item()
                assist_vals = torch.tanh(model.delta_assist_scale).detach().cpu().numpy().round(3).squeeze()
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_loss:.4f} (CorrLoss: {avg_corr:.4f}) | "
                    f"JumpAssist: {assist_vals} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        ema.apply_to(val_model)
        val_model.eval()

        (
            raw_wp,
            r0,
            r1,
            full_preds_all,
            full_mdn_all,
            full_direct_all,
            full_probs_all,
            full_deltas_all,
            val_targs_arr,
            val_masks_arr,
        ) = evaluate_model_val(
            val_forward_fn,
            hidden_dim,
            val_feats,
            val_targs,
            val_masks,
            chunk_len=chunk_len,
            val_batch_size=val_batch_size,
            device=device,
        )
        print(f"Raw EMA WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")

        blend_weights_opt, blend_wp, blend_r0, blend_r1 = fit_blend_weights(
            full_mdn_all, full_direct_all, val_targs_arr, val_masks_arr
        )
        blended_preds_all = (
            full_mdn_all * blend_weights_opt.reshape(1, 1, 2)
            + full_direct_all * (1.0 - blend_weights_opt.reshape(1, 1, 2))
        ).astype(np.float32, copy=False)
        print(
            f"Validation-tuned blend raw WP: {blend_wp:.6f} "
            f"(t0: {blend_r0:.6f}, t1: {blend_r1:.6f}) | "
            f"MDN weights: t0={blend_weights_opt[0]:.2f}, t1={blend_weights_opt[1]:.2f}"
        )

        report_branch_ablation(
            full_mdn_all, full_direct_all, full_probs_all, full_deltas_all,
            val_targs_arr, val_masks_arr,
        )

        # Diagnostic-only WP split. This does not participate in model selection;
        # it indicates whether the intervention helps actual transition samples.
        val_targets_clipped = np.clip(val_targs_arr, -2.0, 2.0)
        jump_events = np.zeros_like(val_targets_clipped, dtype=bool)
        jump_events[:, 1:, :] = (
            np.abs(val_targets_clipped[:, 1:, :] - val_targets_clipped[:, :-1, :]) > tau
        )
        for target_idx, target_name in enumerate(("t0", "t1")):
            target_values = val_targs_arr[:, :, target_idx]
            pred_values = blended_preds_all[:, :, target_idx]
            valid_values = val_masks_arr
            for regime_name, regime_mask in (
                ("jump", jump_events[:, :, target_idx]),
                ("hold", ~jump_events[:, :, target_idx]),
            ):
                selected = valid_values & regime_mask
                selected_count = int(selected.sum())
                if selected_count >= 2:
                    regime_wp = weighted_pearson(
                        target_values[selected], pred_values[selected]
                    )
                else:
                    regime_wp = float("nan")
                print(
                    f"  {target_name} {regime_name}-step WP: {regime_wp:.6f} "
                    f"(n={selected_count:,})"
                )
        (
            cal_matrix_opt,
            beta_opt,
            br_opt,
            jg_opt,
            th_opt,
            dg_opt,
            cal_wp,
            cal_r0,
            cal_r1,
        ) = fit_calibration_and_filter(
            blended_preds_all, full_probs_all, full_deltas_all, val_targs_arr, val_masks_arr
        )
        alpha_opt = np.diag(cal_matrix_opt)
        gamma_opt = np.array([cal_matrix_opt[1, 0], cal_matrix_opt[0, 1]], dtype=np.float32)
        print(
            f"Calibrated (2x2) + Corrected Predictor-Corrector Jump-Filtered WP: {cal_wp:.6f}\n"
            f"  t0: {cal_r0:.6f} [alpha={alpha_opt[0]:.2f}, cross={gamma_opt[0]:.2f}, base_rate={br_opt[0]:.3f}, theta={th_opt[0]:.2f}, delta_gain={dg_opt[0]:.2f}]\n"
            f"  t1: {cal_r1:.6f} [alpha={alpha_opt[1]:.2f}, cross={gamma_opt[1]:.2f}, base_rate={br_opt[1]:.3f}, theta={th_opt[1]:.2f}, delta_gain={dg_opt[1]:.2f}]\n"
            f"  MDN blend weights: t0={blend_weights_opt[0]:.2f}, t1={blend_weights_opt[1]:.2f}"
        )

        # Track improvement using both raw blend WP and calibrated+filtered WP
        finite_blend = bool(np.isfinite(blend_wp) and np.isfinite(cal_wp))
        is_new_best = finite_blend and (cal_wp > best_calibrated_wp or blend_wp > best_blend_wp)
        is_significant_improvement = finite_blend and (
            (cal_wp > best_calibrated_wp + early_stopping_min_delta)
            or (blend_wp > best_significant_blend_wp + early_stopping_min_delta)
        )

        if is_new_best:
            previous_best_cal = best_calibrated_wp
            best_blend_wp = max(best_blend_wp, float(blend_wp))
            best_calibrated_wp = max(best_calibrated_wp, float(cal_wp))
            ckpt_path = art_dir / "mdn_resgru_transition_weighted_best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": val_model.state_dict(),
                    "blend_wp": float(blend_wp),
                    "cal_wp": float(cal_wp),
                    "best_calibrated_wp_seen": best_calibrated_wp,
                    "blend_weights": blend_weights_opt,
                    "cal_matrix": cal_matrix_opt,
                    "alpha": alpha_opt,
                    "gamma": gamma_opt,
                    "beta": beta_opt,
                    "base_rates": br_opt,
                    "jump_gains": jg_opt,
                    "thetas": th_opt,
                    "delta_gains": dg_opt,
                    "target0_loss_weight": target0_loss_weight,
                    "target1_loss_weight": target1_loss_weight,
                    "transition_level_boost": transition_level_boost,
                },
                ckpt_path,
            )
            export_model_cpu = copy.deepcopy(val_model).cpu()
            export_submission_package(
                export_model_cpu,
                blend_weights_opt,
                cal_matrix_opt,
                beta_opt,
                br_opt,
                jg_opt,
                th_opt,
                dg_opt,
                output_zip_path=Path("submission_mdn_resgru_transition_weighted.zip"),
                artifacts_dir=art_dir,
            )
            del export_model_cpu
            print(
                f"New best validation score (Cal WP: {best_calibrated_wp:.6f}, prev: {previous_best_cal:.6f} | "
                f"Blend WP: {blend_wp:.6f}); saved checkpoint and submission."
            )

        if is_significant_improvement:
            best_significant_blend_wp = max(best_significant_blend_wp, float(blend_wp))
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            print(
                f"No significant WP improvement beyond min_delta={early_stopping_min_delta:.5f}; "
                f"best cal WP={best_calibrated_wp:.6f}, patience "
                f"{epochs_without_improvement}/{early_stopping_patience if early_stopping_patience > 0 else 'disabled'}."
            )

        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            print(
                f"Early stopping at epoch {epoch}: validation WP did not improve by at least "
                f"{early_stopping_min_delta:.5f} for {early_stopping_patience} consecutive "
                f"validation epochs. Best calibrated WP={best_calibrated_wp:.6f}."
            )
            break


def main():
    default_workers = min(4, os.cpu_count() or 2)
    parser = argparse.ArgumentParser(
        description="Train a quantile-anchored MDN Highway ResGRU with transition-weighted level loss"
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--val-batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=default_workers)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-mdn", type=float, default=0.25)
    parser.add_argument("--lambda-direct", type=float, default=0.20)
    parser.add_argument("--n-mixtures", type=int, default=7)
    parser.add_argument(
        "--hidden-dim",
        type=int,
        default=96,
        help="GRU hidden size per layer; smaller values reduce CPU inference cost",
    )
    parser.add_argument("--head-dim", type=int, default=64, help="Single fused output-head width")
    parser.add_argument(
        "--train-mdn-blend",
        type=float,
        default=0.75,
        help="MDN fraction used in the training blend; validation later tunes each target independently",
    )
    parser.add_argument(
        "--target0-loss-weight",
        type=float,
        default=1.20,
        help="Relative training-loss multiplier for target t0",
    )
    parser.add_argument(
        "--target1-loss-weight",
        type=float,
        default=1.00,
        help="Relative training-loss multiplier for target t1",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=3,
        help="Stop after this many validation epochs without WP improvement; 0 disables",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=1e-4,
        help="Minimum WP improvement required to reset patience",
    )
    parser.add_argument("--lambda-jump", type=float, default=0.06)
    parser.add_argument("--lambda-delta", type=float, default=0.08)
    parser.add_argument("--lambda-step", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.20)
    parser.add_argument("--lambda-antisym", type=float, default=0.15)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument(
        "--transition-level-boost",
        type=float,
        default=1.0,
        help="Extra level-loss weight on destination steps with |y[t]-y[t-1]| > tau; 1.0 means 2x weight, 0 disables",
    )
    parser.add_argument("--pos-weight-0", type=float, default=3.5)
    parser.add_argument("--pos-weight-1", type=float, default=3.5)
    parser.add_argument("--weighted-level", action="store_true", default=True)
    parser.add_argument("--no-weighted-level", dest="weighted_level", action="store_false")
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false", default=True)
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_auxiliary_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        lambda_mdn=args.lambda_mdn,
        lambda_direct=args.lambda_direct,
        n_mixtures=args.n_mixtures,
        hidden_dim=args.hidden_dim,
        head_dim=args.head_dim,
        train_mdn_blend=args.train_mdn_blend,
        target0_loss_weight=args.target0_loss_weight,
        target1_loss_weight=args.target1_loss_weight,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        lambda_jump=args.lambda_jump,
        lambda_delta=args.lambda_delta,
        lambda_step=args.lambda_step,
        lambda_corr=args.lambda_corr,
        lambda_antisym=args.lambda_antisym,
        tau=args.tau,
        huber_delta=args.huber_delta,
        transition_level_boost=args.transition_level_boost,
        pos_weight_0=args.pos_weight_0,
        pos_weight_1=args.pos_weight_1,
        weighted_level=args.weighted_level,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        use_compile=args.use_compile,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()