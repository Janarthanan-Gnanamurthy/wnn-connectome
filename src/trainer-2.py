"""
Training & ONNX Packaging Script for Event-Latched Selective State-Space GRU (EventLatchSSMGRU).

Designed specifically for the Wunder Fund Alpha Connectome Competition (39.4M test rows, 1 vCPU):
  1. Per-Feature Affine Standardization (replaces cross-feature LayerNorm to preserve jump amplitude).
  2. In-Graph Multi-Scale Causal State ([x_t, dx_t, dev_fast_t, dev_slow_t] = 448 dims) computed
     entirely inside ONNX so solution.py performs ZERO NumPy feature engineering in Python.
  3. Pure Stateful Microstructure GRU -> Selective Event-Clocked Regime Latch (r_t = (1-u_t)*r_{t-1} + u_t*r_new)
     that locks predictions flat across 50-150 step plateaus and snaps instantaneously on market shocks.
  4. 64-Bin Non-Uniform Distributional Readout (HL-Gauss) + Anti-Symmetric (t0, t1, t0-t1) Coupling.
  5. Global-Scale Weighted Pearson + Weighted Huber + Step-Transition Loss aligned with is_scored.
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
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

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

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

ALPHA_FAST = 0.20   # ~4.5-step fast microstructure EMA
ALPHA_SLOW = 0.015  # ~66-step slow regime baseline EMA (matches plateau duration)


# ==============================================================================
# 1. Multi-Scale Stream Feature Computation & JIT Event-Latch Scan
# ==============================================================================

def build_nonuniform_support(n_bins: int = 64) -> torch.Tensor:
    """
    sinh-spaced grid in [-2.0, 2.0] with 2.5x denser bin resolution in [-0.8, 0.6]
    where the discrete plateau modes of t0 and t1 are concentrated.
    """
    u = torch.linspace(-1.0, 1.0, n_bins)
    return 2.0 * torch.sinh(1.8 * u) / math.sinh(1.8)


@torch.jit.script
def compute_multiscale_stream_jit(
    x_norm: torch.Tensor,
    alpha_fast: float = 0.20,
    alpha_slow: float = 0.015,
) -> torch.Tensor:
    """
    JIT-compiled causal computation of [x_t, dx_t, x_t - ema_fast_t, x_t - ema_slow_t]
    across sequences (B, T, 112) -> (B, T, 448).
    Identical to the step-by-step recurrence fused inside the ONNX graph.
    """
    B, T, D = x_norm.shape
    dx = torch.zeros_like(x_norm)
    dx[:, 1:, :] = x_norm[:, 1:, :] - x_norm[:, :-1, :]

    ema_f = torch.empty_like(x_norm)
    ema_s = torch.empty_like(x_norm)
    cur_f = x_norm[:, 0, :]
    cur_s = x_norm[:, 0, :]
    ema_f[:, 0, :] = cur_f
    ema_s[:, 0, :] = cur_s

    om_f = 1.0 - alpha_fast
    om_s = 1.0 - alpha_slow
    for t in range(1, T):
        xt = x_norm[:, t, :]
        cur_f = om_f * cur_f + alpha_fast * xt
        cur_s = om_s * cur_s + alpha_slow * xt
        ema_f[:, t, :] = cur_f
        ema_s[:, t, :] = cur_s

    dev_f = x_norm - ema_f
    dev_s = x_norm - ema_s
    return torch.cat([x_norm, dx, dev_f, dev_s], dim=-1)


@torch.jit.script
def event_latch_scan_jit(
    r_cand: torch.Tensor,
    u_gate: torch.Tensor,
    r_init: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    JIT-compiled Selective State-Space Regime Latch scan:
      r_t = (1 - u_t) * r_{t-1} + u_t * r_cand_t
    When u_t -> 0 on plateaus, r_t is held strictly constant across time.
    """
    T = r_cand.size(1)
    out_list: List[torch.Tensor] = []
    cur_r = r_init
    for t in range(T):
        ut = u_gate[:, t, :]
        cur_r = (1.0 - ut) * cur_r + ut * r_cand[:, t, :]
        out_list.append(cur_r)
    return torch.stack(out_list, dim=1), cur_r


# ==============================================================================
# 2. Event-Latched Selective State-Space GRU Architecture
# ==============================================================================

class EventLatchSSMGRU(nn.Module):
    """
    Hierarchical Dual-Clock Architecture for Discontinuous Jump Processes:
      - Per-Feature Affine Standardization + Soft Tanh Clamp (preserves volatility scale)
      - Layer 1: Pure Stateful Microstructure GRU (hidden_dim=160, NO spatial input skip)
      - Layer 2: Selective Event-Clocked Regime Latch (latent_dim=96) that gates state updates
        via a learned co-jump clock u_t = sigmoid(clock_logit) * channel_gate
      - Readout: 64-Bin Distributional Support Head + Shared/Anti-Symmetric Target Coupling
    """
    def __init__(
        self,
        raw_input_dim: int = 112,
        gru_dim: int = 160,
        latch_dim: int = 96,
        n_bins: int = 64,
        temp: float = 0.65,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.raw_input_dim = raw_input_dim
        self.stream_dim = raw_input_dim * 4  # [x, dx, dev_fast, dev_slow] = 448
        self.gru_dim = gru_dim
        self.latch_dim = latch_dim
        self.n_bins = n_bins
        self.temp = temp

        # Per-feature normalization buffers (populated from training set before training)
        self.register_buffer("feat_mean", torch.zeros(1, 1, raw_input_dim))
        self.register_buffer("feat_inv_std", torch.ones(1, 1, raw_input_dim))
        self.register_buffer("support", build_nonuniform_support(n_bins))

        # 1. Multi-scale stream encoder (no cross-feature LayerNorm!)
        self.input_proj = nn.Sequential(
            nn.Linear(self.stream_dim, gru_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(gru_dim, gru_dim),
        )

        # 2. Layer 1: Pure Stateful Microstructure GRU (strictly recurrent, no spatial bypass)
        self.gru1 = nn.GRU(gru_dim, gru_dim, batch_first=True)
        self.gru2 = nn.GRU(gru_dim, latch_dim, batch_first=True)

        # 3. Selective Event-Clocked Regime Latch
        # Takes [h1_t (160), h2_t (96), |dx_t| summary (32)] to decide IF a regime jump occurred
        self.shock_proj = nn.Sequential(
            nn.Linear(raw_input_dim * 2, 32),
            nn.SiLU(),
        )
        self.cand_proj = nn.Sequential(
            nn.Linear(gru_dim + latch_dim, latch_dim),
            nn.SiLU(),
            nn.Linear(latch_dim, latch_dim),
        )
        # Factorized gate: 2 event clocks (for t0/t1 regimes) + latch_dim selective update gates
        self.clock_head = nn.Linear(gru_dim + latch_dim + 32, 2)
        self.selective_gate = nn.Linear(gru_dim + latch_dim + 32, latch_dim)
        nn.init.constant_(self.clock_head.bias, -2.4)      # Default to holding plateau state
        nn.init.constant_(self.selective_gate.bias, -1.0)

        # 4. Discrete 64-Bin Distributional Readout over 3 coupled modes: [t0, t1, 0.5*(t0 - t1)]
        self.dist_head = nn.Sequential(
            nn.Linear(latch_dim, latch_dim),
            nn.SiLU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(latch_dim, 3 * n_bins),
        )
        # Continuous residual refinement from latched state
        self.cont_head = nn.Linear(latch_dim, 2)
        nn.init.zeros_(self.cont_head.weight)
        nn.init.zeros_(self.cont_head.bias)

    def normalize_raw(self, x_raw: torch.Tensor) -> torch.Tensor:
        z = (x_raw - self.feat_mean) * self.feat_inv_std
        return 5.0 * torch.tanh(z * 0.2)

    def _decode_from_latched_state(
        self, r_latched: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decodes [t0, t1] from the latched regime state r_latched (B, T, latch_dim)
        using 64-bin distributional expectation + anti-symmetric spread coupling.
        """
        B, T, _ = r_latched.shape
        logits_3 = self.dist_head(r_latched).view(B, T, 3, self.n_bins)
        probs_3 = F.softmax(logits_3 / self.temp, dim=-1)
        modes = torch.sum(probs_3 * self.support.view(1, 1, 1, -1), dim=-1)  # (B, T, 3)

        y0_raw = modes[..., 0]
        y1_raw = modes[..., 1]
        spread = modes[..., 2]  # models 0.5 * (t0 - t1)

        # Couple direct predictions with anti-symmetric spread mode + continuous refinement
        cont = self.cont_head(r_latched)
        y0 = 0.75 * y0_raw + 0.25 * (y1_raw + 2.0 * spread) + 0.10 * cont[..., 0]
        y1 = 0.75 * y1_raw + 0.25 * (y0_raw - 2.0 * spread) + 0.10 * cont[..., 1]
        y_pred = torch.stack([y0, y1], dim=-1)
        return y_pred, logits_3[..., :2, :]

    def forward_chunk(
        self,
        stream_features: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        r_prev: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Forward pass over a sequence chunk (B, T, 448).
        Returns (y_pred, dist_logits, clock_logits, next_h1, next_h2, next_r).
        """
        dx_dev = stream_features[..., 112:336]  # [dx_t, dev_fast_t]
        shock_emb = self.shock_proj(dx_dev.abs())

        inp = self.input_proj(stream_features)
        out1, next_h1 = self.gru1(inp, h1)
        out2, next_h2 = self.gru2(out1, h2)

        joint = torch.cat([out1, out2], dim=-1)
        joint_shock = torch.cat([joint, shock_emb], dim=-1)

        r_cand = self.cand_proj(joint) + out2
        clock_logits = self.clock_head(joint_shock)  # (B, T, 2)
        clock_prob = torch.sigmoid(clock_logits).max(dim=-1, keepdim=True).values  # Shared event clock
        sel_prob = torch.sigmoid(self.selective_gate(joint_shock))

        # Effective update gate: min leak 0.003 + event-clocked selective gate
        u_gate = 0.003 + 0.997 * (clock_prob * sel_prob)
        r_latched, next_r = event_latch_scan_jit(r_cand, u_gate, r_prev)

        y_pred, dist_logits = self._decode_from_latched_state(r_latched)
        return y_pred, dist_logits, clock_logits, next_h1, next_h2, next_r

    def forward_single_step_fused(
        self,
        raw_x: torch.Tensor,       # (1, 1, 112)
        packed_state: torch.Tensor # (1, 1, 690) = [prev_x(112), ema_f(112), ema_s(112), h1(160), h2(96), r(96), prev_y(2)]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step forward pass used by ONNX export. Computes feature normalization,
        multi-scale EMAs, dual GRUs, and event-clocked regime latch inside ONE graph.
        """
        x_norm = self.normalize_raw(raw_x)

        prev_x = packed_state[:, :, :112]
        ema_f = packed_state[:, :, 112:224]
        ema_s = packed_state[:, :, 224:336]
        h1 = packed_state[:, :, 336:496]
        h2 = packed_state[:, :, 496:592]
        r_prev = packed_state[:, :, 592:688]

        # Detect step 0 reset (when packed_state is all zeros, initialize prev_x/ema_f/ema_s to x_norm)
        is_init = (packed_state.abs().sum(dim=-1, keepdim=True) < 1e-12).to(x_norm.dtype)
        prev_x_eff = is_init * x_norm + (1.0 - is_init) * prev_x
        ema_f_prev = is_init * x_norm + (1.0 - is_init) * ema_f
        ema_s_prev = is_init * x_norm + (1.0 - is_init) * ema_s

        dx = x_norm - prev_x_eff
        next_ema_f = (1.0 - ALPHA_FAST) * ema_f_prev + ALPHA_FAST * x_norm
        next_ema_s = (1.0 - ALPHA_SLOW) * ema_s_prev + ALPHA_SLOW * x_norm

        dev_f = x_norm - next_ema_f
        dev_s = x_norm - next_ema_s
        stream_f = torch.cat([x_norm, dx, dev_f, dev_s], dim=-1)

        dx_dev = torch.cat([dx, dev_f], dim=-1)
        shock_emb = self.shock_proj(dx_dev.abs())

        inp = self.input_proj(stream_f)
        out1, next_h1 = self.gru1(inp, h1)
        out2, next_h2 = self.gru2(out1, h2)

        joint = torch.cat([out1, out2], dim=-1)
        joint_shock = torch.cat([joint, shock_emb], dim=-1)

        r_cand = self.cand_proj(joint) + out2
        clock_logits = self.clock_head(joint_shock)
        clock_prob = torch.sigmoid(clock_logits).max(dim=-1, keepdim=True).values
        sel_prob = torch.sigmoid(self.selective_gate(joint_shock))

        u_gate = 0.003 + 0.997 * (clock_prob * sel_prob)
        next_r = (1.0 - u_gate) * r_prev + u_gate * r_cand

        y_pred, _ = self._decode_from_latched_state(next_r)
        next_state_core = torch.cat(
            [x_norm, next_ema_f, next_ema_s, next_h1, next_h2, next_r], dim=-1
        )
        return y_pred, torch.sigmoid(clock_logits), next_state_core


class FusedStepONNXWrapper(nn.Module):
    """
    Self-contained 2-Input / 2-Output ONNX inference graph:
      Inputs:  raw_x (1, 1, 112), packed_state (1, 1, 690)
      Outputs: prediction (1, 1, 2), next_packed_state (1, 1, 690)
    Includes post-tuned dead-zone plateau filter & affine calibration.
    """
    def __init__(
        self,
        model: EventLatchSSMGRU,
        alpha: np.ndarray,
        beta: np.ndarray,
        base_rates: np.ndarray,
        jump_gains: np.ndarray,
        dead_zones: np.ndarray,
    ):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        def _buf(arr: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(arr.astype(np.float32)).reshape(1, 1, 2)

        self.register_buffer("cal_alpha", _buf(alpha))
        self.register_buffer("cal_beta", _buf(beta))
        self.register_buffer("base_rates", _buf(base_rates))
        self.register_buffer("jump_gains", _buf(jump_gains))
        self.register_buffer("dead_zones", _buf(dead_zones))

    def forward(
        self, raw_x: torch.Tensor, packed_state: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prev_y = packed_state[:, :, 688:690]
        is_init = (packed_state.abs().sum(dim=-1, keepdim=True) < 1e-12).to(raw_x.dtype)

        y_raw, p_prob, next_state_core = self.model.forward_single_step_fused(
            raw_x, packed_state
        )

        active_p = F.relu(p_prob - self.dead_zones) / torch.clamp(1.0 - self.dead_zones, min=1e-6)
        g = torch.clamp(self.base_rates + self.jump_gains * active_p, 0.0, 1.0)
        g_eff = is_init + (1.0 - is_init) * g

        next_y = (1.0 - g_eff) * prev_y + g_eff * y_raw
        calibrated_pred = torch.clamp(next_y * self.cal_alpha + self.cal_beta, -2.0, 2.0)

        next_packed_state = torch.cat([next_state_core, next_y], dim=-1)
        return calibrated_pred, next_packed_state


# ==============================================================================
# 3. Global-Scale Weighted Pearson + HL-Gauss + Step-Transition Loss
# ==============================================================================

def compute_event_latch_loss(
    pred: torch.Tensor,          # (B, T, 2)
    dist_logits: torch.Tensor,   # (B, T, 2, K)
    clock_logits: torch.Tensor,  # (B, T, 2)
    target: torch.Tensor,        # (B, T, 2)
    support: torch.Tensor,       # (K,)
    scored_mask: torch.Tensor,   # (B, T) exact is_scored & need_prediction mask
    valid_mask: torch.Tensor,    # (B, T) all post-warmup steps (step >= 99)
    tau: float = 0.03,
    sigma_hl: float = 0.04,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, dict]:
    target_clip = target.clamp(-2.0, 2.0)

    # Combine exact scored mask (high weight) with general post-warmup mask (0.25 weight)
    # so the recurrent state gets dense supervision while prioritizing official scored steps
    m_scored = scored_mask.unsqueeze(-1).to(pred.dtype)
    m_valid = valid_mask.unsqueeze(-1).to(pred.dtype)
    m_blend = torch.maximum(m_scored, 0.25 * m_valid)

    # 1. Batch-Pooled Global Weighted Pearson Loss (pooled across all B*T steps, NOT per-sequence!)
    w_corr = target_clip.abs() * m_blend
    loss_corr_list = []
    for j in range(2):
        w_j = w_corr[..., j]
        W_j = w_j.sum().clamp_min(eps)
        y_j = target_clip[..., j]
        p_j = pred[..., j]

        y_mean = (w_j * y_j).sum() / W_j
        p_mean = (w_j * p_j).sum() / W_j
        y_c = y_j - y_mean
        p_c = p_j - p_mean

        cov = (w_j * p_c * y_c).sum()
        var_p = (w_j * p_c.square()).sum()
        var_y = (w_j * y_c.square()).sum()
        corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
        loss_corr_list.append(1.0 - corr)
    loss_corr = 0.5 * (loss_corr_list[0] + loss_corr_list[1])

    # 2. Scale-Locking Weighted + Unweighted Huber Loss (locks global amplitude & zero-point!)
    # Because Pearson correlation is scale-invariant, we lock the scale of pred to target_clip
    huber_raw = F.huber_loss(pred, target_clip, delta=0.5, reduction="none")
    w_scale = (0.5 + 0.5 * target_clip.abs()) * m_blend
    loss_huber = (huber_raw * w_scale).sum() / w_scale.sum().clamp_min(eps)

    # 3. HL-Gauss Categorical Distribution Loss over 64 non-uniform bins
    diff_bins = target_clip.unsqueeze(-1) - support.view(1, 1, 1, -1)
    target_probs = F.softmax(-0.5 * (diff_bins / sigma_hl).square(), dim=-1)
    log_pred_probs = F.log_softmax(dist_logits, dim=-1)
    ce_bins = -(target_probs * log_pred_probs).sum(dim=-1)
    loss_dist = (ce_bins * m_blend).sum() / (m_blend.sum().clamp_min(eps) * 2.0)

    # 4. Discontinuous Step-Transition & Non-Jump Plateau Flatness Loss
    dy_true = target_clip[:, 1:] - target_clip[:, :-1]
    dy_pred = pred[:, 1:] - pred[:, :-1]
    adj_m = (valid_mask[:, 1:] & valid_mask[:, :-1]).unsqueeze(-1).to(pred.dtype)

    q_jump = (dy_true.abs() > tau).to(pred.dtype)
    pw = torch.tensor([2.5, 2.5], device=pred.device, dtype=pred.dtype)
    bce_clock = F.binary_cross_entropy_with_logits(
        clock_logits[:, 1:], q_jump, pos_weight=pw, reduction="none"
    )
    loss_clock = (bce_clock * adj_m).sum() / (adj_m.sum().clamp_min(eps) * 2.0)

    # Explicitly force dy_pred == 0 on flat plateaus and dy_pred == dy_true on jumps
    non_jump_m = (1.0 - q_jump) * adj_m
    loss_plateau_tv = (dy_pred.abs() * non_jump_m).sum() / (non_jump_m.sum().clamp_min(eps) * 2.0)

    jump_m = q_jump * adj_m
    loss_step_jump = (F.huber_loss(dy_pred, dy_true, delta=0.5, reduction="none") * jump_m).sum() / (
        jump_m.sum().clamp_min(eps) * 2.0
    )

    total_loss = (
        1.00 * loss_corr
        + 0.45 * loss_huber
        + 0.25 * loss_dist
        + 0.20 * loss_plateau_tv
        + 0.15 * loss_step_jump
        + 0.05 * loss_clock
    )
    return total_loss, {
        "corr": loss_corr.item(),
        "huber": loss_huber.item(),
        "dist": loss_dist.item(),
        "tv": loss_plateau_tv.item(),
    }


# ==============================================================================
# 4. Data Loading, Feature Statistics & Validation Utilities
# ==============================================================================

def read_sequence(
    pf: pq.ParquetFile,
    group: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Reads features, targets, exact official scoring mask (is_scored & need_prediction),
    and general post-warmup mask (need_prediction).
    """
    table = pf.read_row_group(group, use_threads=False)
    _, _ = validate_sequence(table)

    features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

    col_names = set(table.column_names)
    if "need_prediction" in col_names:
        need_pred = table["need_prediction"].to_numpy().astype(bool)
    else:
        need_pred = np.arange(SEQUENCE_LENGTH) >= min(WARMUP, 99)

    if "is_scored" in col_names:
        is_scored = table["is_scored"].to_numpy().astype(bool) & need_pred
    else:
        is_scored = need_pred.copy()

    return features, targets, is_scored, need_pred


def compute_dataset_feature_stats(
    pf: pq.ParquetFile, n_sample_seqs: int = 128, seed: int = 42
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Computes per-feature mean and inverse std across a random subset of training sequences.
    """
    rng = random.Random(seed)
    indices = sorted(rng.sample(range(pf.num_row_groups), min(n_sample_seqs, pf.num_row_groups)))
    sum_x = np.zeros(112, dtype=np.float64)
    sum_x2 = np.zeros(112, dtype=np.float64)
    count = 0

    for g in indices:
        table = pf.read_row_group(g, columns=list(FEATURE_COLUMNS), use_threads=False)
        f = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float64)
        sum_x += f.sum(axis=0)
        sum_x2 += np.square(f).sum(axis=0)
        count += f.shape[0]

    mean = sum_x / max(1, count)
    var = np.maximum(sum_x2 / max(1, count) - np.square(mean), 1e-6)
    inv_std = 1.0 / np.sqrt(var)
    return (
        torch.from_numpy(mean.astype(np.float32)).view(1, 1, 112),
        torch.from_numpy(inv_std.astype(np.float32)).view(1, 1, 112),
    )


def load_cached_validation(
    valid_parquet_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    pf = pq.ParquetFile(str(valid_parquet_path))
    num_groups = pf.num_row_groups
    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(num_groups), min(n_seqs, num_groups)))

    val_feats, val_targs, val_masks = [], [], []
    for g_idx in sampled_indices:
        f, t, m_scored, _ = read_sequence(pf, g_idx)
        val_feats.append(f)
        val_targs.append(t)
        val_masks.append(m_scored)

    return val_feats, val_targs, val_masks, sampled_indices


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.shadow = {
            name: param.clone().detach().cpu()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        cur_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(cur_decay).add_(
                    param.detach().cpu(), alpha=1.0 - cur_decay
                )

    def apply_to(self, model: nn.Module):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name].to(param.device))


# ==============================================================================
# 5. Validation & Dead-Zone Sample-and-Hold Filter Tuning
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: EventLatchSSMGRU,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 2000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, List[np.ndarray], List[np.ndarray]]:
    model.eval()
    seq_preds_list, seq_probs_list = [], []
    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h1 = torch.zeros(1, 1, model.gru_dim, device=device)
        h2 = torch.zeros(1, 1, model.latch_dim, device=device)
        r_prev = torch.zeros(1, model.latch_dim, device=device)

        f_tensor = torch.from_numpy(feats).unsqueeze(0).to(device)
        x_norm = model.normalize_raw(f_tensor)
        stream_f = compute_multiscale_stream_jit(x_norm, ALPHA_FAST, ALPHA_SLOW)

        seq_preds, seq_probs = [], []
        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            y_c, _, clock_c, h1, h2, r_prev = model.forward_chunk(
                stream_f[:, s:e], h1, h2, r_prev
            )
            seq_preds.append(y_c.squeeze(0).cpu().numpy())
            seq_probs.append(torch.sigmoid(clock_c).squeeze(0).cpu().numpy())

        full_pred = np.vstack(seq_preds)
        full_prob = np.vstack(seq_probs)
        seq_preds_list.append(full_pred)
        seq_probs_list.append(full_prob)

        valid_idx = np.where(mask)[0]
        if len(valid_idx) > 0:
            all_preds_0.append(full_pred[valid_idx, 0])
            all_targs_0.append(targets[valid_idx, 0])
            all_preds_1.append(full_pred[valid_idx, 1])
            all_targs_1.append(targets[valid_idx, 1])

    p0 = np.concatenate(all_preds_0)
    t0 = np.concatenate(all_targs_0)
    p1 = np.concatenate(all_preds_1)
    t1 = np.concatenate(all_targs_1)

    r0 = weighted_pearson(t0, np.clip(p0, -2.0, 2.0))
    r1 = weighted_pearson(t1, np.clip(p1, -2.0, 2.0))
    wp = 0.5 * (r0 + r1)
    return wp, r0, r1, seq_preds_list, seq_probs_list


def apply_deadzone_filter_seq(
    preds: np.ndarray,
    probs: np.ndarray,
    base_rate: float,
    jump_gain: float,
    dead_zone: float,
    target_idx: int,
) -> np.ndarray:
    y_raw = preds[:, target_idx]
    if base_rate >= 0.999 and dead_zone <= 0.0:
        return y_raw.copy()

    p_j = probs[:, target_idx]
    active_p = np.maximum(p_j - dead_zone, 0.0) / max(1.0 - dead_zone, 1e-6)
    g = np.clip(base_rate + jump_gain * active_p, 0.0, 1.0)

    out = np.empty_like(y_raw)
    cur = float(y_raw[0])
    out[0] = cur
    for t in range(1, len(y_raw)):
        gt = float(g[t])
        cur = (1.0 - gt) * cur + gt * float(y_raw[t])
        out[t] = cur
    return out


def fit_calibration_and_filter(
    seq_preds_list: List[np.ndarray],
    seq_probs_list: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_base_rates = [1.0, 1.0]
    best_jump_gains = [0.0, 0.0]
    best_dead_zones = [0.0, 0.0]
    best_rs = []

    targs_cat = [
        np.concatenate([t[m, 0] for t, m in zip(val_targs, val_masks)]),
        np.concatenate([t[m, 1] for t, m in zip(val_targs, val_masks)]),
    ]

    filter_candidates = [
        (1.000, 0.00, 0.00),  # Direct output from internal Event-Latch SSM
        (0.050, 0.90, 0.12),  # Secondary dead-zone smoothing (20-step hold)
        (0.020, 0.95, 0.15),  # Secondary dead-zone smoothing (50-step hold)
        (0.008, 1.00, 0.18),  # Secondary dead-zone smoothing (125-step hold)
    ]

    for j in range(2):
        t_j = targs_cat[j]
        best_r = -1.0
        best_a, best_b = 1.0, 0.0
        best_br, best_jg, best_dz = 1.0, 0.0, 0.0

        for br, jg, dz in filter_candidates:
            filt_chunks = [
                apply_deadzone_filter_seq(p, pr, br, jg, dz, j)[m]
                for p, pr, m in zip(seq_preds_list, seq_probs_list, val_masks)
            ]
            p_j = np.concatenate(filt_chunks)

            cur_a, cur_b = 1.0, 0.0
            cur_r = weighted_pearson(t_j, np.clip(p_j, -2.0, 2.0))

            for a_cand in np.linspace(0.75, 1.65, 37):
                r_cand = weighted_pearson(t_j, np.clip(p_j * a_cand + cur_b, -2.0, 2.0))
                if r_cand > cur_r:
                    cur_r = r_cand
                    cur_a = float(a_cand)

            for b_cand in np.linspace(-0.15, 0.15, 31):
                r_cand = weighted_pearson(t_j, np.clip(p_j * cur_a + b_cand, -2.0, 2.0))
                if r_cand > cur_r:
                    cur_r = r_cand
                    cur_b = float(b_cand)

            if cur_r > best_r:
                best_r = cur_r
                best_a, best_b = cur_a, cur_b
                best_br, best_jg, best_dz = br, jg, dz

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_base_rates[j] = best_br
        best_jump_gains[j] = best_jg
        best_dead_zones[j] = best_dz
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
        np.array(best_base_rates, dtype=np.float32),
        np.array(best_jump_gains, dtype=np.float32),
        np.array(best_dead_zones, dtype=np.float32),
        cal_wp,
        best_rs[0],
        best_rs[1],
    )


# ==============================================================================
# 6. Zero-Python-Math ONNX Export & Packaging (39.4M Test Rows Ready)
# ==============================================================================

def export_submission_package(
    model: EventLatchSSMGRU,
    alpha: np.ndarray,
    beta: np.ndarray,
    base_rates: np.ndarray,
    jump_gains: np.ndarray,
    dead_zones: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    wrapper = FusedStepONNXWrapper(
        model, alpha, beta, base_rates, jump_gains, dead_zones
    ).eval()

    dummy_raw_x = torch.zeros(1, 1, 112, dtype=torch.float32)
    dummy_state = torch.zeros(1, 1, 690, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_raw_x, dummy_state),
        str(onnx_file),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["raw_x", "packed_state"],
        output_names=["prediction", "next_packed_state"],
    )

    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(
        str(onnx_file), sess_options=options, providers=["CPUExecutionProvider"]
    )
    ort_inputs = {
        "raw_x": np.zeros((1, 1, 112), dtype=np.float32),
        "packed_state": np.zeros((1, 1, 690), dtype=np.float32),
    }

    for _ in range(100):
        session.run(None, ort_inputs)

    bench_steps = 2000
    t0 = time.time()
    for _ in range(bench_steps):
        session.run(None, ort_inputs)
    us_per_step = ((time.time() - t0) / bench_steps) * 1e6

    solution_code = '''"""
Competition submission for EventLatchSSMGRU.
All feature normalization, multi-scale EMA updates, dual GRUs, and regime latching
are fused inside model.onnx for ultra-fast 1-vCPU execution across 39.4M rows.
"""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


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
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.current_seq_ix = None
        self.previous_step = None
        self.x_buf = np.zeros((1, 1, 112), dtype=np.float32)
        self.packed_state = np.zeros((1, 1, 690), dtype=np.float32)
        self.feed_dict = {
            "raw_x": self.x_buf,
            "packed_state": self.packed_state,
        }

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
            self.packed_state.fill(0.0)
        elif self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")

        self.previous_step = step
        self.x_buf[0, 0] = state
        self.feed_dict["packed_state"] = self.packed_state

        prediction, self.packed_state = self.session.run(None, self.feed_dict)

        if not data_point.need_prediction:
            return None

        return prediction[0, 0]
'''
    sol_file = art_path / "solution.py"
    sol_file.write_text(solution_code, encoding="utf-8")

    zip_dst = Path(output_zip_path)
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sol_file, arcname="solution.py")
        zf.write(onnx_file, arcname="model.onnx")

    zip_mb = zip_dst.stat().st_size / (1024 * 1024)
    est_total_min = (us_per_step * 39.4e6) / 1e6 / 60
    print(f"Single-step Inference Latency: {us_per_step:.2f} microseconds / step")
    print(f"Estimated Full Test Set (39.4M steps) Runtime: {est_total_min:.1f} minutes (Limit: 60m)")
    print(f"Submission ZIP Size: {zip_mb:.2f} MB (Limit: 20.00 MB)")
    print(f"Successfully packaged -> {zip_dst.resolve()}")
    return zip_dst, us_per_step


# ==============================================================================
# 7. Main Training Loop
# ==============================================================================

def train_event_latch_ssmgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_auxiliary",
    epochs: int = 5,
    batch_size: int = 16,
    chunk_len: int = 2000,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    n_bins: int = 64,
    temp: float = 0.65,
    tau: float = 0.03,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 76)
    print(" Alpha Connectome: Event-Latched Selective State-Space GRU (EventLatchSSMGRU)")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Stream: 448 dims (In-Graph Multi-Scale EMA) | Chunk BPTT: {chunk_len} steps")
    print("=" * 76)

    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=n_val_seqs, seed=42
    )

    pf_train = pq.ParquetFile(str(train_path))
    feat_mean, feat_inv_std = compute_dataset_feature_stats(pf_train, n_sample_seqs=128)

    train_sources: List[Tuple[pq.ParquetFile, int]] = [
        (pf_train, g) for g in range(pf_train.num_row_groups)
    ]
    if include_valid:
        pf_valid = pq.ParquetFile(str(valid_path))
        held_out_set = set(held_out_groups)
        valid_sources = [
            (pf_valid, g) for g in range(pf_valid.num_row_groups) if g not in held_out_set
        ]
        train_sources.extend(valid_sources)

    if smoke_test:
        train_sources = train_sources[:batch_size]

    total_seqs = len(train_sources)
    print(f"Total training sequences: {total_seqs}")

    model = EventLatchSSMGRU(
        raw_input_dim=112,
        gru_dim=160,
        latch_dim=96,
        n_bins=n_bins,
        temp=temp,
        dropout=dropout,
    ).to(device)
    model.feat_mean.copy_(feat_mean.to(device))
    model.feat_inv_std.copy_(feat_inv_std.to(device))

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"EventLatchSSMGRU parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    batches_per_epoch = math.ceil(total_seqs / batch_size)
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

    best_val_wp = -1.0
    global_step = 0

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        rng = random.Random(42 + epoch)
        rng.shuffle(train_sources)

        epoch_loss = 0.0
        n_batches = 0

        for b_start in range(0, total_seqs, batch_size):
            b_end = min(b_start + batch_size, total_seqs)
            batch_pairs = train_sources[b_start:b_end]
            B = len(batch_pairs)

            feats_list, targs_list, scored_list, valid_list = [], [], [], []
            for pf, g in batch_pairs:
                f, t, m_sc, m_val = read_sequence(pf, g)
                feats_list.append(f)
                targs_list.append(t)
                scored_list.append(m_sc)
                valid_list.append(m_val)

            feats_b = torch.from_numpy(np.stack(feats_list)).to(device)
            targs_b = torch.from_numpy(np.stack(targs_list)).to(device)
            scored_b = torch.from_numpy(np.stack(scored_list)).to(device)
            valid_b = torch.from_numpy(np.stack(valid_list)).to(device)

            with torch.no_grad():
                x_norm_b = model.normalize_raw(feats_b)
                stream_feats_b = compute_multiscale_stream_jit(x_norm_b, ALPHA_FAST, ALPHA_SLOW)

            h1 = torch.zeros(1, B, model.gru_dim, device=device)
            h2 = torch.zeros(1, B, model.latch_dim, device=device)
            r_prev = torch.zeros(B, model.latch_dim, device=device)

            batch_tot_loss = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = stream_feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                msc_chunk = scored_b[:, s:e]
                mval_chunk = valid_b[:, s:e]

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    y_pred, dist_logits, clock_logits, next_h1, next_h2, next_r = (
                        model.forward_chunk(x_chunk, h1, h2, r_prev)
                    )
                    tot_loss, _ = compute_event_latch_loss(
                        pred=y_pred,
                        dist_logits=dist_logits,
                        clock_logits=clock_logits,
                        target=y_chunk,
                        support=model.support,
                        scored_mask=msc_chunk,
                        valid_mask=mval_chunk,
                        tau=tau,
                    )

                scaler.scale(tot_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scale_before <= scaler.get_scale():
                    scheduler.step()

                ema.update(model, global_step)
                global_step += 1

                h1 = next_h1.detach()
                h2 = next_h2.detach()
                r_prev = next_r.detach()
                batch_tot_loss += tot_loss.item()

            n_batches += 1
            epoch_loss += batch_tot_loss / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {epoch_loss / n_batches:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model)
        ema.apply_to(val_model)
        val_model.to(device)

        raw_wp, r0, r1, seq_preds_list, seq_probs_list = evaluate_model_val(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )
        print(f"Raw Event-Latch EMA WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")

        alpha_opt, beta_opt, br_opt, jg_opt, dz_opt, cal_wp, cal_r0, cal_r1 = (
            fit_calibration_and_filter(seq_preds_list, seq_probs_list, val_targs, val_masks)
        )
        print(
            f"Calibrated + Filtered WP: {cal_wp:.6f} "
            f"(t0: {cal_r0:.6f} [a={alpha_opt[0]:.2f}, br={br_opt[0]:.3f}], "
            f"t1: {cal_r1:.6f} [a={alpha_opt[1]:.2f}, br={br_opt[1]:.3f}])"
        )

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            export_submission_package(
                val_model.cpu(),
                alpha_opt,
                beta_opt,
                br_opt,
                jg_opt,
                dz_opt,
                output_zip_path=Path("submission_resgru_auxiliary.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)


def main():
    parser = argparse.ArgumentParser(description="Train Event-Latched Selective SSM-GRU")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--n-bins", type=int, default=64)
    parser.add_argument("--temp", type=float, default=0.65)
    parser.add_argument("--tau", type=float, default=0.03)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    # Keep legacy CLI flags compatible with existing run scripts
    parser.add_argument("--lambda-jump", type=float, default=0.05)
    parser.add_argument("--lambda-delta", type=float, default=0.20)
    parser.add_argument("--lambda-corr", type=float, default=1.00)
    parser.add_argument("--huber-delta", type=float, default=0.50)
    parser.add_argument("--pos-weight-0", type=float, default=2.5)
    parser.add_argument("--pos-weight-1", type=float, default=2.5)
    parser.add_argument("--weighted-level", action="store_true", default=True)
    parser.add_argument("--no-weighted-level", dest="weighted_level", action="store_false")
    args = parser.parse_args()

    train_event_latch_ssmgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        n_bins=args.n_bins,
        temp=args.temp,
        tau=args.tau,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()