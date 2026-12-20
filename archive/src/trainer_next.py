"""
Low-RAM training script for a latched discrete-grid ResGRU (Experiment D Refactored).
Designed to run comfortably within 16 GB System RAM (< 3 GB peak host memory).

Key Improvements:
  A. Strict Discrete Latch in solution.py and Filter Search:
     - Discrete latch with minimum dwell refractory window (tau in [0.60, 0.95], W in [4, 16]).
     - Exact 0.0 leak during hold periods; only updates when confident changepoint occurs.
  B. Target Grid Quantization:
     - Snaps calibrated predictions to the discrete target comb ticks (derived step_size) before latching.
  C. Cleaned Jump Detector Training:
     - Removed pos_weight=3.5; replaced with Focal Loss (gamma=2.0, alpha=0.25) or unweighted BCE.
     - Keeps P(jump) firmly grounded near 0.0 in stable regimes (~98% of steps).
     - Raised lambda_jump to 0.30 (in [0.20, 0.50]) to prioritize changepoint timing.
     - Removed head_delta: jumping directly to calibrated absolute levels frees up gradient capacity.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import gc
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import List, Optional, Tuple
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
import pyarrow as pa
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

EMA_ALPHA_FEAT = 0.10  # Fast 10-step feature EMA for local baseline deviation


# Optional fast compilation with Numba for validation sweeps
try:
    import numba

    @numba.njit(parallel=True, fastmath=True)
    def _latch_filter_core(
        y_cal: np.ndarray, probs: np.ndarray, threshold: float, min_dwell: int
    ) -> np.ndarray:
        N, T = y_cal.shape
        out = np.empty_like(y_cal)
        for i in numba.prange(N):
            cur = y_cal[i, 0]
            out[i, 0] = cur
            dwell = 0
            for t in range(1, T):
                if probs[i, t] > threshold and dwell >= min_dwell:
                    cur = y_cal[i, t]
                    dwell = 0
                else:
                    dwell += 1
                out[i, t] = cur
        return out

    @numba.njit(fastmath=True)
    def _fast_score_core(
        p_clip: np.ndarray,
        weights: np.ndarray,
        w_t_centered: np.ndarray,
        t_std: float,
        total: float,
    ) -> float:
        p_mean = np.sum(weights * p_clip) / total
        p_centered = p_clip - p_mean
        cov = np.sum(w_t_centered * p_centered) / total
        p_std = np.sqrt(np.sum(weights * p_centered**2) / total)
        if p_std <= 1e-8 or t_std <= 1e-8:
            return 0.0
        return cov / (t_std * p_std)

except ImportError:
    def _latch_filter_core(
        y_cal: np.ndarray, probs: np.ndarray, threshold: float, min_dwell: int
    ) -> np.ndarray:
        N, T = y_cal.shape
        out = np.empty_like(y_cal)
        for i in range(N):
            cur = y_cal[i, 0]
            out[i, 0] = cur
            dwell = 0
            for t in range(1, T):
                if probs[i, t] > threshold and dwell >= min_dwell:
                    cur = y_cal[i, t]
                    dwell = 0
                else:
                    dwell += 1
                out[i, t] = cur
        return out

    def _fast_score_core(
        p_clip: np.ndarray,
        weights: np.ndarray,
        w_t_centered: np.ndarray,
        t_std: float,
        total: float,
    ) -> float:
        p_mean = np.sum(weights * p_clip) / total
        p_centered = p_clip - p_mean
        cov = np.sum(w_t_centered * p_centered) / total
        p_std = np.sqrt(np.sum(weights * p_centered**2) / total)
        if p_std <= 1e-8 or t_std <= 1e-8:
            return 0.0
        return float(cov / (t_std * p_std))


# ==============================================================================
# 1. In-Place JIT Stream Feature Expansion (Zero Extra Tensor Allocations)
# ==============================================================================

@torch.jit.script
def compute_sequence_stream_features(
    features: torch.Tensor, alpha: float = 0.10
) -> torch.Tensor:
    """
    Computes [x_t, dx_t, x_t - ema_t] directly into a single preallocated (B, T, 3*D)
    tensor without intermediate (B, T, D) allocations or torch.cat copies.
    """
    B, T, D = features.shape
    out = torch.empty((B, T, D * 3), dtype=features.dtype, device=features.device)

    # Slice 0: raw features x_t
    out[:, :, :D] = features

    # Slice 1: instantaneous step diff dx_t
    out[:, 0, D : 2 * D].zero_()
    out[:, 1:, D : 2 * D] = features[:, 1:] - features[:, :-1]

    # Slice 2: deviation x_t - ema_t computed in-place
    cur_ema = features[:, 0].clone()
    out[:, 0, 2 * D :].zero_()
    one_minus_a = 1.0 - alpha
    for t in range(1, T):
        x_t = features[:, t]
        cur_ema = one_minus_a * cur_ema + alpha * x_t
        out[:, t, 2 * D :] = x_t - cur_ema

    return out


# ==============================================================================
# 2. Model Architecture: Direct Level Head + Jump Changepoint Head
# ==============================================================================

class HighwayGRUBlock(nn.Module):
    """
    Recurrent GRU block with optional learned Highway residual connection.
    When `use_residual=False`, computes standard sequential GRU without skip connection.
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.10, use_residual: bool = False):
        super().__init__()
        self.use_residual = use_residual
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if self.use_residual:
            self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
            nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        if self.use_residual:
            g = torch.sigmoid(self.highway_gate(torch.cat([x, out_d], dim=-1)))
            mixed = torch.lerp(x, out_d, g)
            return mixed, next_h
        return out_d, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
    """Two-layer recurrent model with direct level and jump-probability heads.

    `head_delta` is removed because latched predictions jump directly to calibrated
    absolute levels from `head_direct`, freeing up gradient capacity.
    """

    def __init__(
        self,
        raw_input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        output_dim: int = 2,
        dropout: float = 0.10,
        use_residual: bool = False,
    ):
        super().__init__()
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.use_residual = use_residual

        self.in_norm = nn.LayerNorm(self.stream_input_dim)
        self.input_proj = nn.Linear(self.stream_input_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            HighwayGRUBlock(hidden_dim, dropout=dropout, use_residual=use_residual),
            HighwayGRUBlock(hidden_dim, dropout=dropout, use_residual=use_residual),
        ])

        self.out_norm = nn.LayerNorm(hidden_dim)

        self.head_direct = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, output_dim),
        )

        self.head_p = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Ground initial jump probability near 0.0 (~4.7% prior)
        nn.init.constant_(self.head_p[-1].bias, -3.0)

    def _encode(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        return self.out_norm(x), next_h0, next_h1

    def forward_from_stream_features(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, next_h0, next_h1 = self._encode(stream_features, hidden_0, hidden_1)
        y_direct = self.head_direct(h)
        p_logits = self.head_p(h)
        return y_direct, p_logits, next_h0, next_h1

    def forward_step(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h, next_h0, next_h1 = self._encode(stream_features, hidden_0, hidden_1)
        y_direct = self.head_direct(h)
        p_prob = torch.sigmoid(self.head_p(h))
        return y_direct, p_prob, next_h0, next_h1


class ExportStepModel(nn.Module):
    """ONNX wrapper returning raw direct prediction, jump probability, and GRU states."""

    def __init__(self, model: ResConnectomeAuxiliaryGRU):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    def forward(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.model.forward_step(stream_features, hidden_0, hidden_1)


# ==============================================================================
# 3. Cleaned Training Loss: Level MSE + Focal/BCE Jump Loss + Correlation
# ==============================================================================

def binary_focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Focal Loss keeping P(jump) firmly grounded near 0.0 in stable regimes."""
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = targets * p + (1.0 - targets) * (1.0 - p)
    alpha_t = targets * alpha + (1.0 - targets) * (1.0 - alpha)
    focal_weight = alpha_t * torch.pow((1.0 - p_t).clamp_min(0.0), gamma)
    return focal_weight * bce


def latched_jump_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    prev_target: Optional[torch.Tensor] = None,
    lambda_jump: float = 0.30,
    lambda_corr: float = 0.15,
    tau: float = 0.05,
    use_focal: bool = True,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    weighted_level: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Train direct emission levels and changepoint jump detector.

    No pos_weight=3.5 is applied. With a ~2% jump rate, unweighted BCE or Focal Loss
    keeps P(jump) grounded near 0.0 during stable regimes.
    """
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)

    # 1. Level Loss (weighted MSE)
    w_mse = (target_clip.abs() + 0.10) * m
    if weighted_level:
        w_sum = w_mse.sum(dim=(0, 1)).clamp_min(eps)
        loss_level = (w_mse * (pred - target_clip).square()).sum(dim=(0, 1)) / w_sum
        loss_level = loss_level.mean()
    else:
        den_m = m.sum().clamp_min(eps)
        loss_level = (m * (pred - target_clip).square()).sum() / den_m

    # 2. Jump Detection Changepoint Labels & Loss
    B, T, _ = target_clip.shape
    dy = torch.zeros_like(target_clip)
    adj_valid = torch.zeros((B, T), dtype=pred.dtype, device=pred.device)
    mask_b = mask.bool()
    if T > 1:
        dy[:, 1:, :] = target_clip[:, 1:, :] - target_clip[:, :-1, :]
        adj_valid[:, 1:] = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)
    if prev_target is not None:
        dy[:, 0, :] = target_clip[:, 0, :] - prev_target.clamp(-2.0, 2.0)
        adj_valid[:, 0] = mask_b[:, 0].to(pred.dtype)

    q = (dy.abs() > tau).to(pred.dtype)
    if use_focal:
        jump_loss_raw = binary_focal_loss_with_logits(
            p_logits, q, alpha=focal_alpha, gamma=focal_gamma
        )
    else:
        jump_loss_raw = F.binary_cross_entropy_with_logits(p_logits, q, reduction="none")

    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = (adj_valid.unsqueeze(-1) * jump_loss_raw).sum(dim=(0, 1)).div(den_adj).mean()

    # 3. Differentiable Weighted Pearson Correlation Loss
    w_corr = target_clip.abs() * m
    W = w_corr.sum(dim=(0, 1), keepdim=True).clamp_min(eps)
    y_mean = (w_corr * target_clip).sum(dim=(0, 1), keepdim=True) / W
    p_mean = (w_corr * pred).sum(dim=(0, 1), keepdim=True) / W
    y_c = target_clip - y_mean
    p_c = pred - p_mean
    cov = (w_corr * p_c * y_c).sum(dim=(0, 1))
    var_p = (w_corr * p_c.square()).sum(dim=(0, 1))
    var_y = (w_corr * y_c.square()).sum(dim=(0, 1))
    corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
    loss_corr = (1.0 - corr).mean()

    total_loss = loss_level + lambda_jump * loss_jump + lambda_corr * loss_corr
    return total_loss, loss_level, loss_jump, loss_corr


# ==============================================================================
# 4. Low-Memory Dataset Loading & GPU-Resident ModelEMA
# ==============================================================================

_ALL_READ_COLS = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS)
_NUM_FEAT = len(FEATURE_COLUMNS)
_NUM_TARG = len(TARGET_COLUMNS)


def read_sequence_into_buffers(
    pf: pq.ParquetFile,
    group: int,
    feat_out: np.ndarray,
    targ_out: np.ndarray,
    with_scored: bool = False,
    validate: bool = False,
) -> Optional[np.ndarray]:
    """
    Reads a Parquet row group directly into preallocated `feat_out` (T, 112) and
    `targ_out` (T, 2) buffers to avoid intermediate copies.
    """
    cols = _ALL_READ_COLS + (["is_scored"] if with_scored and not validate else [])
    table = pf.read_row_group(group, columns=None if validate else cols, use_threads=False)
    if validate:
        _, _ = validate_sequence(table)

    for i, c in enumerate(FEATURE_COLUMNS):
        feat_out[:, i] = table[c].to_numpy(zero_copy_only=False)
    for i, c in enumerate(TARGET_COLUMNS):
        targ_out[:, i] = table[c].to_numpy(zero_copy_only=False)

    if not with_scored:
        return None

    scored_mask = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool)
    warmup_mask = np.arange(SEQUENCE_LENGTH) >= WARMUP
    return scored_mask & warmup_mask


def load_cached_validation(
    valid_parquet_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """
    Stores validation data in contiguous 3D NumPy arrays (~120 MB total for 256 sequences).
    """
    pf = pq.ParquetFile(str(valid_parquet_path))
    num_groups = pf.num_row_groups
    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(num_groups), min(n_seqs, num_groups)))
    N = len(sampled_indices)

    val_feats = np.empty((N, SEQUENCE_LENGTH, _NUM_FEAT), dtype=np.float32)
    val_targs = np.empty((N, SEQUENCE_LENGTH, _NUM_TARG), dtype=np.float32)
    val_masks = np.empty((N, SEQUENCE_LENGTH), dtype=bool)

    for idx, g_idx in enumerate(sampled_indices):
        m = read_sequence_into_buffers(
            pf, g_idx, val_feats[idx], val_targs[idx], with_scored=True, validate=False
        )
        val_masks[idx] = m

    pa.default_memory_pool().release_unused()
    return val_feats, val_targs, val_masks, sampled_indices


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.shadow = [p.clone().detach() for p in self.params]

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        cur_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        torch._foreach_lerp_(self.shadow, self.params, 1.0 - cur_decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        target_params = [p for p in model.parameters() if p.requires_grad]
        for s_p, t_p in zip(self.shadow, target_params):
            t_p.copy_(s_p.to(t_p.device))


# ==============================================================================
# 5. Validation Evaluation and Discrete Latch + Grid Calibration Search
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: ResConnectomeAuxiliaryGRU,
    val_feats: np.ndarray,
    val_targs: np.ndarray,
    val_masks: np.ndarray,
    chunk_len: int = 1000,
    val_batch_size: int = 16,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Return raw direct predictions and jump changepoint probabilities."""
    model.eval()
    n_val, T, _ = val_feats.shape
    preds_all = np.empty((n_val, T, 2), dtype=np.float32)
    probs_all = np.empty((n_val, T, 2), dtype=np.float32)

    for b_start in range(0, n_val, val_batch_size):
        b_end = min(b_start + val_batch_size, n_val)
        B = b_end - b_start
        h0 = torch.zeros(1, B, 128, device=device)
        h1 = torch.zeros(1, B, 128, device=device)

        f_tensor = torch.from_numpy(val_feats[b_start:b_end]).to(device)
        stream_f = compute_sequence_stream_features(f_tensor, EMA_ALPHA_FEAT)
        del f_tensor

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            pred_chunk, p_logits_chunk, h0, h1 = model.forward_from_stream_features(
                stream_f[:, s:e], h0, h1
            )
            preds_all[b_start:b_end, s:e] = pred_chunk.cpu().numpy()
            probs_all[b_start:b_end, s:e] = torch.sigmoid(p_logits_chunk).cpu().numpy()

        del stream_f

    p0 = preds_all[:, :, 0][val_masks]
    t0 = val_targs[:, :, 0][val_masks]
    p1 = preds_all[:, :, 1][val_masks]
    t1 = val_targs[:, :, 1][val_masks]
    r0 = weighted_pearson(t0, p0)
    r1 = weighted_pearson(t1, p1)
    wp = 0.5 * (r0 + r1)
    return wp, r0, r1, preds_all, probs_all


def fit_calibration_and_filter(
    preds_all: np.ndarray,
    probs_all: np.ndarray,
    val_targs: np.ndarray,
    val_masks: np.ndarray,
    step_size_candidates: Tuple[float, ...] = (0.0, 0.05, 0.10, 0.125433),
    threshold_candidates: Tuple[float, ...] = (0.60, 0.70, 0.80, 0.85, 0.90, 0.95),
    dwell_candidates: Tuple[int, ...] = (4, 6, 8, 10, 12, 16),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Calibrate the direct head, then enable a latch only when it improves WP.

    The direct calibrated predictor is the baseline for every filter search. The
    official weighted-Pearson metric is used for the final decision, so a filter
    that looks good in the fast sweep but fails final verification is disabled.
    """
    alpha_candidates = np.linspace(0.75, 1.65, 37, dtype=np.float32)
    beta_candidates = np.linspace(-0.15, 0.15, 31, dtype=np.float32)

    best_alphas = np.ones(2, dtype=np.float32)
    best_betas = np.zeros(2, dtype=np.float32)
    best_thresholds = np.full(2, 0.80, dtype=np.float32)
    best_dwells = np.full(2, 6, dtype=np.int32)
    best_step_sizes = np.zeros(2, dtype=np.float32)
    best_use_latch = np.zeros(2, dtype=bool)
    best_rs: List[float] = []

    for j in range(2):
        target = val_targs[:, :, j][val_masks]
        direct = preds_all[:, :, j][val_masks]
        p_full = probs_all[:, :, j]

        # Precompute target moments for the fast weighted-correlation sweep.
        t_clip = np.clip(target, -2.0, 2.0).astype(np.float64)
        weights = np.abs(t_clip)
        total = weights.sum()
        if total <= 1e-12:
            # Degenerate target slice: don't introduce a stateful filter.
            best_rs.append(float(weighted_pearson(target, direct)))
            continue
        t_mean = np.sum(weights * t_clip) / total
        t_centered = t_clip - t_mean
        t_std = float(np.sqrt(np.sum(weights * t_centered**2) / total))
        w_t_centered = weights * t_centered

        # 1. Affine calibration of the direct head.
        best_r = float(weighted_pearson(target, direct))
        best_a, best_b = 1.0, 0.0
        for a in alpha_candidates:
            for b in beta_candidates:
                cand = np.clip(direct * a + b, -2.0, 2.0).astype(np.float64)
                score = _fast_score_core(cand, weights, w_t_centered, t_std, total)
                if score > best_r:
                    best_r = score
                    best_a, best_b = float(a), float(b)

        cal_full = np.clip(preds_all[:, :, j] * best_a + best_b, -2.0, 2.0)
        # Verify the actual direct baseline with the official metric before
        # comparing any stateful filter against it.
        direct_score = float(weighted_pearson(target, cal_full[val_masks]))
        best_filter_fast_score = direct_score
        chosen_step, chosen_th, chosen_dw = 0.0, 0.80, 6
        use_latch = False

        # 2. Search quantization + latch, but only retain candidates that beat
        # the calibrated direct baseline in the fast metric.
        for step_s in step_size_candidates:
            if step_s > 0.0:
                grid_input = np.round(cal_full / step_s) * step_s
            else:
                grid_input = cal_full

            for th in threshold_candidates:
                for dw in dwell_candidates:
                    latched_2d = _latch_filter_core(grid_input, p_full, float(th), int(dw))
                    cand = latched_2d[val_masks].astype(np.float64)
                    score = _fast_score_core(cand, weights, w_t_centered, t_std, total)
                    if score > best_filter_fast_score + 1e-6:
                        best_filter_fast_score = score
                        chosen_step, chosen_th, chosen_dw = float(step_s), float(th), int(dw)
                        use_latch = True

        # 3. Official-metric verification. If it doesn't beat the direct head,
        # explicitly fall back to direct predictions instead of exporting a
        # latch that can freeze the output for long stretches.
        if use_latch:
            if chosen_step > 0.0:
                v_input = np.round(cal_full / chosen_step) * chosen_step
            else:
                v_input = cal_full
            v_latched = _latch_filter_core(v_input, p_full, chosen_th, chosen_dw)
            filtered_score = float(weighted_pearson(target, v_latched[val_masks]))
            if filtered_score > direct_score + 1e-6:
                best_use_latch[j] = True
                best_thresholds[j] = chosen_th
                best_dwells[j] = chosen_dw
                best_step_sizes[j] = chosen_step
                final_score = filtered_score
            else:
                best_use_latch[j] = False
                best_thresholds[j] = 0.80
                best_dwells[j] = 6
                best_step_sizes[j] = 0.0
                final_score = direct_score
        else:
            best_use_latch[j] = False
            final_score = direct_score

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_rs.append(final_score)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        best_alphas,
        best_betas,
        best_thresholds,
        best_dwells,
        best_step_sizes,
        best_use_latch,
        cal_wp,
        best_rs[0],
        best_rs[1],
    )

# ==============================================================================
# 6. ONNX Export & Packaging
# ==============================================================================

def export_submission_package(
    model: ResConnectomeAuxiliaryGRU,
    alpha: np.ndarray,
    beta: np.ndarray,
    jump_threshold: np.ndarray,
    min_dwell: np.ndarray,
    step_size: np.ndarray,
    use_latch: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    """Export single-step ONNX model and generate strict-latch solution.py."""
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = ExportStepModel(model).cpu().eval()
    dummy_stream_x = torch.zeros(1, 1, 336, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, 128, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, 128, dtype=torch.float32)

    export_kwargs = {
        "export_params": True,
        "opset_version": 14,
        "do_constant_folding": True,
        "input_names": ["stream_features", "hidden_0", "hidden_1"],
        "output_names": [
            "direct_prediction",
            "jump_prob",
            "next_hidden_0",
            "next_hidden_1",
        ],
    }
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        step_model,
        (dummy_stream_x, dummy_h0, dummy_h1),
        str(onnx_file),
        **export_kwargs,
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
        "stream_features": np.zeros((1, 1, 336), dtype=np.float32),
        "hidden_0": np.zeros((1, 1, 128), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, 128), dtype=np.float32),
    }

    # Warmup
    for _ in range(50):
        session.run(None, ort_inputs)

    # Benchmark single-step latency
    bench_steps = 1000
    t0 = time.time()
    for _ in range(bench_steps):
        session.run(None, ort_inputs)
    us_per_step = ((time.time() - t0) / bench_steps) * 1e6

    arch_type = "ResGRU" if getattr(model, "use_residual", False) else "GRU"
    solution_code = f'''"""
Competition submission for the latched discrete-grid {arch_type}.
Runs single-threaded ONNX Runtime with discrete latch and refractory window.
"""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = {EMA_ALPHA_FEAT:.6f}
CAL_ALPHA = np.array([{alpha[0]:.6f}, {alpha[1]:.6f}], dtype=np.float32)
CAL_BETA = np.array([{beta[0]:.6f}, {beta[1]:.6f}], dtype=np.float32)
JUMP_THRESHOLDS = np.array([{jump_threshold[0]:.6f}, {jump_threshold[1]:.6f}], dtype=np.float32)
MIN_DWELLS = np.array([{min_dwell[0]}, {min_dwell[1]}], dtype=np.int32)
STEP_SIZES = np.array([{step_size[0]:.6f}, {step_size[1]:.6f}], dtype=np.float32)
USE_LATCH = np.array([{bool(use_latch[0])}, {bool(use_latch[1])}], dtype=bool)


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
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 1, 336), dtype=np.float32)
        self.filt_y = np.zeros(2, dtype=np.float32)
        self.dwell_count = np.zeros(2, dtype=np.int32)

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
            self.dwell_count.fill(0)
        else:
            if self.previous_step is not None and step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.ema_x += EMA_ALPHA * (state - self.ema_x)

        self.previous_step = step
        self.stream_buf[0, 0, :112] = state
        self.stream_buf[0, 0, 112:224] = state - self.prev_x
        self.stream_buf[0, 0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)

        direct_out, jump_out, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {{
                "stream_features": self.stream_buf,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            }},
        )
        direct = direct_out[0, 0]
        p_jmp = jump_out[0, 0]

        # 1. Calibrate & Clip
        y_cal = np.clip(direct * CAL_ALPHA + CAL_BETA, -2.0, 2.0)

        # 2. Quantize Emission Head to Target Grid Ticks
        for j in range(2):
            if STEP_SIZES[j] > 0.0:
                y_cal[j] = np.round(y_cal[j] / STEP_SIZES[j]) * STEP_SIZES[j]

        # 3. Strict Discrete Latch with Minimum Dwell Window
        if step == 0:
            np.copyto(self.filt_y, y_cal)
            self.dwell_count.fill(0)
        else:
            for j in range(2):
                if not USE_LATCH[j]:
                    # Validation found no gain from latching this target.
                    self.filt_y[j] = y_cal[j]
                    self.dwell_count[j] = 0
                elif p_jmp[j] > JUMP_THRESHOLDS[j] and self.dwell_count[j] >= MIN_DWELLS[j]:
                    self.filt_y[j] = y_cal[j]
                    self.dwell_count[j] = 0
                else:
                    self.dwell_count[j] += 1
                    # self.filt_y[j] remains strictly unchanged (exact 0.0 leak)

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

    print(f"Single-step Inference Latency: {us_per_step:.2f} microseconds / step")
    est_total_min = (us_per_step * 25.6e6) / 1e6 / 60
    print(f"Estimated Test Set (25.6M steps) Runtime: {est_total_min:.1f} minutes")
    print(f"Successfully packaged -> {zip_dst.resolve()}")
    return zip_dst, us_per_step


# ==============================================================================
# 7. Main Training Loop with Bounded 2-Batch Prefetching
# ==============================================================================

def _load_batch_sequences(
    batch_pairs: List[Tuple[pq.ParquetFile, int]],
) -> Tuple[np.ndarray, np.ndarray]:
    B = len(batch_pairs)
    feats_b = np.empty((B, SEQUENCE_LENGTH, _NUM_FEAT), dtype=np.float32)
    targs_b = np.empty((B, SEQUENCE_LENGTH, _NUM_TARG), dtype=np.float32)
    for i, (pf, g) in enumerate(batch_pairs):
        read_sequence_into_buffers(pf, g, feats_b[i], targs_b[i], with_scored=False, validate=False)
    return feats_b, targs_b


def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_latched_resgru",
    epochs: int = 4,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 4e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    use_residual: bool = False,
    lambda_jump: float = 0.30,
    lambda_corr: float = 0.15,
    tau: float = 0.05,
    use_focal: bool = True,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.25,
    weighted_level: bool = True,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    arch_label = "ResGRU (with highway residual)" if use_residual else "GRU (without residual connection)"
    loss_label = f"Focal Loss (gamma={focal_gamma}, alpha={focal_alpha})" if use_focal else "Unweighted BCE"
    print("=" * 70)
    print(f" Alfa Connectome: Latched Discrete-Grid {arch_label}")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})")
    print(f" Residual Connection: {'Enabled' if use_residual else 'Disabled'}")
    print(" Stream Input Features: 336 ([x_t, dx_t, x_t - EMA(x_t)])")
    print(f" Jump Loss: {loss_label} (lambda_jump={lambda_jump:.2f}, tau={tau:.3f})")
    print(f" Level Correlation Loss: lambda_corr={lambda_corr:.2f}")
    print("=" * 70)

    val_n = min(n_val_seqs, 16) if smoke_test else n_val_seqs
    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=val_n, seed=42
    )

    pf_train = pq.ParquetFile(str(train_path))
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

    model = ResConnectomeAuxiliaryGRU(
        raw_input_dim=112,
        hidden_dim=128,
        head_dim=64,
        output_dim=2,
        dropout=dropout,
        use_residual=use_residual,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model ({arch_label}) parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8,
        fused=use_cuda,
    )

    batches_per_epoch = math.ceil(total_seqs / batch_size)
    chunks_per_seq = math.ceil(SEQUENCE_LENGTH / chunk_len)
    total_steps = epochs * batches_per_epoch * chunks_per_seq
    warmup_steps = int(total_steps * 0.05)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * (1.0 - 0.03) + 0.03

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    ema = ModelEMA(model, decay=0.999)
    val_model = copy.deepcopy(model).to(device)

    best_val_wp = -1.0
    global_step = 0
    scored_mask_np = np.ones(SEQUENCE_LENGTH, dtype=bool)
    scored_mask_np[:WARMUP] = False
    need_mask = torch.from_numpy(scored_mask_np).to(device)

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        rng = random.Random(42 + epoch)
        rng.shuffle(train_sources)
        epoch_loss = 0.0
        n_batches = 0
        batch_slices = [
            train_sources[b_start : min(b_start + batch_size, total_seqs)]
            for b_start in range(0, total_seqs, batch_size)
        ]

        max_prefetch = 2
        with ThreadPoolExecutor(max_workers=1) as prefetch_pool:
            inflight = deque()
            next_idx = 0
            while next_idx < min(max_prefetch, len(batch_slices)):
                inflight.append(prefetch_pool.submit(_load_batch_sequences, batch_slices[next_idx]))
                next_idx += 1

            while inflight:
                future = inflight.popleft()
                if next_idx < len(batch_slices):
                    inflight.append(prefetch_pool.submit(_load_batch_sequences, batch_slices[next_idx]))
                    next_idx += 1

                feats_np, targs_np = future.result()
                B = feats_np.shape[0]
                feats_b = torch.from_numpy(feats_np).to(device)
                targs_b = torch.from_numpy(targs_np).to(device)
                del feats_np, targs_np

                stream_feats_b = compute_sequence_stream_features(feats_b, EMA_ALPHA_FEAT)
                del feats_b
                h0 = torch.zeros(1, B, 128, device=device)
                h1 = torch.zeros(1, B, 128, device=device)
                prev_target = None
                batch_tot_loss_tensor = torch.zeros((), device=device)

                for chunk_idx in range(chunks_per_seq):
                    s = chunk_idx * chunk_len
                    e = min(s + chunk_len, SEQUENCE_LENGTH)
                    if s >= e:
                        continue
                    x_chunk = stream_feats_b[:, s:e]
                    y_chunk = targs_b[:, s:e]
                    m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        pred_chunk, p_logits, next_h0, next_h1 = (
                            model.forward_from_stream_features(x_chunk, h0, h1)
                        )
                        (
                            tot_loss,
                            loss_lvl,
                            loss_jmp,
                            loss_cr,
                        ) = latched_jump_loss(
                            pred=pred_chunk,
                            p_logits=p_logits,
                            target=y_chunk,
                            mask=m_chunk,
                            prev_target=prev_target,
                            lambda_jump=lambda_jump,
                            lambda_corr=lambda_corr,
                            tau=tau,
                            use_focal=use_focal,
                            focal_gamma=focal_gamma,
                            focal_alpha=focal_alpha,
                            weighted_level=weighted_level,
                        )

                    scaler.scale(tot_loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    scale_after = scaler.get_scale()
                    if scale_before <= scale_after:
                        scheduler.step()

                    ema.update(model, global_step)
                    global_step += 1
                    h0 = next_h0.detach()
                    h1 = next_h1.detach()
                    prev_target = y_chunk[:, -1, :].detach()
                    batch_tot_loss_tensor += tot_loss.detach()

                del stream_feats_b, targs_b
                n_batches += 1
                batch_loss = batch_tot_loss_tensor / max(1, chunks_per_seq)
                epoch_loss += batch_loss.item()

                if n_batches % 25 == 0:
                    pa.default_memory_pool().release_unused()
                if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                    elapsed = time.time() - epoch_start
                    rate = n_batches / elapsed if elapsed > 0 else 0
                    print(
                        f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} "
                        f"({rate:.1f} b/s) | Loss: {epoch_loss / n_batches:.4f} | "
                        f"LR: {scheduler.get_last_lr()[0]:.2e}"
                    )

        pa.default_memory_pool().release_unused()
        gc.collect()
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        ema.apply_to(val_model)

        raw_wp, r0, r1, preds_all, probs_all = evaluate_model_val(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )
        print(f"Direct-head Raw WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")

        (
            alpha_opt,
            beta_opt,
            th_opt,
            dw_opt,
            step_opt,
            use_latch_opt,
            cal_wp,
            cal_r0,
            cal_r1,
        ) = fit_calibration_and_filter(
            preds_all, probs_all, val_targs, val_masks
        )
        del preds_all, probs_all
        print(
            f"Selected Validation WP: {cal_wp:.6f} "
            f"(t0: {cal_r0:.6f} [mode={'latch' if use_latch_opt[0] else 'direct'}, "
            f"alpha={alpha_opt[0]:.2f}, beta={beta_opt[0]:.2f}, "
            f"tau={th_opt[0]:.2f}, dwell={dw_opt[0]}, step={step_opt[0]:.4f}], "
            f"t1: {cal_r1:.6f} [mode={'latch' if use_latch_opt[1] else 'direct'}, "
            f"alpha={alpha_opt[1]:.2f}, beta={beta_opt[1]:.2f}, "
            f"tau={th_opt[1]:.2f}, dwell={dw_opt[1]}, step={step_opt[1]:.4f}])"
        )

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            export_submission_package(
                val_model,
                alpha_opt,
                beta_opt,
                th_opt,
                dw_opt,
                step_opt,
                use_latch_opt,
                output_zip_path=Path("submission_latched_resgru.zip"),
                artifacts_dir=art_dir,
            )


# Alias for backward compatibility
train_latched_resgru = train_auxiliary_resgru


def main():
    
    parser = argparse.ArgumentParser(
        description="Train a discrete-grid latched ResGRU (Experiment D Refactored)"
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument(
        "--use-residual",
        action="store_true",
        default=False,
        help="Enable residual connection in GRU blocks (default: False)",
    )
    parser.add_argument(
        "--no-residual",
        dest="use_residual",
        action="store_false",
        help="Disable residual connection in GRU blocks (default)",
    )
    parser.add_argument(
        "--lambda-jump",
        type=float,
        default=0.30,
        help="Weight for jump changepoint loss in [0.20, 0.50] (default: 0.30)",
    )
    parser.add_argument(
        "--lambda-corr",
        type=float,
        default=0.15,
        help="Weight for differentiable Pearson correlation loss (default: 0.15)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.05,
        help="Absolute target jump threshold for supervision (default: 0.05)",
    )
    parser.add_argument(
        "--use-focal",
        action="store_true",
        default=True,
        help="Use Focal Loss for jump detection (default: True)",
    )
    parser.add_argument(
        "--unweighted-bce",
        dest="use_focal",
        action="store_false",
        help="Use unweighted BCE instead of Focal Loss",
    )
    parser.add_argument("--focal-gamma", type=float, default=2.0)
    parser.add_argument("--focal-alpha", type=float, default=0.25)
    parser.add_argument("--weighted-level", action="store_true", default=True)
    parser.add_argument("--no-weighted-level", dest="weighted_level", action="store_false")
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_auxiliary_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        use_residual=args.use_residual,
        lambda_jump=args.lambda_jump,
        lambda_corr=args.lambda_corr,
        tau=args.tau,
        use_focal=args.use_focal,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha,
        weighted_level=args.weighted_level,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )



if __name__ == "__main__":
    main()


