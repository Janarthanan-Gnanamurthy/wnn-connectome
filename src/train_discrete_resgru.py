"""
Training Script for Distribution-Aware Discrete-State Residual ResGRU.

Architecture:
  1. Shared Backbone:
     - Monolithic Linear(112, 128) input projection + LayerNorm.
     - 2-layer Pre-Norm Residual GRU (hidden_dim=128, head_dim=64).
     - Shared temporal representation h_t in R^128.
     - Causal sequence processing with standard two-layer GRU recurrent state (hidden_0, hidden_1).
  2. Multi-Task Heads:
     - Direct Regression Head: Linear(128, 2) predicting t0 and t1 directly (v2 anchor).
     - Discrete Level Head: Separate MLP(128 -> 64 -> K) for each target, producing logits z_{t,j} in R^K over K discrete target-level states.
       Derived exclusively from training data with near-duplicate merging (< 1e-3) and dedicated states for recurring levels.
     - Within-State Residual Head: Separate MLP(128 -> 64 -> K) for each target with Tanh, predicting bounded residuals r_{t,j,k} in [-0.5, 0.5], scaled by bin width.
     - Jump Transition Head (Auxiliary): MLP(128 -> 64 -> 2) predicting P(|Delta y_j| > tau).
     - Destination Head (Auxiliary): Separate MLP(128 -> 64 -> K) predicting destination state conditional on a jump.
  3. Prediction Blending:
     - y_hat^{state}_{t,j} = sum_{k=1}^K p_{t,j,k} * (c_{j,k} + w_{j,k} * r_{t,j,k})
     - y_hat_{t,j} = (1 - gamma_j) * y_hat^{direct}_{t,j} + gamma_j * y_hat^{state}_{t,j}
     - gamma swept on held-out validation data across {0.0, 0.25, 0.5, 0.75, 1.0} (shared and per-target).
  4. Inference / ONNX:
     - Exported graph contains shared backbone, direct head, discrete level head, within-state residual head, and in-graph affine calibration.
     - Auxiliary heads (jump classifier and destination classifier) pruned from inference ONNX graph.
     - Zero state accumulation drift: uses standard two-layer GRU recurrent states (hidden_0, hidden_1).

Loss Function:
  L_total = L_direct + lambda_state_level * L_state_level + lambda_state_ce * L_state_ce
            + lambda_jump * L_jump + lambda_dest * L_dest + lambda_corr * L_corr + lambda_cdf * L_cdf
  - L_direct: Balanced weighted MSE on direct regression head (w = |y|m).
  - L_state_level: Balanced weighted MSE on state prediction y_hat^{state}.
  - L_state_ce: CrossEntropy on discrete bin distribution against true target bin b_{t,j}.
  - L_jump: BCEWithLogits on jump logits against 1(|Delta y_t| > tau) on adjacent valid steps.
  - L_dest: CrossEntropy on destination bin logits conditional on actual jump steps.
  - L_corr: Differentiable weighted Pearson correlation loss matching official evaluation weights.
  - L_cdf: Differentiable CDF distribution-matching loss aligning marginal predictions with empirical target distribution.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import gc
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple, Union
import zipfile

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

# Single-threaded runtime flags
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


# ==============================================================================
# 1. Target Quantization and Discrete Bin Estimation
# ==============================================================================

def compute_distribution_aware_bins(
    parquet_path: str | Path,
    n_seqs: int = 400,
    K: int = 128,
    merge_tol: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes K discrete states / bin edges from training parquet data.
    Inspects empirical target-value frequencies, merges near-duplicate levels
    within precision tolerance `merge_tol`, assigns dedicated states for recurring
    levels, and fills remaining bins with adaptive quantiles without splitting modes.
    Returns:
      c0, w0, e0, train_freqs_0, c1, w1, e1, train_freqs_1
    """
    pf = pq.ParquetFile(str(parquet_path))
    t0_list, t1_list = [], []
    sample_seqs = min(n_seqs, pf.num_row_groups)
    print(f"Sampling {sample_seqs} sequences to compute {K} peak-aware discrete state bins...")

    for g in range(sample_seqs):
        t = pf.read_row_group(g, columns=["t0", "t1", "need_prediction"])
        need = t["need_prediction"].to_numpy().astype(bool)
        t0_list.append(t["t0"].to_numpy()[need])
        t1_list.append(t["t1"].to_numpy()[need])

    t0_all = np.concatenate(t0_list)
    t1_all = np.concatenate(t1_list)

    def extract_bins(arr: np.ndarray, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Count frequency of rounded values (precision 4 decimal places)
        counts = Counter(np.round(arr, 4))
        sorted_vals = sorted(counts.keys())

        # Merge near-duplicates within merge_tol using frequency-weighted mean
        merged_levels = []
        merged_weights = []
        for v in sorted_vals:
            cnt = counts[v]
            if not merged_levels:
                merged_levels.append(v)
                merged_weights.append(cnt)
            else:
                if abs(v - merged_levels[-1]) < merge_tol:
                    total_w = merged_weights[-1] + cnt
                    merged_levels[-1] = (merged_levels[-1] * merged_weights[-1] + v * cnt) / total_w
                    merged_weights[-1] = total_w
                else:
                    merged_levels.append(v)
                    merged_weights.append(cnt)

        merged_levels = np.array(merged_levels, dtype=np.float32)
        merged_weights = np.array(merged_weights, dtype=np.float64)

        # Allocate dedicated states for recurring levels
        if len(merged_levels) >= K:
            # Dedicated states for top K most frequent recurring levels
            top_idx = np.argsort(merged_weights)[-K:]
            centers = np.sort(merged_levels[top_idx])
        else:
            # Preserve ALL merged recurring levels as dedicated states
            needed = K - len(merged_levels)
            quantiles = np.quantile(arr, np.linspace(0.01, 0.99, needed * 2))
            # Exclude quantile points that land near any recurring mode to avoid splitting modes
            filtered_q = [
                q for q in quantiles
                if not np.any(np.abs(merged_levels - q) < merge_tol * 2)
            ]
            all_c = np.sort(np.concatenate([merged_levels, np.array(filtered_q)[:needed]]))
            if len(all_c) < K:
                extra = np.linspace(arr.min(), arr.max(), K - len(all_c) + 2)[1:-1]
                all_c = np.sort(np.concatenate([all_c, extra]))[:K]
            centers = np.sort(all_c)[:K]

        # Interior edges are midpoints between adjacent sorted centers
        mids = 0.5 * (centers[:-1] + centers[1:])
        left = centers[0] - max(mids[0] - centers[0], 0.01)
        right = centers[-1] + max(centers[-1] - mids[-1], 0.01)
        edges = np.concatenate([[left], mids, [right]])
        widths = np.maximum(edges[1:] - edges[:-1], 1e-4).astype(np.float32)

        # Empirical training frequency for each state
        train_labels = np.clip(np.digitize(arr, edges) - 1, 0, K - 1)
        train_freqs = (np.bincount(train_labels, minlength=K) / float(len(arr))).astype(np.float32)

        print(f"  {name}: {K} bins, centers range [{centers[0]:.4f}, {centers[-1]:.4f}], min width {widths.min():.5f}, max width {widths.max():.5f}")
        return centers.astype(np.float32), widths, edges.astype(np.float32), train_freqs

    c0, w0, e0, f0 = extract_bins(t0_all, "t0")
    c1, w1, e1, f1 = extract_bins(t1_all, "t1")
    return c0, w0, e0, f0, c1, w1, e1, f1


# Backward compatibility alias
compute_adaptive_bins = compute_distribution_aware_bins


# ==============================================================================
# 2. Model Architecture
# ==============================================================================

class PreNormGRUBlock(nn.Module):
    """Pre-Norm GRU block with residual skip connection."""
    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        return res + self.drop(out), next_h


class DiscreteResConnectomeGRU(nn.Module):
    """
    Discrete-State Residual ResGRU with Correlation-Aware Multi-Task Learning.
    Shared backbone: 2-layer Pre-Norm Residual GRU (dim=128, head_dim=64).
    Direct head: Linear(128, 2) predicting [t0, t1].
    Discrete level head: 2x MLP(128 -> 64 -> K).
    Within-bin residual head: 2x MLP(128 -> 64 -> K).
    Auxiliary transition heads: Jump classifier and Destination classifier.
    """
    def __init__(
        self,
        c0: np.ndarray,
        w0: np.ndarray,
        e0: np.ndarray,
        c1: np.ndarray,
        w1: np.ndarray,
        e1: np.ndarray,
        input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        K: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.K = K
        self.dropout = dropout

        # Register discrete state centers, widths, and edges as buffers
        self.register_buffer("centers_0", torch.from_numpy(c0.reshape(1, 1, K)).float())
        self.register_buffer("widths_0", torch.from_numpy(w0.reshape(1, 1, K)).float())
        self.register_buffer("edges_0", torch.from_numpy(e0).float())

        self.register_buffer("centers_1", torch.from_numpy(c1.reshape(1, 1, K)).float())
        self.register_buffer("widths_1", torch.from_numpy(w1.reshape(1, 1, K)).float())
        self.register_buffer("edges_1", torch.from_numpy(e1).float())

        # 1. Monolithic input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. 2-layer Pre-Norm Residual GRU backbone
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout),
            PreNormGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Direct linear regression head: 128 -> 64 -> 2
        self.head_direct = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 2),
        )

        # 5. Discrete level head: separate MLP 128 -> 64 -> K per target
        self.head_state = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
        ])

        # 6. Within-bin residual head: separate MLP 128 -> 64 -> K per target
        self.head_residual = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
        ])

        # 7. Auxiliary Transition Heads (pruned at inference)
        # Jump classifier: 128 -> 64 -> 2 (predicts jump logits for t0 and t1)
        self.head_jump = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2),
        )
        # Destination classifier: separate MLP 128 -> 64 -> K per target
        self.head_dest = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K),
            ),
        ])

        # Initialize jump head bias to -2.5 (~7% empirical jump frequency)
        nn.init.constant_(self.head_jump[-1].bias, -2.5)
        # Initialize residual head weights near zero
        for head in self.head_residual:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,                  # pred_direct: (B, T, 2)
        torch.Tensor,                  # pred_state:  (B, T, 2)
        Optional[Tuple[torch.Tensor, torch.Tensor]],  # z: (z0, z1), logits (B, T, K)
        Optional[torch.Tensor],        # u_jump: jump logits (B, T, 2)
        Optional[Tuple[torch.Tensor, torch.Tensor]],  # d_dest: dest logits (d0, d1) (B, T, K)
        torch.Tensor,                  # next_h0
        torch.Tensor,                  # next_h1
    ]:
        """Batched forward pass."""
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        # 1. Direct regression prediction
        pred_direct = self.head_direct(h)

        # 2. Discrete state prediction
        # Target 0
        z0 = self.head_state[0](h)
        p0 = F.softmax(z0, dim=-1)
        r0 = 0.5 * torch.tanh(self.head_residual[0](h))  # bounded in [-0.5, 0.5]
        cand0 = self.centers_0 + self.widths_0 * r0
        pred_state_0 = (p0 * cand0).sum(dim=-1, keepdim=True)

        # Target 1
        z1 = self.head_state[1](h)
        p1 = F.softmax(z1, dim=-1)
        r1 = 0.5 * torch.tanh(self.head_residual[1](h))
        cand1 = self.centers_1 + self.widths_1 * r1
        pred_state_1 = (p1 * cand1).sum(dim=-1, keepdim=True)

        pred_state = torch.cat([pred_state_0, pred_state_1], dim=-1)

        if not self.training:
            return pred_direct, pred_state, (z0, z1), None, None, next_h0, next_h1

        # Auxiliary heads for training
        u_jump = self.head_jump(h)
        d0 = self.head_dest[0](h)
        d1 = self.head_dest[1](h)

        return pred_direct, pred_state, (z0, z1), u_jump, (d0, d1), next_h0, next_h1

    def forward_step(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        gamma: Union[float, torch.Tensor] = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass for ONNX deployment (features: 1, 1, 112).
        Auxiliary jump and destination heads are completely bypassed.
        Blends direct and state predictions using parameter gamma.
        gamma can be a scalar or a tensor of shape (1, 1, 2) or (2,).
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        pred_direct = self.head_direct(h)

        # Compute state prediction
        z0 = self.head_state[0](h)
        p0 = F.softmax(z0, dim=-1)
        r0 = 0.5 * torch.tanh(self.head_residual[0](h))
        pred_s0 = (p0 * (self.centers_0 + self.widths_0 * r0)).sum(dim=-1, keepdim=True)

        z1 = self.head_state[1](h)
        p1 = F.softmax(z1, dim=-1)
        r1 = 0.5 * torch.tanh(self.head_residual[1](h))
        pred_s1 = (p1 * (self.centers_1 + self.widths_1 * r1)).sum(dim=-1, keepdim=True)

        pred_state = torch.cat([pred_s0, pred_s1], dim=-1)

        if not isinstance(gamma, torch.Tensor):
            gamma_t = torch.tensor([gamma, gamma], dtype=h.dtype, device=h.device).reshape(1, 1, 2)
        else:
            gamma_t = gamma.to(dtype=h.dtype, device=h.device).reshape(1, 1, 2)

        pred_blend = (1.0 - gamma_t) * pred_direct + gamma_t * pred_state
        return pred_blend, next_h0, next_h1


class CalibratedDiscreteStepModel(nn.Module):
    """
    Self-contained single-step inference model with in-graph affine calibration.
    Computes:
      calibrated_pred = clamp(y_blend * alpha + beta, -2.0, 2.0)
    Directly exportable to ONNX for 1-thread deployment.
    """
    def __init__(
        self,
        model: DiscreteResConnectomeGRU,
        gamma: Union[float, np.ndarray, torch.Tensor],
        alpha: np.ndarray | torch.Tensor,
        beta: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        if isinstance(gamma, (int, float)):
            gamma_arr = np.array([gamma, gamma], dtype=np.float32)
        elif isinstance(gamma, np.ndarray):
            gamma_arr = gamma.astype(np.float32)
        elif isinstance(gamma, torch.Tensor):
            gamma_arr = gamma.detach().cpu().numpy().astype(np.float32)
        else:
            gamma_arr = np.array(gamma, dtype=np.float32)

        self.register_buffer("blend_gamma", torch.from_numpy(gamma_arr.reshape(1, 1, 2)))

        if isinstance(alpha, np.ndarray):
            alpha = torch.from_numpy(alpha.astype(np.float32))
        if isinstance(beta, np.ndarray):
            beta = torch.from_numpy(beta.astype(np.float32))

        self.register_buffer("cal_alpha", alpha.reshape(1, 1, 2))
        self.register_buffer("cal_beta", beta.reshape(1, 1, 2))

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_blend, next_h0, next_h1 = self.model.forward_step(
            features, hidden_0, hidden_1, gamma=self.blend_gamma
        )
        calibrated_pred = torch.clamp(
            y_blend * self.cal_alpha + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, next_h0, next_h1


# ==============================================================================
# 3. Multi-Task Loss Function with Correlation and CDF Alignment
# ==============================================================================

def compute_weighted_pearson_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Computes differentiable weighted Pearson correlation loss:
      L_corr = 1 - cov(p, y)_w / (std_w(p) * std_w(y) + eps)
    """
    W = weights.sum().clamp_min(eps)
    y_mean = (weights * target).sum() / W
    p_mean = (weights * pred).sum() / W

    y_c = target - y_mean
    p_c = pred - p_mean

    cov = (weights * p_c * y_c).sum()
    var_p = (weights * p_c.square()).sum()
    var_y = (weights * y_c.square()).sum()

    denom = torch.sqrt(var_p * var_y + eps) + eps
    rho = cov / denom
    return 1.0 - rho


def compute_cdf_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    thresholds: torch.Tensor,
    temperature: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Computes differentiable CDF-based loss aligning marginal prediction distribution
    with empirical target distribution over fixed value thresholds v_1, ..., v_B in [-2, 2]:
      F_{y_j}(v_b) = sum_t m_t * 1(y_{t,j} <= v_b) / (sum_t m_t + eps)
      F_{y_hat_j}(v_b) = sum_t m_t * sigmoid((v_b - y_hat_{t,j}) / s) / (sum_t m_t + eps)
      L_CDF = 1/2 * sum_{j=0}^1 1/B * sum_{b=1}^B (F_{y_hat_j}(v_b) - F_{y_j}(v_b))^2
    """
    m = mask.bool()
    if not m.any():
        return torch.zeros((), device=pred.device, dtype=pred.dtype)

    target_clip = target.clamp(-2.0, 2.0)
    loss_targets = []
    for j in range(2):
        y_valid = target_clip[..., j][m]
        p_valid = pred[..., j][m]

        if y_valid.numel() == 0:
            continue

        N = float(y_valid.numel())

        # Empirical target CDF over fixed thresholds
        F_y = (y_valid.unsqueeze(1) <= thresholds.unsqueeze(0)).float().sum(dim=0) / (N + eps)

        # Soft differentiable predicted CDF
        diff = (thresholds.unsqueeze(0) - p_valid.unsqueeze(1)) / temperature
        F_p = torch.sigmoid(diff).sum(dim=0) / (N + eps)

        loss_j = (F_p - F_y).square().mean()
        loss_targets.append(loss_j)

    if not loss_targets:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    return 0.5 * (loss_targets[0] + loss_targets[1])


def discrete_multi_task_loss(
    pred_direct: torch.Tensor,
    pred_state: torch.Tensor,
    z_tuple: Tuple[torch.Tensor, torch.Tensor],
    u_jump: torch.Tensor,
    d_tuple: Tuple[torch.Tensor, torch.Tensor],
    target: torch.Tensor,
    mask: torch.Tensor,
    edges_0: torch.Tensor,
    edges_1: torch.Tensor,
    cdf_thresholds: torch.Tensor,
    lambda_state_level: float = 1.0,
    lambda_state_ce: float = 0.05,
    lambda_jump: float = 0.01,
    lambda_dest: float = 0.05,
    lambda_corr: float = 0.05,
    lambda_cdf: float = 0.01,
    cdf_temp: float = 0.05,
    tau: float = 0.05,
    pos_weight_jump: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total multi-task loss with correlation and CDF distribution alignment:
      L_total = L_direct
              + lambda_state_level * L_state_level
              + lambda_state_ce * L_state_ce
              + lambda_jump * L_jump
              + lambda_dest * L_dest
              + lambda_corr * L_corr
              + lambda_cdf * L_cdf
    """
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred_direct.dtype)  # (B, T, 1)
    B, T, _ = pred_direct.shape

    # --------------------------------------------------------------------------
    # 1. Direct Regression Loss (exact v2 balanced weighted-MSE)
    # --------------------------------------------------------------------------
    w_level = target_clip.abs() * m  # (B, T, 2)
    w0 = w_level[..., 0].sum().clamp_min(eps)
    w1 = w_level[..., 1].sum().clamp_min(eps)

    err_direct = (pred_direct - target_clip).square()
    loss_dir_0 = (w_level[..., 0] * err_direct[..., 0]).sum() / w0
    loss_dir_1 = (w_level[..., 1] * err_direct[..., 1]).sum() / w1
    loss_direct = 0.5 * (loss_dir_0 + loss_dir_1)

    # --------------------------------------------------------------------------
    # 2. State-Level Regression Loss (balanced weighted-MSE on y_hat^{state})
    # --------------------------------------------------------------------------
    err_state = (pred_state - target_clip).square()
    loss_st_0 = (w_level[..., 0] * err_state[..., 0]).sum() / w0
    loss_st_1 = (w_level[..., 1] * err_state[..., 1]).sum() / w1
    loss_state_level = 0.5 * (loss_st_0 + loss_st_1)

    # --------------------------------------------------------------------------
    # 3. Discrete Classification Loss (Cross-Entropy against true target bins)
    # --------------------------------------------------------------------------
    K = z_tuple[0].shape[-1]
    t0_cont = target_clip[..., 0].contiguous()
    t1_cont = target_clip[..., 1].contiguous()
    b0 = torch.clamp(torch.bucketize(t0_cont, edges_0) - 1, 0, K - 1).long()
    b1 = torch.clamp(torch.bucketize(t1_cont, edges_1) - 1, 0, K - 1).long()

    z0, z1 = z_tuple
    ce0 = F.cross_entropy(z0.reshape(-1, K), b0.reshape(-1), reduction="none").reshape(B, T)
    ce1 = F.cross_entropy(z1.reshape(-1, K), b1.reshape(-1), reduction="none").reshape(B, T)

    m_flat = mask.to(pred_direct.dtype)
    den_mask = m_flat.sum().clamp_min(eps)
    loss_state_0 = (m_flat * ce0).sum() / den_mask
    loss_state_1 = (m_flat * ce1).sum() / den_mask
    loss_state_ce = 0.5 * (loss_state_0 + loss_state_1)

    # --------------------------------------------------------------------------
    # 4. Jump Classification Loss (BCE on adjacent valid timesteps)
    # --------------------------------------------------------------------------
    dy = target_clip[:, 1:] - target_clip[:, :-1]  # (B, T-1, 2)
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred_direct.dtype)  # (B, T-1)
    q = (dy.abs() > tau).to(pred_direct.dtype)  # (B, T-1, 2)

    pw = torch.tensor([pos_weight_jump, pos_weight_jump], device=pred_direct.device, dtype=pred_direct.dtype)
    bce_jump = F.binary_cross_entropy_with_logits(u_jump[:, 1:], q, pos_weight=pw, reduction="none")
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * bce_jump[..., 0]).sum() / den_adj
        + (adj_valid * bce_jump[..., 1]).sum() / den_adj
    )

    # --------------------------------------------------------------------------
    # 5. Destination-State Loss (evaluated conditionally on actual jumps)
    # --------------------------------------------------------------------------
    d0, d1 = d_tuple
    d0_sub = d0[:, 1:]
    d1_sub = d1[:, 1:]
    b0_next = b0[:, 1:]
    b1_next = b1[:, 1:]

    jump_mask_0 = adj_valid * q[..., 0]
    jump_mask_1 = adj_valid * q[..., 1]
    den_j0 = jump_mask_0.sum()
    den_j1 = jump_mask_1.sum()

    ce_dest_0 = F.cross_entropy(d0_sub.reshape(-1, K), b0_next.reshape(-1), reduction="none").reshape(B, T - 1)
    ce_dest_1 = F.cross_entropy(d1_sub.reshape(-1, K), b1_next.reshape(-1), reduction="none").reshape(B, T - 1)

    loss_dest_0 = (jump_mask_0 * ce_dest_0).sum() / den_j0 if den_j0 > 0 else torch.zeros((), device=pred_direct.device, dtype=pred_direct.dtype)
    loss_dest_1 = (jump_mask_1 * ce_dest_1).sum() / den_j1 if den_j1 > 0 else torch.zeros((), device=pred_direct.device, dtype=pred_direct.dtype)
    loss_dest = 0.5 * (loss_dest_0 + loss_dest_1)

    # --------------------------------------------------------------------------
    # 6. Correlation Loss (Differentiable weighted Pearson correlation)
    # --------------------------------------------------------------------------
    loss_corr_d0 = compute_weighted_pearson_loss(pred_direct[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_d1 = compute_weighted_pearson_loss(pred_direct[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_dir = 0.5 * (loss_corr_d0 + loss_corr_d1)

    loss_corr_s0 = compute_weighted_pearson_loss(pred_state[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_s1 = compute_weighted_pearson_loss(pred_state[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_st = 0.5 * (loss_corr_s0 + loss_corr_s1)

    loss_corr = 0.5 * (loss_corr_dir + loss_corr_st)

    # --------------------------------------------------------------------------
    # 7. Distribution-Matching Loss (Differentiable CDF Loss, optional ablation)
    # --------------------------------------------------------------------------
    if lambda_cdf > 0.0 and cdf_thresholds is not None:
        loss_cdf_dir = compute_cdf_loss(
            pred_direct, target_clip, mask, cdf_thresholds, temperature=cdf_temp, eps=eps
        )
        loss_cdf_st = compute_cdf_loss(
            pred_state, target_clip, mask, cdf_thresholds, temperature=cdf_temp, eps=eps
        )
        loss_cdf = 0.5 * (loss_cdf_dir + loss_cdf_st)
    else:
        loss_cdf = torch.zeros((), device=pred_direct.device, dtype=pred_direct.dtype)

    # --------------------------------------------------------------------------
    # Total Combined Objective
    # --------------------------------------------------------------------------
    total_loss = (
        loss_direct
        + lambda_state_level * loss_state_level
        + lambda_state_ce * loss_state_ce
        + lambda_jump * loss_jump
        + lambda_dest * loss_dest
        + lambda_corr * loss_corr
        + lambda_cdf * loss_cdf
    )
    return total_loss, loss_direct, loss_state_level, loss_state_ce, loss_jump, loss_dest, loss_corr, loss_cdf


# ==============================================================================
# 4. Dataset Streaming and Caching
# ==============================================================================

def read_sequence(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Reads one full sequence from a parquet row group."""
    table = pf.read_row_group(group, use_threads=False)
    _, need_pred = validate_sequence(table)

    features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

    if not with_scored:
        return features, targets, None

    scored_mask = table["is_scored"].to_numpy().astype(bool)
    warmup_mask = np.arange(SEQUENCE_LENGTH) >= WARMUP
    mask = scored_mask & warmup_mask
    return features, targets, mask


def load_cached_validation(
    valid_parquet_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    """Caches held-out validation sequences in memory."""
    pf = pq.ParquetFile(str(valid_parquet_path))
    num_groups = pf.num_row_groups
    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(num_groups), min(n_seqs, num_groups)))

    val_feats, val_targs, val_masks = [], [], []
    for g_idx in sampled_indices:
        f, t, m = read_sequence(pf, g_idx, with_scored=True)
        val_feats.append(f)
        val_targs.append(t)
        val_masks.append(m)

    return val_feats, val_targs, val_masks, sampled_indices


# ==============================================================================
# 5. Exponential Moving Average (EMA)
# ==============================================================================

class ModelEMA:
    """Maintains shadow exponential moving average of model weights."""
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
# 6. Evaluation and Gamma Sweep
# ==============================================================================

@torch.no_grad()
def evaluate_direct_and_state(
    model: nn.Module,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Runs chunked evaluation and returns raw direct, state, target, and discrete state logits arrays."""
    model.eval()
    all_direct_0, all_direct_1 = [], []
    all_state_0, all_state_1 = [], []
    all_logits_0, all_logits_1 = [], []
    all_targs_0, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, 128, device=device)
        h1 = torch.zeros(1, 1, 128, device=device)
        seq_direct, seq_state = [], []
        seq_log_0, seq_log_1 = [], []

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            x_chunk = torch.from_numpy(feats[s:e]).unsqueeze(0).to(device)
            p_dir, p_st, z_tup, _, _, h0, h1 = model(x_chunk, h0, h1)
            seq_direct.append(p_dir.squeeze(0).cpu().numpy())
            seq_state.append(p_st.squeeze(0).cpu().numpy())
            seq_log_0.append(z_tup[0].squeeze(0).cpu().numpy())
            seq_log_1.append(z_tup[1].squeeze(0).cpu().numpy())

        full_direct = np.vstack(seq_direct)
        full_state = np.vstack(seq_state)
        full_log_0 = np.vstack(seq_log_0)
        full_log_1 = np.vstack(seq_log_1)
        valid_idx = np.where(mask)[0]

        if len(valid_idx) > 0:
            all_direct_0.append(full_direct[valid_idx, 0])
            all_direct_1.append(full_direct[valid_idx, 1])
            all_state_0.append(full_state[valid_idx, 0])
            all_state_1.append(full_state[valid_idx, 1])
            all_logits_0.append(full_log_0[valid_idx])
            all_logits_1.append(full_log_1[valid_idx])
            all_targs_0.append(targets[valid_idx, 0])
            all_targs_1.append(targets[valid_idx, 1])

    p_dir_0 = np.concatenate(all_direct_0)
    p_dir_1 = np.concatenate(all_direct_1)
    p_st_0 = np.concatenate(all_state_0)
    p_st_1 = np.concatenate(all_state_1)
    val_log_0 = np.concatenate(all_logits_0, axis=0)
    val_log_1 = np.concatenate(all_logits_1, axis=0)
    t_0 = np.concatenate(all_targs_0)
    t_1 = np.concatenate(all_targs_1)

    preds_direct = np.stack([p_dir_0, p_dir_1], axis=-1)
    preds_state = np.stack([p_st_0, p_st_1], axis=-1)
    targets = np.stack([t_0, t_1], axis=-1)
    return preds_direct, preds_state, targets, val_log_0, val_log_1


def diagnose_state_occupancy(
    val_targets: np.ndarray,
    val_logits_0: np.ndarray,
    val_logits_1: np.ndarray,
    centers_0: np.ndarray,
    edges_0: np.ndarray,
    train_freqs_0: np.ndarray,
    centers_1: np.ndarray,
    edges_1: np.ndarray,
    train_freqs_1: np.ndarray,
    top_n: int = 10,
):
    """
    Diagnostic tracking the predicted frequency of each recurring state against
    its empirical training and validation frequency.
    Determines whether missing peaks come from incorrect state occupancy or
    from averaging across multiple states during prediction.
    """
    for target_idx, (t_name, val_t, val_log, centers, edges, train_f) in enumerate([
        ("Target 0 (t0)", val_targets[:, 0], val_logits_0, centers_0, edges_0, train_freqs_0),
        ("Target 1 (t1)", val_targets[:, 1], val_logits_1, centers_1, edges_1, train_freqs_1),
    ]):
        K = len(centers)
        N = len(val_t)

        # Ground truth validation state assignment
        b_val = np.clip(np.digitize(val_t, edges) - 1, 0, K - 1)
        val_true_freq = np.bincount(b_val, minlength=K) / float(N)

        # Hard predicted state occupancy (argmax)
        hard_preds = np.argmax(val_log, axis=-1)
        val_hard_freq = np.bincount(hard_preds, minlength=K) / float(N)

        # Soft predicted mass (softmax expectation)
        z_max = np.max(val_log, axis=-1, keepdims=True)
        exp_z = np.exp(val_log - z_max)
        probs = exp_z / np.sum(exp_z, axis=-1, keepdims=True)
        val_soft_freq = np.mean(probs, axis=0)

        # Top recurring states by empirical training frequency
        top_k = np.argsort(train_f)[-top_n:][::-1]

        print(f"\n==========================================================================================")
        print(f" Recurring State Occupancy Diagnostic: {t_name}")
        print(f" State | Center  | Train Freq | Val True | Val Hard | Val Soft | Hard/True | Soft/True | Diagnosis")
        print(f"-------+---------+------------+----------+----------+----------+-----------+-----------+-----------------------------")
        for k in top_k:
            c_val = centers[k]
            f_tr = train_f[k] * 100.0
            f_vt = val_true_freq[k] * 100.0
            f_vh = val_hard_freq[k] * 100.0
            f_vs = val_soft_freq[k] * 100.0

            r_hard = (f_vh / f_vt) if f_vt > 0.01 else 1.0
            r_soft = (f_vs / f_vt) if f_vt > 0.01 else 1.0

            if r_hard >= 0.80 and r_soft >= 0.80:
                diag = "Accurate State (Soft averaging blurs)"
            elif r_hard >= 0.50:
                diag = "Moderate Occupancy"
            else:
                diag = "Under-Occupied (Cross-entropy diluted)"

            print(f"{k:5d}  | {c_val:7.4f} | {f_tr:8.2f}%  | {f_vt:6.2f}%  | {f_vh:6.2f}%  | {f_vs:6.2f}%  |   {r_hard:5.2f}   |   {r_soft:5.2f}   | {diag}")
        print(f"==========================================================================================")


def sweep_gamma_and_calibrate(
    preds_direct: np.ndarray,
    preds_state: np.ndarray,
    targets: np.ndarray,
    gamma_candidates: List[float] = [0.0, 0.25, 0.5, 0.75, 1.0],
) -> Tuple[np.ndarray, float, float, float, np.ndarray, np.ndarray, float]:
    """
    Sweeps blending parameter gamma across {0.0, 0.25, 0.5, 0.75, 1.0}.
    Evaluates both shared gamma and per-target (gamma_0, gamma_1) grid.
    Fits affine calibration to maximize Weighted Pearson.
    Returns (best_gamma_vec, best_raw_wp, r0, r1, best_alpha, best_beta, best_cal_wp).
    """
    best_gamma_vec = np.array([0.0, 0.0], dtype=np.float32)
    best_raw_wp = -1.0
    best_r0 = -1.0
    best_r1 = -1.0
    best_blend = preds_direct

    # 1. Evaluate per-target grid (gamma_0, gamma_1)
    for g0 in gamma_candidates:
        blend_0 = (1.0 - g0) * preds_direct[:, 0] + g0 * preds_state[:, 0]
        r0 = weighted_pearson(targets[:, 0], blend_0)
        for g1 in gamma_candidates:
            blend_1 = (1.0 - g1) * preds_direct[:, 1] + g1 * preds_state[:, 1]
            r1 = weighted_pearson(targets[:, 1], blend_1)
            wp = 0.5 * (r0 + r1)
            if wp > best_raw_wp:
                best_raw_wp = wp
                best_gamma_vec = np.array([g0, g1], dtype=np.float32)
                best_r0 = r0
                best_r1 = r1
                best_blend = np.stack([blend_0, blend_1], axis=-1)

    # 2. Fit affine calibration on best blended predictions
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    cal_rs = []

    for j in range(2):
        p_j = best_blend[:, j]
        t_j = targets[:, j]
        best_r = weighted_pearson(t_j, p_j)
        best_a = 1.0
        best_b = 0.0

        for a_cand in np.linspace(0.80, 1.35, 29):
            p_cand = np.clip(p_j * a_cand, -2.0, 2.0)
            r_cand = weighted_pearson(t_j, p_cand)
            if r_cand > best_r:
                best_r = r_cand
                best_a = float(a_cand)

        best_alphas[j] = best_a
        best_betas[j] = best_b
        cal_rs.append(best_r)

    best_cal_wp = 0.5 * (cal_rs[0] + cal_rs[1])
    return (
        best_gamma_vec,
        best_raw_wp,
        best_r0,
        best_r1,
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
        best_cal_wp,
    )


# ==============================================================================
# 7. ONNX Export & Packaging
# ==============================================================================

def export_submission_package(
    model: DiscreteResConnectomeGRU,
    gamma: Union[float, np.ndarray, torch.Tensor],
    alpha: np.ndarray,
    beta: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    """
    Exports single-step CalibratedDiscreteStepModel to ONNX and packages submission.zip.
    Prunes jump and destination auxiliary heads from the exported computational graph.
    """
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedDiscreteStepModel(model, gamma=gamma, alpha=alpha, beta=beta).eval()

    dummy_x = torch.zeros(1, 1, 112, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, 128, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, 128, dtype=torch.float32)

    torch.onnx.export(
        step_model,
        (dummy_x, dummy_h0, dummy_h1),
        str(onnx_file),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["features", "hidden_0", "hidden_1"],
        output_names=["prediction", "next_hidden_0", "next_hidden_1"],
    )

    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)

    # Benchmark CPU latency
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "features": np.zeros((1, 1, 112), dtype=np.float32),
        "hidden_0": np.zeros((1, 1, 128), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, 128), dtype=np.float32),
    }

    for _ in range(50):
        session.run(None, ort_inputs)

    bench_steps = 1000
    t0 = time.time()
    for _ in range(bench_steps):
        session.run(None, ort_inputs)
    us_per_step = ((time.time() - t0) / bench_steps) * 1e6

    # Verify numerical parity with PyTorch
    with torch.no_grad():
        test_x = torch.randn(1, 1, 112, dtype=torch.float32)
        test_h0 = torch.randn(1, 1, 128, dtype=torch.float32)
        test_h1 = torch.randn(1, 1, 128, dtype=torch.float32)
        torch_pred, _, _ = step_model(test_x, test_h0, test_h1)

    ort_pred, _, _ = session.run(
        None,
        {
            "features": test_x.numpy(),
            "hidden_0": test_h0.numpy(),
            "hidden_1": test_h1.numpy(),
        },
    )
    max_diff = float(np.max(np.abs(torch_pred.numpy() - ort_pred)))

    # Write solution.py
    solution_code = '''"""
Competition submission solution for DiscreteResConnectomeGRU.
Runs single-step inference with 2-layer GRU hidden states (hidden_0, hidden_1).
Runs on single-threaded CPU ONNX Runtime.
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
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)

        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")

        prediction, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {
                "features": state.reshape(1, 1, 112),
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            },
        )

        if not data_point.need_prediction:
            return None

        # Return length-2 float32 array in [t0, t1] order
        return np.asarray(prediction[0, 0], dtype=np.float32)
'''
    sol_file = art_path / "solution.py"
    sol_file.write_text(solution_code, encoding="utf-8")

    zip_dst = Path(output_zip_path)
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sol_file, arcname="solution.py")
        zf.write(onnx_file, arcname="model.onnx")

    print(f"ONNX vs. PyTorch Maximum Discrepancy: {max_diff:.8f}")
    print(f"Single-step Inference Latency: {us_per_step:.2f} microseconds / step")
    est_total_min = (us_per_step * 25.6e6) / 1e6 / 60
    print(f"Estimated Test Set (25.6M steps) Runtime: {est_total_min:.1f} minutes")
    print(f"Successfully packaged -> {zip_dst.resolve()}")
    return zip_dst, us_per_step


# ==============================================================================
# 8. Main Training Loop
# ==============================================================================

def train_discrete_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_discrete_resgru",
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    K: int = 128,
    lambda_state_level: float = 1.0,
    lambda_state_ce: float = 0.05,
    lambda_jump: float = 0.01,
    lambda_dest: float = 0.05,
    lambda_corr: float = 0.05,
    lambda_cdf: float = 0.01,
    cdf_temp: float = 0.05,
    cdf_thresholds: int = 64,
    tau: float = 0.05,
    merge_tol: float = 1e-3,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Distribution-Aware Discrete-State Residual ResGRU")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(f" Discrete states K: {K}, tau: {tau}, merge_tol: {merge_tol}")
    print(f" Multi-Task Loss: lambda_state_level={lambda_state_level}, lambda_state_ce={lambda_state_ce}, lambda_jump={lambda_jump}, lambda_dest={lambda_dest}, lambda_corr={lambda_corr}, lambda_cdf={lambda_cdf}")
    print(f" CDF Alignment: temperature={cdf_temp}, thresholds={cdf_thresholds}")
    print(f" Include valid in training: {include_valid}")
    print("=" * 70)

    # 1. Derive adaptive discrete bins from training data only
    c0, w0, e0, train_freqs_0, c1, w1, e1, train_freqs_1 = compute_distribution_aware_bins(
        train_path, n_seqs=300, K=K, merge_tol=merge_tol
    )

    # Fixed thresholds spanning [-2.0, 2.0] for marginal CDF matching
    cdf_thr_tensor = torch.linspace(-2.0, 2.0, cdf_thresholds, device=device)

    # 2. Cache validation sequences
    print(f"\nCaching {n_val_seqs} held-out validation sequences...")
    t_val_start = time.time()
    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=n_val_seqs, seed=42
    )
    print(f"Cached {len(val_feats)} validation sequences in {time.time() - t_val_start:.1f}s.")

    # 3. Build training sources list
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

    # 4. Initialize Model, Optimizer, Scheduler, EMA
    model = DiscreteResConnectomeGRU(
        c0=c0,
        w0=w0,
        e0=e0,
        c1=c1,
        w1=w1,
        e1=e1,
        input_dim=112,
        hidden_dim=128,
        head_dim=64,
        K=K,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"DiscreteResConnectomeGRU parameters: {n_params:,}")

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

    print("\nTraining schedule:")
    print(f"  Batches / epoch: {batches_per_epoch} (batch_size={batch_size})")
    print(f"  TBPTT chunks / seq: {chunks_per_seq} (chunk_len={chunk_len})")
    print(f"  Total optimizer steps: {total_steps}")

    best_val_wp = -1.0
    best_gamma = np.array([0.0, 0.0], dtype=np.float32)
    best_alpha = np.array([1.0, 1.0], dtype=np.float32)
    best_beta = np.array([0.0, 0.0], dtype=np.float32)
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
        epoch_dir = 0.0
        epoch_st_lev = 0.0
        epoch_st_ce = 0.0
        epoch_jump = 0.0
        epoch_dest = 0.0
        epoch_corr = 0.0
        epoch_cdf = 0.0
        n_batches = 0

        for b_start in range(0, total_seqs, batch_size):
            b_end = min(b_start + batch_size, total_seqs)
            batch_pairs = train_sources[b_start:b_end]
            B = len(batch_pairs)

            feats_list, targs_list = [], []
            for pf, g in batch_pairs:
                f, t, _ = read_sequence(pf, g, with_scored=False)
                feats_list.append(f)
                targs_list.append(t)

            feats_b = torch.from_numpy(np.stack(feats_list)).to(device)
            targs_b = torch.from_numpy(np.stack(targs_list)).to(device)

            h0 = torch.zeros(1, B, 128, device=device)
            h1 = torch.zeros(1, B, 128, device=device)

            batch_tot_loss = 0.0
            batch_tot_dir = 0.0
            batch_tot_st_lev = 0.0
            batch_tot_st_ce = 0.0
            batch_tot_jump = 0.0
            batch_tot_dest = 0.0
            batch_tot_corr = 0.0
            batch_tot_cdf = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_direct, pred_state, z_tuple, u_jump, d_tuple, next_h0, next_h1 = model(
                        x_chunk, h0, h1
                    )
                    tot_loss, l_dir, l_st_lev, l_st_ce, l_jmp, l_dst, l_corr, l_cdf = discrete_multi_task_loss(
                        pred_direct=pred_direct,
                        pred_state=pred_state,
                        z_tuple=z_tuple,
                        u_jump=u_jump,
                        d_tuple=d_tuple,
                        target=y_chunk,
                        mask=m_chunk,
                        edges_0=model.edges_0,
                        edges_1=model.edges_1,
                        cdf_thresholds=cdf_thr_tensor,
                        lambda_state_level=lambda_state_level,
                        lambda_state_ce=lambda_state_ce,
                        lambda_jump=lambda_jump,
                        lambda_dest=lambda_dest,
                        lambda_corr=lambda_corr,
                        lambda_cdf=lambda_cdf,
                        cdf_temp=cdf_temp,
                        tau=tau,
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

                batch_tot_loss += tot_loss.item()
                batch_tot_dir += l_dir.item()
                batch_tot_st_lev += l_st_lev.item()
                batch_tot_st_ce += l_st_ce.item()
                batch_tot_jump += l_jmp.item()
                batch_tot_dest += l_dst.item()
                batch_tot_corr += l_corr.item()
                batch_tot_cdf += l_cdf.item()

            n_batches += 1
            epoch_loss += batch_tot_loss / chunks_per_seq
            epoch_dir += batch_tot_dir / chunks_per_seq
            epoch_st_lev += batch_tot_st_lev / chunks_per_seq
            epoch_st_ce += batch_tot_st_ce / chunks_per_seq
            epoch_jump += batch_tot_jump / chunks_per_seq
            epoch_dest += batch_tot_dest / chunks_per_seq
            epoch_corr += batch_tot_corr / chunks_per_seq
            epoch_cdf += batch_tot_cdf / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_l = epoch_loss / n_batches
                avg_dir = epoch_dir / n_batches
                avg_st_lev = epoch_st_lev / n_batches
                avg_st_ce = epoch_st_ce / n_batches
                avg_jmp = epoch_jump / n_batches
                avg_dst = epoch_dest / n_batches
                avg_corr = epoch_corr / n_batches
                avg_cdf = epoch_cdf / n_batches
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_l:.4f} (Dir: {avg_dir:.4f}, StLev: {avg_st_lev:.4f}, StCE: {avg_st_ce:.4f}, Jmp: {avg_jmp:.4f}, Dst: {avg_dst:.4f}, Corr: {avg_corr:.4f}, CDF: {avg_cdf:.4f}) | "
                    f"LR: {cur_lr:.2e}"
                )

        # Post-epoch evaluation using EMA weights and validation gamma sweep
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model)
        ema.apply_to(val_model)
        val_model.to(device)

        preds_dir, preds_st, val_targets, val_log_0, val_log_1 = evaluate_direct_and_state(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )

        # Diagnose recurring state occupancy vs empirical training & validation frequencies
        diagnose_state_occupancy(
            val_targets=val_targets,
            val_logits_0=val_log_0,
            val_logits_1=val_log_1,
            centers_0=c0,
            edges_0=e0,
            train_freqs_0=train_freqs_0,
            centers_1=c1,
            edges_1=e1,
            train_freqs_1=train_freqs_1,
            top_n=10,
        )

        # Sweep shared gamma in {0.0, 0.25, 0.5, 0.75, 1.0}
        print("Sweeping shared blending parameter gamma in {0.0, 0.25, 0.5, 0.75, 1.0}:")
        for g_cand in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cand_blend = (1.0 - g_cand) * preds_dir + g_cand * preds_st
            r0_c = weighted_pearson(val_targets[:, 0], cand_blend[:, 0])
            r1_c = weighted_pearson(val_targets[:, 1], cand_blend[:, 1])
            print(f"  gamma = {g_cand:4.2f} -> Raw WP: {0.5 * (r0_c + r1_c):.6f} (t0: {r0_c:.6f}, t1: {r1_c:.6f})")

        opt_gamma_vec, raw_wp, r0, r1, alpha_opt, beta_opt, cal_wp = sweep_gamma_and_calibrate(
            preds_dir, preds_st, val_targets, gamma_candidates=[0.0, 0.25, 0.5, 0.75, 1.0]
        )
        print(f"Selected Optimal Gamma: [{opt_gamma_vec[0]:.2f}, {opt_gamma_vec[1]:.2f}] | Raw WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")
        print(f"Calibrated WP: {cal_wp:.6f} (alpha: {alpha_opt}, beta: {beta_opt})")

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            best_gamma = opt_gamma_vec
            best_alpha = alpha_opt
            best_beta = beta_opt
            ckpt_path = art_dir / "resgru_discrete_best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": val_model.state_dict(),
                    "gamma": opt_gamma_vec,
                    "cal_wp": cal_wp,
                    "alpha": alpha_opt,
                    "beta": beta_opt,
                },
                ckpt_path,
            )
            print(f"Saved new best checkpoint -> {ckpt_path.name}")

            # Export pruned CalibratedDiscreteStepModel to ONNX
            export_submission_package(
                val_model.cpu(),
                gamma=best_gamma,
                alpha=best_alpha,
                beta=best_beta,
                output_zip_path=art_dir / "submission_discrete_resgru_smoketest.zip" if smoke_test else Path("submission_discrete_resgru.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)

    print("\n" + "=" * 70)
    print(" Final Discrete ResGRU Training Summary")
    print("=" * 70)
    print(f"Best Calibrated Validation WP: {best_val_wp:.6f}")
    print(f"Optimal Gamma: [{best_gamma[0]:.2f}, {best_gamma[1]:.2f}]")
    print(f"Optimal Alpha: {best_alpha}, Optimal Beta: {best_beta}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Distribution-Aware Discrete-State Residual ResGRU")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--K", type=int, default=128)
    parser.add_argument("--lambda-state-level", type=float, default=1.0)
    parser.add_argument("--lambda-state-ce", type=float, default=0.05)
    parser.add_argument("--lambda-jump", type=float, default=0.01)
    parser.add_argument("--lambda-dest", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.05)
    parser.add_argument("--lambda-cdf", type=float, default=0.01)
    parser.add_argument("--cdf-temp", type=float, default=0.05)
    parser.add_argument("--cdf-thresholds", type=int, default=64)
    parser.add_argument("--merge-tol", type=float, default=1e-3)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_discrete_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        K=args.K,
        lambda_state_level=args.lambda_state_level,
        lambda_state_ce=args.lambda_state_ce,
        lambda_jump=args.lambda_jump,
        lambda_dest=args.lambda_dest,
        lambda_corr=args.lambda_corr,
        lambda_cdf=args.lambda_cdf,
        cdf_temp=args.cdf_temp,
        cdf_thresholds=args.cdf_thresholds,
        merge_tol=args.merge_tol,
        tau=args.tau,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
