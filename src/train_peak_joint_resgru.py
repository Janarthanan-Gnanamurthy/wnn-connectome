"""
Training Script for Peak-Conditioned Joint-State ResGRU with Multi-Task Learning.

Architecture:
  1. Shared Backbone:
     - Monolithic Linear(112, 128) input projection + LayerNorm.
     - 2-layer Pre-Norm Residual GRU (hidden_dim=128, head_dim=64).
     - Shared temporal representation h_t in R^128.
     - Causal sequence processing with standard two-layer GRU recurrent state (hidden_0, hidden_1).
  2. Training-Data Peak Discovery:
     - Discovers persistent modes independently for t0 and t1 using smoothed density histograms.
     - Constructs peak states from local maxima and their basin boundaries.
     - Fills low-density tails and continuous gaps with adaptive quantile states.
     - Derives joint-state labels from observed target pairs, preserving the empirical dependency between t0 and t1.
  3. Multi-Task Heads:
     - Direct Regression Head: Linear(128, 64) -> GELU -> Linear(64, 2) predicting t0 and t1 directly (v2 anchor).
     - Peak-State Classification Head: Separate MLP(128 -> 64 -> K_j) producing logits z^{peak}_{t,j}.
     - Joint-State Classification Head: MLP(128 -> 128 -> 64 -> K_joint) producing logits over empirical joint states.
     - Peak-Conditioned Residual Head: Separate MLP(128 -> 64 -> K_j) with Tanh predicting bounded residuals r_{t,j,k} in [-0.5, 0.5].
       Supervised only for the ground-truth state assigned to each valid sample using Huber loss.
     - Jump Transition Head (Auxiliary): MLP(128 -> 64 -> 2) predicting P(|Delta y_j| > tau).
  4. Prediction Formulation:
     - y_hat^{peak}_{t,j} = sum_{k=1}^{K_j} p^{peak}_{t,j,k} * (c_{j,k} + s_{j,k} * r_{t,j,k})
     - y_hat_{t,j} = (1 - gamma_j) * y_hat^{direct}_{t,j} + gamma_j * y_hat^{peak}_{t,j}
     - Sweeps gamma on held-out validation data across {0.0, 0.25, 0.5, 0.75, 1.0}.
  5. Inference / ONNX:
     - Exports shared backbone, direct regression head, peak-state head, residual head, blending, and in-graph affine calibration.
     - Prunes auxiliary jump head and joint classification head from inference graph.
     - Zero state accumulation drift: uses standard two-layer GRU recurrent states (hidden_0, hidden_1).

Loss Function:
  L_total = L_direct + lambda_peak * L_peak_ce + lambda_joint * L_joint_ce
            + lambda_local * L_local + lambda_jump * L_jump + lambda_corr * L_corr
  - L_direct: Balanced weighted MSE on direct regression head (w = |y|m).
  - L_peak_ce: CrossEntropy on peak-state distribution against true assigned peak basin b_{t,j}.
  - L_joint_ce: CrossEntropy on joint-state distribution against observed joint state label.
  - L_local: Huber loss on predicted residual for ground-truth state against true deviation.
  - L_jump: BCEWithLogits on jump logits against 1(|Delta y_t| > tau) on adjacent valid steps.
  - L_corr: Differentiable weighted Pearson correlation loss matching official evaluation weights.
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
# 1. Training-Data Peak Discovery & Joint State Inventory
# ==============================================================================

def discover_peak_states_for_target(
    arr: np.ndarray,
    name: str,
    K_target: int = 64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Discovers persistent local density modes, basin boundaries, and local residual scales.
    Uses smoothed histogram to identify peaks, and fills remaining continuous regions
    with adaptive quantiles to form K_target contiguous basins.
    """
    # 1. High-resolution smoothed histogram
    counts, edges = np.histogram(arr, bins=1000, range=(-2.0, 2.0))
    kernel = np.ones(9) / 9.0
    smooth = np.convolve(counts.astype(float), kernel, mode="same")

    # 2. Local maxima (peaks)
    peak_candidates = []
    for i in range(1, len(smooth) - 1):
        if smooth[i] > smooth[i - 1] and smooth[i] > smooth[i + 1] and smooth[i] > 200:
            val = 0.5 * (edges[i] + edges[i + 1])
            peak_candidates.append((val, smooth[i]))

    # Also detect exact recurring discrete values (e.g. 0.0, -0.657, etc.)
    mode_counts = Counter(np.round(arr, 3))
    for val, cnt in mode_counts.most_common(25):
        if cnt > 1000:
            peak_candidates.append((float(val), float(cnt)))

    # Deduplicate peaks closer than 0.04
    peak_candidates = sorted(peak_candidates, key=lambda x: x[1], reverse=True)
    peaks = []
    for val, _ in peak_candidates:
        if not any(abs(val - p) < 0.04 for p in peaks):
            peaks.append(val)
    peaks = sorted(peaks)

    # 3. Fill remaining slots with empirical quantiles for tail & continuous coverage
    needed = max(0, K_target - len(peaks))
    quantiles = np.quantile(arr, np.linspace(0.01, 0.99, needed))

    all_centers = sorted(list(peaks) + list(quantiles))
    unique_centers = []
    for c in all_centers:
        if not unique_centers or abs(c - unique_centers[-1]) > 0.01:
            unique_centers.append(c)

    if len(unique_centers) < K_target:
        extra = np.linspace(-1.99, 1.99, K_target - len(unique_centers) + 2)[1:-1]
        unique_centers = sorted(unique_centers + list(extra))[:K_target]
    elif len(unique_centers) > K_target:
        unique_centers = sorted(unique_centers)[:K_target]

    centers = np.array(unique_centers, dtype=np.float32)

    # Basin boundaries
    mids = 0.5 * (centers[:-1] + centers[1:])
    basin_edges = np.concatenate([[-2.5], mids, [2.5]]).astype(np.float32)

    # Compute local scales (max of 2*std and basin width, with minimum 0.05)
    labels = np.clip(np.digitize(arr, basin_edges) - 1, 0, K_target - 1)
    scales = np.zeros(K_target, dtype=np.float32)
    for k in range(K_target):
        pts = arr[labels == k]
        width = float(basin_edges[k + 1] - basin_edges[k])
        if len(pts) > 1:
            scales[k] = max(float(2.0 * np.std(pts)), width, 0.05)
        else:
            scales[k] = max(width, 0.05)

    print(f"  {name}: {K_target} peak/tail states discovered.")
    print(f"     Centers range: [{centers[0]:.4f}, {centers[-1]:.4f}]")
    print(f"     Scales range:  [{scales.min():.4f}, {scales.max():.4f}] (median: {np.median(scales):.4f})")
    return centers, basin_edges, scales


def discover_peak_and_joint_states(
    parquet_path: str | Path,
    n_seqs: int = 300,
    K_target: int = 64,
    K_joint: int = 128,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray,  # c0, edges0, s0
    np.ndarray, np.ndarray, np.ndarray,  # c1, edges1, s1
    np.ndarray,                          # joint_lookup: (K_target, K_target) -> int
    np.ndarray,                          # joint_centroids: (K_joint, 2)
]:
    """
    Samples training data and derives:
      1. Peak & tail states for t0 and t1.
      2. Joint states from top observed (b0, b1) target pair combinations.
    """
    pf = pq.ParquetFile(str(parquet_path))
    sample_seqs = min(n_seqs, pf.num_row_groups)
    print(f"Sampling {sample_seqs} sequences for Peak & Joint State Discovery...")

    t0_list, t1_list = [], []
    for g in range(sample_seqs):
        t = pf.read_row_group(g, columns=["t0", "t1", "need_prediction"])
        need = t["need_prediction"].to_numpy().astype(bool)
        t0_list.append(t["t0"].to_numpy()[need])
        t1_list.append(t["t1"].to_numpy()[need])

    t0_all = np.clip(np.concatenate(t0_list), -2.0, 2.0).astype(np.float32)
    t1_all = np.clip(np.concatenate(t1_list), -2.0, 2.0).astype(np.float32)

    c0, edges0, s0 = discover_peak_states_for_target(t0_all, "Target 0", K_target=K_target)
    c1, edges1, s1 = discover_peak_states_for_target(t1_all, "Target 1", K_target=K_target)

    # Quantize empirical pairs into marginal basin indices
    b0_all = np.clip(np.digitize(t0_all, edges0) - 1, 0, K_target - 1)
    b1_all = np.clip(np.digitize(t1_all, edges1) - 1, 0, K_target - 1)

    pairs = list(zip(b0_all, b1_all))
    c_pairs = Counter(pairs)
    top_pairs = [p for p, _ in c_pairs.most_common(K_joint)]

    # Compute empirical representative centroids for each top joint state
    top_centroids = np.zeros((K_joint, 2), dtype=np.float32)
    for idx, (p0, p1) in enumerate(top_pairs):
        top_centroids[idx, 0] = c0[p0]
        top_centroids[idx, 1] = c1[p1]

    # Build 2D lookup table: (K_target, K_target) -> joint_id
    pair_to_id = {p: idx for idx, p in enumerate(top_pairs)}
    lookup = np.zeros((K_target, K_target), dtype=np.int64)
    top_arr = np.array(top_pairs)  # (K_joint, 2)

    for i in range(K_target):
        for j in range(K_target):
            if (i, j) in pair_to_id:
                lookup[i, j] = pair_to_id[(i, j)]
            else:
                d = (top_arr[:, 0] - i) ** 2 + (top_arr[:, 1] - j) ** 2
                lookup[i, j] = np.argmin(d)

    cov = sum(c_pairs[p] for p in top_pairs) / len(pairs)
    print(f"  Joint States: {K_joint} compact empirical states cover {cov * 100:.2f}% of target pair density.")
    return c0, edges0, s0, c1, edges1, s1, lookup, top_centroids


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


class PeakJointResConnectomeGRU(nn.Module):
    """
    Peak-Conditioned Joint-State Residual ResGRU.
    Shared backbone: 2-layer Pre-Norm Residual GRU (dim=128, head_dim=64).
    Direct head: Linear(128, 64) -> GELU -> Linear(64, 2) predicting [t0, t1].
    Peak-state classification head: 2x MLP(128 -> 64 -> K_target).
    Joint-state classification head: MLP(128 -> 128 -> 64 -> K_joint).
    Peak-conditioned residual head: 2x MLP(128 -> 64 -> K_target) with Tanh bounded in [-0.5, 0.5].
    Jump transition head (auxiliary): MLP(128 -> 64 -> 2).
    """
    def __init__(
        self,
        c0: np.ndarray,
        e0: np.ndarray,
        s0: np.ndarray,
        c1: np.ndarray,
        e1: np.ndarray,
        s1: np.ndarray,
        joint_lookup: np.ndarray,
        input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        K_target: int = 64,
        K_joint: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.K_target = K_target
        self.K_joint = K_joint
        self.dropout = dropout

        # Buffers for target 0
        self.register_buffer("centers_0", torch.from_numpy(c0.reshape(1, 1, K_target)).float())
        self.register_buffer("edges_0", torch.from_numpy(e0).float())
        self.register_buffer("scales_0", torch.from_numpy(s0.reshape(1, 1, K_target)).float())

        # Buffers for target 1
        self.register_buffer("centers_1", torch.from_numpy(c1.reshape(1, 1, K_target)).float())
        self.register_buffer("edges_1", torch.from_numpy(e1).float())
        self.register_buffer("scales_1", torch.from_numpy(s1.reshape(1, 1, K_target)).float())

        # Joint state lookup buffer
        self.register_buffer("joint_lookup", torch.from_numpy(joint_lookup).long())

        # 1. Monolithic input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. 2-layer Pre-Norm Residual GRU backbone
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout),
            PreNormGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Direct regression head: 128 -> 64 -> 2
        self.head_direct = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 2),
        )

        # 5. Peak-state classification heads: separate MLP 128 -> 64 -> K_target per target
        self.head_peak = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K_target),
            ),
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K_target),
            ),
        ])

        # 6. Joint-state classification head: MLP 128 -> 128 -> 64 -> K_joint
        self.head_joint = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, K_joint),
        )

        # 7. Peak-conditioned residual heads: separate MLP 128 -> 64 -> K_target per target
        self.head_residual = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K_target),
            ),
            nn.Sequential(
                nn.Linear(hidden_dim, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, K_target),
            ),
        ])

        # 8. Jump transition head (auxiliary): MLP 128 -> 64 -> 2
        self.head_jump = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2),
        )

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
        torch.Tensor,                  # pred_peak_soft: (B, T, 2)
        Tuple[torch.Tensor, torch.Tensor],  # z_peak: (z0, z1), logits (B, T, K_target)
        torch.Tensor,                  # z_joint: logits (B, T, K_joint)
        Tuple[torch.Tensor, torch.Tensor],  # r_tuple: (r0, r1), residuals (B, T, K_target)
        Optional[torch.Tensor],        # u_jump: jump logits (B, T, 2)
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

        # 2. Peak-state prediction
        # Target 0
        z0 = self.head_peak[0](h)
        p0 = F.softmax(z0, dim=-1)
        r0 = 0.5 * torch.tanh(self.head_residual[0](h))  # bounded in [-0.5, 0.5]
        cand0 = self.centers_0 + self.scales_0 * r0
        pred_pk_0 = (p0 * cand0).sum(dim=-1, keepdim=True)

        # Target 1
        z1 = self.head_peak[1](h)
        p1 = F.softmax(z1, dim=-1)
        r1 = 0.5 * torch.tanh(self.head_residual[1](h))
        cand1 = self.centers_1 + self.scales_1 * r1
        pred_pk_1 = (p1 * cand1).sum(dim=-1, keepdim=True)

        pred_peak_soft = torch.cat([pred_pk_0, pred_pk_1], dim=-1)

        # 3. Joint-state logits
        z_joint = self.head_joint(h)

        if not self.training:
            return pred_direct, pred_peak_soft, (z0, z1), z_joint, (r0, r1), None, next_h0, next_h1

        # Auxiliary jump head for training
        u_jump = self.head_jump(h)

        return pred_direct, pred_peak_soft, (z0, z1), z_joint, (r0, r1), u_jump, next_h0, next_h1

    def forward_step(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        gamma: Union[float, torch.Tensor] = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass for ONNX deployment (features: 1, 1, 112).
        Auxiliary jump head and joint head are bypassed.
        Blends direct and peak predictions using parameter gamma: (1, 1, 2).
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        pred_direct = self.head_direct(h)

        # Peak prediction
        p0 = F.softmax(self.head_peak[0](h), dim=-1)
        r0 = 0.5 * torch.tanh(self.head_residual[0](h))
        pred_pk_0 = (p0 * (self.centers_0 + self.scales_0 * r0)).sum(dim=-1, keepdim=True)

        p1 = F.softmax(self.head_peak[1](h), dim=-1)
        r1 = 0.5 * torch.tanh(self.head_residual[1](h))
        pred_pk_1 = (p1 * (self.centers_1 + self.scales_1 * r1)).sum(dim=-1, keepdim=True)

        pred_peak = torch.cat([pred_pk_0, pred_pk_1], dim=-1)

        if not isinstance(gamma, torch.Tensor):
            gamma_t = torch.tensor([gamma, gamma], dtype=h.dtype, device=h.device).reshape(1, 1, 2)
        else:
            gamma_t = gamma.to(dtype=h.dtype, device=h.device).reshape(1, 1, 2)

        pred_blend = (1.0 - gamma_t) * pred_direct + gamma_t * pred_peak
        return pred_blend, next_h0, next_h1


class CalibratedPeakJointStepModel(nn.Module):
    """
    Self-contained single-step inference model with in-graph affine calibration.
    Computes:
      calibrated_pred = clamp(y_blend * alpha + beta, -2.0, 2.0)
    Directly exportable to ONNX for 1-thread deployment.
    """
    def __init__(
        self,
        model: PeakJointResConnectomeGRU,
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
# 3. Multi-Task Loss Function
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


def peak_joint_multi_task_loss(
    pred_direct: torch.Tensor,
    pred_peak: torch.Tensor,
    z_peak_tuple: Tuple[torch.Tensor, torch.Tensor],
    z_joint: torch.Tensor,
    r_tuple: Tuple[torch.Tensor, torch.Tensor],
    u_jump: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    edges_0: torch.Tensor,
    edges_1: torch.Tensor,
    centers_0: torch.Tensor,
    centers_1: torch.Tensor,
    scales_0: torch.Tensor,
    scales_1: torch.Tensor,
    joint_lookup: torch.Tensor,
    lambda_peak: float = 0.05,
    lambda_joint: float = 0.05,
    lambda_local: float = 0.10,
    lambda_jump: float = 0.01,
    lambda_corr: float = 0.05,
    tau: float = 0.05,
    pos_weight_jump: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total multi-task loss with peak and joint state supervision:
      L_total = L_direct
              + lambda_peak * L_peak_ce
              + lambda_joint * L_joint_ce
              + lambda_local * L_local
              + lambda_jump * L_jump
              + lambda_corr * L_corr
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
    # 2. Peak-State Classification Loss (Cross-Entropy against true peak basin)
    # --------------------------------------------------------------------------
    K_target = z_peak_tuple[0].shape[-1]
    t0_cont = target_clip[..., 0].contiguous()
    t1_cont = target_clip[..., 1].contiguous()

    b0 = torch.clamp(torch.bucketize(t0_cont, edges_0) - 1, 0, K_target - 1).long()
    b1 = torch.clamp(torch.bucketize(t1_cont, edges_1) - 1, 0, K_target - 1).long()

    z0, z1 = z_peak_tuple
    ce0 = F.cross_entropy(z0.reshape(-1, K_target), b0.reshape(-1), reduction="none").reshape(B, T)
    ce1 = F.cross_entropy(z1.reshape(-1, K_target), b1.reshape(-1), reduction="none").reshape(B, T)

    m_flat = mask.to(pred_direct.dtype)
    den_mask = m_flat.sum().clamp_min(eps)
    loss_pk_0 = (m_flat * ce0).sum() / den_mask
    loss_pk_1 = (m_flat * ce1).sum() / den_mask
    loss_peak_ce = 0.5 * (loss_pk_0 + loss_pk_1)

    # --------------------------------------------------------------------------
    # 3. Joint-State Classification Loss (Cross-Entropy against lookup state)
    # --------------------------------------------------------------------------
    K_joint = z_joint.shape[-1]
    b_joint = joint_lookup[b0, b1]  # (B, T)
    ce_joint = F.cross_entropy(z_joint.reshape(-1, K_joint), b_joint.reshape(-1), reduction="none").reshape(B, T)
    loss_joint_ce = (m_flat * ce_joint).sum() / den_mask

    # --------------------------------------------------------------------------
    # 4. Peak-Conditioned Residual Loss (Huber on ground-truth assigned state)
    # --------------------------------------------------------------------------
    r0, r1 = r_tuple  # (B, T, K_target)
    c0_flat = centers_0.squeeze()  # (K_target,)
    c1_flat = centers_1.squeeze()  # (K_target,)
    s0_flat = scales_0.squeeze()   # (K_target,)
    s1_flat = scales_1.squeeze()   # (K_target,)

    # True normalized deviations
    dev0 = torch.clamp((t0_cont - c0_flat[b0]) / s0_flat[b0], -0.5, 0.5)
    dev1 = torch.clamp((t1_cont - c1_flat[b1]) / s1_flat[b1], -0.5, 0.5)

    # Extract residual prediction for assigned ground truth state
    r0_sel = torch.gather(r0, 2, b0.unsqueeze(-1)).squeeze(-1)
    r1_sel = torch.gather(r1, 2, b1.unsqueeze(-1)).squeeze(-1)

    huber0 = F.huber_loss(r0_sel, dev0, reduction="none", delta=0.5)
    huber1 = F.huber_loss(r1_sel, dev1, reduction="none", delta=0.5)

    loss_loc_0 = (m_flat * huber0).sum() / den_mask
    loss_loc_1 = (m_flat * huber1).sum() / den_mask
    loss_local = 0.5 * (loss_loc_0 + loss_loc_1)

    # --------------------------------------------------------------------------
    # 5. Jump Classification Loss (BCE on adjacent valid timesteps)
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
    # 6. Correlation Loss (Differentiable weighted Pearson correlation)
    # --------------------------------------------------------------------------
    loss_corr_d0 = compute_weighted_pearson_loss(pred_direct[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_d1 = compute_weighted_pearson_loss(pred_direct[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_dir = 0.5 * (loss_corr_d0 + loss_corr_d1)

    loss_corr_p0 = compute_weighted_pearson_loss(pred_peak[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_p1 = compute_weighted_pearson_loss(pred_peak[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_pk = 0.5 * (loss_corr_p0 + loss_corr_p1)

    loss_corr = 0.5 * (loss_corr_dir + loss_corr_pk)

    # --------------------------------------------------------------------------
    # Total Combined Objective
    # --------------------------------------------------------------------------
    total_loss = (
        loss_direct
        + lambda_peak * loss_peak_ce
        + lambda_joint * loss_joint_ce
        + lambda_local * loss_local
        + lambda_jump * loss_jump
        + lambda_corr * loss_corr
    )
    return total_loss, loss_direct, loss_peak_ce, loss_joint_ce, loss_local, loss_jump, loss_corr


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
# 6. Evaluation and Candidate Formulation Comparison
# ==============================================================================

@torch.no_grad()
def evaluate_direct_and_peak(
    model: nn.Module,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Runs chunked evaluation and returns raw direct, peak, and target arrays."""
    model.eval()
    all_direct_0, all_direct_1 = [], []
    all_peak_0, all_peak_1 = [], []
    all_targs_0, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, 128, device=device)
        h1 = torch.zeros(1, 1, 128, device=device)
        seq_direct, seq_peak = [], []

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            x_chunk = torch.from_numpy(feats[s:e]).unsqueeze(0).to(device)
            p_dir, p_pk, _, _, _, _, h0, h1 = model(x_chunk, h0, h1)
            seq_direct.append(p_dir.squeeze(0).cpu().numpy())
            seq_peak.append(p_pk.squeeze(0).cpu().numpy())

        full_direct = np.vstack(seq_direct)
        full_peak = np.vstack(seq_peak)
        valid_idx = np.where(mask)[0]

        if len(valid_idx) > 0:
            all_direct_0.append(full_direct[valid_idx, 0])
            all_direct_1.append(full_direct[valid_idx, 1])
            all_peak_0.append(full_peak[valid_idx, 0])
            all_peak_1.append(full_peak[valid_idx, 1])
            all_targs_0.append(targets[valid_idx, 0])
            all_targs_1.append(targets[valid_idx, 1])

    p_dir_0 = np.concatenate(all_direct_0)
    p_dir_1 = np.concatenate(all_direct_1)
    p_pk_0 = np.concatenate(all_peak_0)
    p_pk_1 = np.concatenate(all_peak_1)
    t_0 = np.concatenate(all_targs_0)
    t_1 = np.concatenate(all_targs_1)

    preds_direct = np.stack([p_dir_0, p_dir_1], axis=-1)
    preds_peak = np.stack([p_pk_0, p_pk_1], axis=-1)
    targets = np.stack([t_0, t_1], axis=-1)
    return preds_direct, preds_peak, targets


def sweep_gamma_and_calibrate(
    preds_direct: np.ndarray,
    preds_peak: np.ndarray,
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
        blend_0 = (1.0 - g0) * preds_direct[:, 0] + g0 * preds_peak[:, 0]
        r0 = weighted_pearson(targets[:, 0], blend_0)
        for g1 in gamma_candidates:
            blend_1 = (1.0 - g1) * preds_direct[:, 1] + g1 * preds_peak[:, 1]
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
    model: PeakJointResConnectomeGRU,
    gamma: Union[float, np.ndarray, torch.Tensor],
    alpha: np.ndarray,
    beta: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    """
    Exports single-step CalibratedPeakJointStepModel to ONNX and packages submission.zip.
    Prunes jump and joint auxiliary heads from the exported computational graph.
    """
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedPeakJointStepModel(model, gamma=gamma, alpha=alpha, beta=beta).eval()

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
Competition submission solution for PeakJointResConnectomeGRU.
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

def train_peak_joint_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_peak_joint_resgru",
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    K_target: int = 64,
    K_joint: int = 128,
    lambda_peak: float = 0.05,
    lambda_joint: float = 0.05,
    lambda_local: float = 0.10,
    lambda_jump: float = 0.01,
    lambda_corr: float = 0.05,
    tau: float = 0.05,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Peak-Conditioned Joint-State ResGRU with Multi-Task Learning")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(f" Peak states K_target: {K_target}, Joint states K_joint: {K_joint}, tau: {tau}")
    print(f" Multi-Task Loss: lambda_peak={lambda_peak}, lambda_joint={lambda_joint}, lambda_local={lambda_local}, lambda_jump={lambda_jump}, lambda_corr={lambda_corr}")
    print(f" Include valid in training: {include_valid}")
    print("=" * 70)

    # 1. Peak Discovery and Joint State Inventory from training data only
    c0, edges0, s0, c1, edges1, s1, joint_lookup, joint_centroids = discover_peak_and_joint_states(
        train_path, n_seqs=300, K_target=K_target, K_joint=K_joint
    )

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
    model = PeakJointResConnectomeGRU(
        c0=c0,
        e0=edges0,
        s0=s0,
        c1=c1,
        e1=edges1,
        s1=s1,
        joint_lookup=joint_lookup,
        input_dim=112,
        hidden_dim=128,
        head_dim=64,
        K_target=K_target,
        K_joint=K_joint,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"PeakJointResConnectomeGRU parameters: {n_params:,}")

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
        epoch_pk_ce = 0.0
        epoch_jt_ce = 0.0
        epoch_local = 0.0
        epoch_jump = 0.0
        epoch_corr = 0.0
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
            batch_tot_pk_ce = 0.0
            batch_tot_jt_ce = 0.0
            batch_tot_local = 0.0
            batch_tot_jump = 0.0
            batch_tot_corr = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_direct, pred_peak, z_pk_tuple, z_joint, r_tuple, u_jump, next_h0, next_h1 = model(
                        x_chunk, h0, h1
                    )
                    tot_loss, l_dir, l_pk_ce, l_jt_ce, l_loc, l_jmp, l_corr = peak_joint_multi_task_loss(
                        pred_direct=pred_direct,
                        pred_peak=pred_peak,
                        z_peak_tuple=z_pk_tuple,
                        z_joint=z_joint,
                        r_tuple=r_tuple,
                        u_jump=u_jump,
                        target=y_chunk,
                        mask=m_chunk,
                        edges_0=model.edges_0,
                        edges_1=model.edges_1,
                        centers_0=model.centers_0,
                        centers_1=model.centers_1,
                        scales_0=model.scales_0,
                        scales_1=model.scales_1,
                        joint_lookup=model.joint_lookup,
                        lambda_peak=lambda_peak,
                        lambda_joint=lambda_joint,
                        lambda_local=lambda_local,
                        lambda_jump=lambda_jump,
                        lambda_corr=lambda_corr,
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
                batch_tot_pk_ce += l_pk_ce.item()
                batch_tot_jt_ce += l_jt_ce.item()
                batch_tot_local += l_loc.item()
                batch_tot_jump += l_jmp.item()
                batch_tot_corr += l_corr.item()

            n_batches += 1
            epoch_loss += batch_tot_loss / chunks_per_seq
            epoch_dir += batch_tot_dir / chunks_per_seq
            epoch_pk_ce += batch_tot_pk_ce / chunks_per_seq
            epoch_jt_ce += batch_tot_jt_ce / chunks_per_seq
            epoch_local += batch_tot_local / chunks_per_seq
            epoch_jump += batch_tot_jump / chunks_per_seq
            epoch_corr += batch_tot_corr / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_l = epoch_loss / n_batches
                avg_dir = epoch_dir / n_batches
                avg_pk_ce = epoch_pk_ce / n_batches
                avg_jt_ce = epoch_jt_ce / n_batches
                avg_loc = epoch_local / n_batches
                avg_jmp = epoch_jump / n_batches
                avg_corr = epoch_corr / n_batches
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_l:.4f} (Dir: {avg_dir:.4f}, PkCE: {avg_pk_ce:.4f}, JtCE: {avg_jt_ce:.4f}, Loc: {avg_loc:.4f}, Jmp: {avg_jmp:.4f}, Corr: {avg_corr:.4f}) | "
                    f"LR: {cur_lr:.2e}"
                )

        # Post-epoch evaluation using EMA weights and validation gamma sweep
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model)
        ema.apply_to(val_model)
        val_model.to(device)

        preds_dir, preds_pk, val_targets = evaluate_direct_and_peak(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )

        # Sweep shared gamma in {0.0, 0.25, 0.5, 0.75, 1.0}
        print("Sweeping shared blending parameter gamma in {0.0, 0.25, 0.5, 0.75, 1.0}:")
        for g_cand in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cand_blend = (1.0 - g_cand) * preds_dir + g_cand * preds_pk
            r0_c = weighted_pearson(val_targets[:, 0], cand_blend[:, 0])
            r1_c = weighted_pearson(val_targets[:, 1], cand_blend[:, 1])
            print(f"  gamma = {g_cand:4.2f} -> Raw WP: {0.5 * (r0_c + r1_c):.6f} (t0: {r0_c:.6f}, t1: {r1_c:.6f})")

        opt_gamma_vec, raw_wp, r0, r1, alpha_opt, beta_opt, cal_wp = sweep_gamma_and_calibrate(
            preds_dir, preds_pk, val_targets, gamma_candidates=[0.0, 0.25, 0.5, 0.75, 1.0]
        )
        print(f"Selected Optimal Gamma: [{opt_gamma_vec[0]:.2f}, {opt_gamma_vec[1]:.2f}] | Raw WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")
        print(f"Calibrated WP: {cal_wp:.6f} (alpha: {alpha_opt}, beta: {beta_opt})")

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            best_gamma = opt_gamma_vec
            best_alpha = alpha_opt
            best_beta = beta_opt
            ckpt_path = art_dir / "resgru_peak_joint_best_checkpoint.pt"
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

            # Export pruned CalibratedPeakJointStepModel to ONNX
            export_submission_package(
                val_model.cpu(),
                gamma=best_gamma,
                alpha=best_alpha,
                beta=best_beta,
                output_zip_path=art_dir / "submission_peak_joint_resgru_smoketest.zip" if smoke_test else Path("submission_peak_joint_resgru.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)

    print("\n" + "=" * 70)
    print(" Final Peak-Conditioned Joint-State ResGRU Training Summary")
    print("=" * 70)
    print(f"Best Calibrated Validation WP: {best_val_wp:.6f}")
    print(f"Optimal Gamma: [{best_gamma[0]:.2f}, {best_gamma[1]:.2f}]")
    print(f"Optimal Alpha: {best_alpha}, Optimal Beta: {best_beta}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Peak-Conditioned Joint-State ResGRU")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--K-target", type=int, default=64)
    parser.add_argument("--K-joint", type=int, default=128)
    parser.add_argument("--lambda-peak", type=float, default=0.05)
    parser.add_argument("--lambda-joint", type=float, default=0.05)
    parser.add_argument("--lambda-local", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.01)
    parser.add_argument("--lambda-corr", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_peak_joint_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        K_target=args.K_target,
        K_joint=args.K_joint,
        lambda_peak=args.lambda_peak,
        lambda_joint=args.lambda_joint,
        lambda_local=args.lambda_local,
        lambda_jump=args.lambda_jump,
        lambda_corr=args.lambda_corr,
        tau=args.tau,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
