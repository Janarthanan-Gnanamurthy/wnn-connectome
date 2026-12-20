"""
Training Script for Regime-Conditioned Joint-State ResGRU (Experiment B).

Architecture:
  1. Shared Backbone:
     - Monolithic Linear(112, 128) input projection + LayerNorm.
     - 2-layer Pre-Norm Residual GRU (hidden_dim=128, head_dim=64).
     - Shared causal temporal representation h_t in R^128.
     - Standard two-layer GRU recurrent states (hidden_0, hidden_1).
  2. Regime Gate:
     - MLP(128 -> 64 -> R), R=4 latent regimes.
     - Input: shared causal representation h_t.
     - Output: regime logits a_t in R^R, pi_{t,r} = softmax(a_t)_r.
     - Learned end-to-end without future leakage.
  3. Regime Embedding:
     - Learnable embedding matrix E in R^{R x 16}.
     - Weighted regime embedding: e_t = sum_r pi_{t,r} E_r in R^16.
     - Concatenation: u_t = [h_t; e_t] in R^144.
     - Conditioning projection: Linear(144 -> 128) + GELU + LayerNorm -> h_t^{cond} in R^128.
  4. Multi-Task Heads:
     - Direct Regression Head: Linear(128 -> 64) -> GELU -> Linear(64, 2) predicting t0 and t1 directly from h_t (unconditioned anchor).
     - Joint-State Classification Head: MLP(128 -> 64 -> K_joint) applied to h_t^{cond}.
     - Joint-State Residual Head: MLP(128 -> 64 -> 2 * K_joint) applied to h_t^{cond}, with 0.5 * Tanh bounded in [-0.5, 0.5].
     - Jump Transition Head (Auxiliary): MLP(128 -> 64 -> 2) applied to h_t, predicting P(|Delta y_j| > tau).
     - Joint Destination Head (Auxiliary): MLP(128 -> 64 -> K_joint) applied to h_t, predicting destination joint state on jumps.
  5. Prediction Blending:
     - y_hat^{state}_{t,j} = sum_k p_{t,k} * (c_{k,j} + s_{k,j} * r_{t,k,j})
     - y_hat_{t,j} = (1 - gamma_j) * y_hat^{direct}_{t,j} + gamma_j * y_hat^{state}_{t,j}
     - gamma swept on held-out validation data across {0.0, 0.25, 0.5, 0.75, 1.0} (shared and per-target).
  6. Inference / ONNX:
     - Exported graph contains shared backbone, regime gate, regime embedding, conditioning projection, joint-state & residual heads, direct head, blending, and affine calibration.
     - Pruned auxiliary jump & destination heads.
     - Zero state accumulation drift: uses standard two-layer GRU recurrent states (hidden_0, hidden_1).

Loss Function:
  L_total = L_direct + lambda_joint_level * L_joint_level + lambda_joint_ce * L_joint_ce
            + lambda_jump * L_jump + lambda_dest * L_dest + lambda_corr * L_corr
  - L_direct: Balanced weighted MSE on direct regression head (w = |y|m).
  - L_joint_level: Balanced weighted MSE on regime-conditioned state prediction y_hat^{state}.
  - L_joint_ce: CrossEntropy on joint state logits against nearest joint centroid label.
  - L_jump: BCEWithLogits on jump logits against 1(|Delta y_t| > tau) on adjacent valid steps.
  - L_dest: CrossEntropy on joint destination logits conditional on actual jump transitions.
  - L_corr: Differentiable weighted Pearson correlation loss matching official evaluation weights.
  - CDF loss is deliberately excluded (lambda_cdf = 0.0) to cleanly isolate regime conditioning.
"""
from __future__ import annotations

import argparse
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
# 1. Joint Target State Derivation via Clustering
# ==============================================================================

def compute_joint_states(
    parquet_path: str | Path,
    n_seqs: int = 300,
    K_joint: int = 128,
    n_iter: int = 30,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Derives K_joint joint target states (t0, t1) from training parquet data.
    Standardizes clipped targets to [-2, 2] and runs GPU-accelerated Lloyd's K-Means.
    Computes cluster-specific residual scales based on intra-cluster dispersion.
    Returns:
      centroids: (K_joint, 2) in unstandardized target space
      scales:    (K_joint, 2) target-specific local cluster scales
      target_mu: (2,) empirical mean of training targets
      target_std: (2,) empirical std of training targets
    """
    pf = pq.ParquetFile(str(parquet_path))
    sample_seqs = min(n_seqs, pf.num_row_groups)
    print(f"Sampling {sample_seqs} sequences to compute {K_joint} joint-state centroids...")

    pairs_list = []
    for g in range(sample_seqs):
        t = pf.read_row_group(g, columns=["t0", "t1", "need_prediction"])
        need = t["need_prediction"].to_numpy().astype(bool)
        p = np.column_stack([t["t0"].to_numpy()[need], t["t1"].to_numpy()[need]])
        pairs_list.append(p)

    all_pairs = np.clip(np.concatenate(pairs_list), -2.0, 2.0).astype(np.float32)
    N_pts = len(all_pairs)
    print(f"Clustering {N_pts:,} training target pairs into {K_joint} joint states...")

    mu = all_pairs.mean(axis=0)
    std = all_pairs.std(axis=0) + 1e-6
    normed = (all_pairs - mu) / std

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.from_numpy(normed).to(device)

    # K-means++ / random subset initialization
    rng_perm = torch.randperm(X.shape[0], device=device)
    centroids = X[rng_perm[:K_joint]].clone()

    t_km_start = time.time()
    chunk_size = 100000
    for it in range(n_iter):
        closest_list = []
        for s in range(0, X.shape[0], chunk_size):
            e = min(s + chunk_size, X.shape[0])
            dist = torch.cdist(X[s:e], centroids)
            closest_list.append(torch.argmin(dist, dim=1))
        labels = torch.cat(closest_list)

        new_centroids = torch.zeros_like(centroids)
        counts = torch.bincount(labels, minlength=K_joint).clamp_min(1).float()
        new_centroids.index_add_(0, labels, X)
        centroids = new_centroids / counts.unsqueeze(1)

    labels_np = labels.cpu().numpy()
    centroids_np = centroids.cpu().numpy()

    # Unstandardize centroids back to target coordinate space
    centroids_unnorm = (centroids_np * std) + mu

    # Compute target-specific local cluster scales (2 * std of points in cluster, clipped to [0.05, 1.0])
    scales = np.zeros((K_joint, 2), dtype=np.float32)
    for k in range(K_joint):
        pts = all_pairs[labels_np == k]
        if len(pts) > 1:
            spread = 2.0 * np.std(pts, axis=0)
            scales[k] = np.clip(spread, 0.05, 1.0)
        else:
            scales[k] = np.array([0.1, 0.1], dtype=np.float32)

    km_duration = time.time() - t_km_start
    print(f"K-Means completed in {km_duration:.1f}s.")
    print(f"  t0 centroids range [{centroids_unnorm[:, 0].min():.4f}, {centroids_unnorm[:, 0].max():.4f}], scales [{scales[:, 0].min():.4f}, {scales[:, 0].max():.4f}]")
    print(f"  t1 centroids range [{centroids_unnorm[:, 1].min():.4f}, {centroids_unnorm[:, 1].max():.4f}], scales [{scales[:, 1].min():.4f}, {scales[:, 1].max():.4f}]")

    return (
        centroids_unnorm.astype(np.float32),
        scales.astype(np.float32),
        mu.astype(np.float32),
        std.astype(np.float32),
    )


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


class RegimeJointResConnectomeGRU(nn.Module):
    """
    Regime-Conditioned Joint-State Residual ResGRU (Experiment B).
    Shared backbone: 2-layer Pre-Norm Residual GRU (dim=128, head_dim=64).
    Regime Gate: MLP(128 -> 64 -> R) predicting regime logits a_t over R=4 latent regimes.
    Regime Embedding: Learnable matrix E in R^{R x 16}, weighted embedding e_t = sum_r pi_{t,r} E_r.
    Conditioning: u_t = [h_t; e_t] in R^144 -> Linear(144 -> 128) + GELU + LayerNorm -> h_t^{cond}.
    Direct head: Linear(128, 64) -> GELU -> Linear(64, 2) predicting [t0, t1] from h_t (unconditioned anchor).
    Joint-State head: MLP(128 -> 64 -> K_joint) predicting joint state logits from h_t^{cond}.
    Joint-State residual head: MLP(128 -> 64 -> 2 * K_joint) predicting bounded residuals from h_t^{cond}.
    Auxiliary transition heads: Jump classifier and Joint Destination classifier from h_t.
    """
    def __init__(
        self,
        centroids: np.ndarray,
        scales: np.ndarray,
        input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        num_regimes: int = 4,
        regime_dim: int = 16,
        K_joint: int = 128,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.num_regimes = num_regimes
        self.regime_dim = regime_dim
        self.K_joint = K_joint
        self.dropout = dropout

        # Register joint state centroids and scales as buffers: (1, 1, K_joint, 2)
        self.register_buffer("centroids", torch.from_numpy(centroids.reshape(1, 1, K_joint, 2)).float())
        self.register_buffer("scales", torch.from_numpy(scales.reshape(1, 1, K_joint, 2)).float())

        # 1. Monolithic input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. 2-layer Pre-Norm Residual GRU backbone
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout),
            PreNormGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm for shared temporal representation h_t
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Regime Gate: MLP(128 -> 64 -> R)
        self.regime_gate = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, num_regimes),
        )

        # 5. Regime Embedding Matrix E in R^{R x regime_dim}
        self.regime_embeddings = nn.Parameter(torch.randn(num_regimes, regime_dim) * 0.02)

        # 6. Conditioning Projection: Linear(144 -> 128) + GELU + LayerNorm
        self.cond_proj = nn.Sequential(
            nn.Linear(hidden_dim + regime_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
        )

        # 7. Direct regression head: 128 -> 64 -> 2 (unconditioned anchor)
        self.head_direct = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 2),
        )

        # 8. Joint discrete-state head: MLP(128 -> 64 -> K_joint) applied to h_t^{cond}
        self.head_joint_state = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, K_joint),
        )

        # 9. Joint-state residual head: MLP(128 -> 64 -> 2 * K_joint) applied to h_t^{cond}
        self.head_joint_residual = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2 * K_joint),
        )

        # 10. Auxiliary Transition Heads (applied to unconditioned h_t, pruned at inference)
        # Jump classifier: 128 -> 64 -> 2 (predicts jump logits for t0 and t1)
        self.head_jump = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, 2),
        )
        # Joint destination classifier: 128 -> 64 -> K_joint
        self.head_dest = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, K_joint),
        )

        # Initialize jump head bias to -2.5 (~7% empirical jump frequency)
        nn.init.constant_(self.head_jump[-1].bias, -2.5)
        # Initialize residual head weights near zero for stable early training
        nn.init.zeros_(self.head_joint_residual[-1].weight)
        nn.init.zeros_(self.head_joint_residual[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,                  # pred_direct: (B, T, 2)
        torch.Tensor,                  # pred_joint:  (B, T, 2)
        torch.Tensor,                  # regime_probs: (B, T, R)
        torch.Tensor,                  # regime_logits: (B, T, R)
        torch.Tensor,                  # z_logits:    (B, T, K_joint)
        Optional[torch.Tensor],        # u_jump: jump logits (B, T, 2)
        Optional[torch.Tensor],        # d_dest: dest logits (B, T, K_joint)
        torch.Tensor,                  # next_h0
        torch.Tensor,                  # next_h1
    ]:
        """Batched forward pass."""
        B, T, _ = features.shape
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)  # (B, T, 128)

        # 1. Direct regression prediction from unconditioned h_t
        pred_direct = self.head_direct(h)  # (B, T, 2)

        # 2. Regime Gate and Conditioning
        regime_logits = self.regime_gate(h)                  # (B, T, R)
        regime_probs = F.softmax(regime_logits, dim=-1)     # (B, T, R)
        e = torch.matmul(regime_probs, self.regime_embeddings)  # (B, T, 16)
        u = torch.cat([h, e], dim=-1)                       # (B, T, 144)
        h_cond = self.cond_proj(u)                          # (B, T, 128)

        # 3. Regime-Conditioned Joint State prediction
        z_logits = self.head_joint_state(h_cond)            # (B, T, K_joint)
        p = F.softmax(z_logits, dim=-1)                     # (B, T, K_joint)

        # Residuals bounded in [-0.5, 0.5]
        res_raw = self.head_joint_residual(h_cond).reshape(B, T, self.K_joint, 2)
        r = 0.5 * torch.tanh(res_raw)
        cand = self.centroids + self.scales * r             # (B, T, K_joint, 2)
        pred_joint = (p.unsqueeze(-1) * cand).sum(dim=-2)   # (B, T, 2)

        if not self.training:
            return pred_direct, pred_joint, regime_probs, regime_logits, z_logits, None, None, next_h0, next_h1

        # Auxiliary heads for training (applied to unconditioned h)
        u_jump = self.head_jump(h)
        d_dest = self.head_dest(h)

        return pred_direct, pred_joint, regime_probs, regime_logits, z_logits, u_jump, d_dest, next_h0, next_h1

    def forward_step(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        gamma: Union[float, torch.Tensor] = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass for ONNX deployment (features: 1, 1, 112).
        Auxiliary jump and destination heads are pruned.
        Blends direct and joint state predictions using parameter gamma: (1, 1, 2).
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        pred_direct = self.head_direct(h)

        # Regime gate and conditioning
        regime_logits = self.regime_gate(h)
        regime_probs = F.softmax(regime_logits, dim=-1)
        e = torch.matmul(regime_probs, self.regime_embeddings)
        u = torch.cat([h, e], dim=-1)
        h_cond = self.cond_proj(u)

        # Joint prediction
        z = self.head_joint_state(h_cond)
        p = F.softmax(z, dim=-1)
        r = 0.5 * torch.tanh(self.head_joint_residual(h_cond).reshape(1, 1, self.K_joint, 2))
        cand = self.centroids + self.scales * r
        pred_joint = (p.unsqueeze(-1) * cand).sum(dim=-2)

        if not isinstance(gamma, torch.Tensor):
            gamma_t = torch.tensor([gamma, gamma], dtype=h.dtype, device=h.device).reshape(1, 1, 2)
        else:
            gamma_t = gamma.to(dtype=h.dtype, device=h.device).reshape(1, 1, 2)

        pred_blend = (1.0 - gamma_t) * pred_direct + gamma_t * pred_joint
        return pred_blend, next_h0, next_h1


class CalibratedRegimeJointStepModel(nn.Module):
    """
    Self-contained single-step inference model with in-graph affine calibration.
    Computes:
      calibrated_pred = clamp(y_blend * alpha + beta, -2.0, 2.0)
    Directly exportable to ONNX for 1-thread CPU deployment.
    """
    def __init__(
        self,
        model: RegimeJointResConnectomeGRU,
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


def regime_joint_multi_task_loss(
    pred_direct: torch.Tensor,
    pred_joint: torch.Tensor,
    z_logits: torch.Tensor,
    u_jump: torch.Tensor,
    d_dest: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    centroids: torch.Tensor,
    lambda_joint_level: float = 1.0,
    lambda_joint_ce: float = 0.05,
    lambda_jump: float = 0.01,
    lambda_dest: float = 0.05,
    lambda_corr: float = 0.05,
    tau: float = 0.05,
    pos_weight_jump: float = 1.0,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total multi-task loss with joint-state supervision and correlation alignment:
      L_total = L_direct
              + lambda_joint_level * L_joint_level
              + lambda_joint_ce * L_joint_ce
              + lambda_jump * L_jump
              + lambda_dest * L_dest
              + lambda_corr * L_corr
    CDF loss is deliberately excluded to cleanly isolate regime conditioning.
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
    # 2. Joint-State Regression Loss (balanced weighted-MSE on y_hat^{joint})
    # --------------------------------------------------------------------------
    err_joint = (pred_joint - target_clip).square()
    loss_jt_0 = (w_level[..., 0] * err_joint[..., 0]).sum() / w0
    loss_jt_1 = (w_level[..., 1] * err_joint[..., 1]).sum() / w1
    loss_joint_level = 0.5 * (loss_jt_0 + loss_jt_1)

    # --------------------------------------------------------------------------
    # 3. Joint Discrete Classification Loss (Cross-Entropy against nearest centroid)
    # --------------------------------------------------------------------------
    K = centroids.shape[2]  # centroids: (1, 1, K_joint, 2)
    c_2d = centroids.reshape(K, 2)
    t_2d = target_clip.reshape(-1, 2)

    # Compute Euclidean distance from each target pair to all joint centroids
    dists = torch.cdist(t_2d, c_2d)  # (B*T, K_joint)
    b_labels = torch.argmin(dists, dim=-1).reshape(B, T)  # (B, T)

    ce_joint = F.cross_entropy(z_logits.reshape(-1, K), b_labels.reshape(-1), reduction="none").reshape(B, T)
    m_flat = mask.to(pred_direct.dtype)
    den_mask = m_flat.sum().clamp_min(eps)
    loss_joint_ce = (m_flat * ce_joint).sum() / den_mask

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
    # 5. Joint Destination Loss (conditional on valid transition with any jump)
    # --------------------------------------------------------------------------
    any_jump = ((q[..., 0] > 0.5) | (q[..., 1] > 0.5)).to(pred_direct.dtype)
    trans_mask = adj_valid * any_jump  # (B, T-1)
    b_dest = b_labels[:, 1:]           # true destination joint state (B, T-1)

    ce_dest = F.cross_entropy(d_dest[:, 1:].reshape(-1, K), b_dest.reshape(-1), reduction="none").reshape(B, T - 1)
    den_trans = trans_mask.sum()
    loss_dest = (trans_mask * ce_dest).sum() / den_trans if den_trans > 0 else torch.zeros((), device=pred_direct.device, dtype=pred_direct.dtype)

    # --------------------------------------------------------------------------
    # 6. Correlation Loss (Differentiable weighted Pearson correlation)
    # --------------------------------------------------------------------------
    loss_corr_d0 = compute_weighted_pearson_loss(pred_direct[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_d1 = compute_weighted_pearson_loss(pred_direct[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_dir = 0.5 * (loss_corr_d0 + loss_corr_d1)

    loss_corr_j0 = compute_weighted_pearson_loss(pred_joint[..., 0], target_clip[..., 0], w_level[..., 0], eps=eps)
    loss_corr_j1 = compute_weighted_pearson_loss(pred_joint[..., 1], target_clip[..., 1], w_level[..., 1], eps=eps)
    loss_corr_jt = 0.5 * (loss_corr_j0 + loss_corr_j1)

    loss_corr = 0.5 * (loss_corr_dir + loss_corr_jt)

    # --------------------------------------------------------------------------
    # Total Combined Objective
    # --------------------------------------------------------------------------
    total_loss = (
        loss_direct
        + lambda_joint_level * loss_joint_level
        + lambda_joint_ce * loss_joint_ce
        + lambda_jump * loss_jump
        + lambda_dest * loss_dest
        + lambda_corr * loss_corr
    )
    return total_loss, loss_direct, loss_joint_level, loss_joint_ce, loss_jump, loss_dest, loss_corr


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
# 6. Evaluation, Diagnostics, Gamma Sweep, and Affine Calibration
# ==============================================================================

@torch.no_grad()
def evaluate_regime_joint(
    model: nn.Module,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Runs chunked evaluation and returns raw direct, joint, target, regime probability,
    and joint discrete state logits arrays.
    """
    model.eval()
    all_direct_0, all_direct_1 = [], []
    all_joint_0, all_joint_1 = [], []
    all_targs_0, all_targs_1 = [], []
    all_regime_probs = []
    all_joint_logits = []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, 128, device=device)
        h1 = torch.zeros(1, 1, 128, device=device)
        seq_direct, seq_joint = [], []
        seq_rprobs, seq_z = [], []

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            x_chunk = torch.from_numpy(feats[s:e]).unsqueeze(0).to(device)
            p_dir, p_jt, r_prob, _, z_log, _, _, h0, h1 = model(x_chunk, h0, h1)
            seq_direct.append(p_dir.squeeze(0).cpu().numpy())
            seq_joint.append(p_jt.squeeze(0).cpu().numpy())
            seq_rprobs.append(r_prob.squeeze(0).cpu().numpy())
            seq_z.append(z_log.squeeze(0).cpu().numpy())

        full_direct = np.vstack(seq_direct)
        full_joint = np.vstack(seq_joint)
        full_rprobs = np.vstack(seq_rprobs)
        full_z = np.vstack(seq_z)
        valid_idx = np.where(mask)[0]

        if len(valid_idx) > 0:
            all_direct_0.append(full_direct[valid_idx, 0])
            all_direct_1.append(full_direct[valid_idx, 1])
            all_joint_0.append(full_joint[valid_idx, 0])
            all_joint_1.append(full_joint[valid_idx, 1])
            all_targs_0.append(targets[valid_idx, 0])
            all_targs_1.append(targets[valid_idx, 1])
            all_regime_probs.append(full_rprobs[valid_idx])
            all_joint_logits.append(full_z[valid_idx])

    p_dir_0 = np.concatenate(all_direct_0)
    p_dir_1 = np.concatenate(all_direct_1)
    p_jt_0 = np.concatenate(all_joint_0)
    p_jt_1 = np.concatenate(all_joint_1)
    t_0 = np.concatenate(all_targs_0)
    t_1 = np.concatenate(all_targs_1)
    reg_probs = np.concatenate(all_regime_probs, axis=0)
    jt_logs = np.concatenate(all_joint_logits, axis=0)

    preds_direct = np.stack([p_dir_0, p_dir_1], axis=-1)
    preds_joint = np.stack([p_jt_0, p_jt_1], axis=-1)
    targets = np.stack([t_0, t_1], axis=-1)
    return preds_direct, preds_joint, targets, reg_probs, jt_logs


def diagnose_regimes_and_states(
    regime_probs: np.ndarray,
    preds_direct: np.ndarray,
    preds_joint: np.ndarray,
    targets: np.ndarray,
    centroids: np.ndarray,
    top_n_states: int = 8,
):
    """
    Comprehensive diagnostics for Experiment B:
      1. Regime gate occupancy, entropy, and effective number of regimes used.
      2. Per-regime validation performance and target distribution statistics.
      3. Predicted joint state distribution and standard deviations.
    """
    N, R = regime_probs.shape
    mean_probs = np.mean(regime_probs, axis=0)
    hard_assignments = np.argmax(regime_probs, axis=1)
    hard_fractions = np.bincount(hard_assignments, minlength=R) / float(N)

    # Entropy calculation
    eps = 1e-12
    step_entropy = -np.sum(regime_probs * np.log(regime_probs + eps), axis=1)
    mean_entropy = float(np.mean(step_entropy))
    max_entropy = math.log(R)
    normalized_entropy = mean_entropy / max_entropy

    # Effective number of regimes: exp(H(mean_probs))
    effective_regimes = float(np.exp(-np.sum(mean_probs * np.log(mean_probs + eps))))

    print("\n" + "=" * 88)
    print(" Experiment B: Regime Gate Usage and Diagnostics")
    print("=" * 88)
    print(f"Total Evaluated Validation Timesteps: {N:,} | Latent Regimes R: {R}")
    print(f"Mean Gate Entropy: {mean_entropy:.4f} / {max_entropy:.4f} (Normalized: {normalized_entropy:.2%})")
    print(f"Effective Number of Regimes (R_eff): {effective_regimes:.2f} / {R}")
    print("-" * 88)
    print(" Regime | Mean Gate Prob | Hard Step Frac | Step Count | Target t0 Mean (Std) | Target t1 Mean (Std) | Sub-WP")
    print("-" * 88)

    for r in range(R):
        idx_r = np.where(hard_assignments == r)[0]
        cnt = len(idx_r)
        if cnt > 10:
            t0_m, t0_s = np.mean(targets[idx_r, 0]), np.std(targets[idx_r, 0])
            t1_m, t1_s = np.mean(targets[idx_r, 1]), np.std(targets[idx_r, 1])
            # Sub-WP on steps assigned to regime r
            r0 = weighted_pearson(targets[idx_r, 0], preds_joint[idx_r, 0])
            r1 = weighted_pearson(targets[idx_r, 1], preds_joint[idx_r, 1])
            sub_wp = 0.5 * (r0 + r1)
            wp_str = f"{sub_wp:.4f}"
        else:
            t0_m, t0_s, t1_m, t1_s = 0.0, 0.0, 0.0, 0.0
            wp_str = "N/A"

        print(
            f"   {r}    |     {mean_probs[r]*100:6.2f}%    |     {hard_fractions[r]*100:6.2f}%   |   {cnt:7d}  |   {t0_m:6.3f} ({t0_s:5.3f})    |   {t1_m:6.3f} ({t1_s:5.3f})    | {wp_str}"
        )
    print("=" * 88)

    # Standard deviation comparisons
    sd_t0_true, sd_t1_true = np.std(targets[:, 0]), np.std(targets[:, 1])
    sd_t0_dir, sd_t1_dir = np.std(preds_direct[:, 0]), np.std(preds_direct[:, 1])
    sd_t0_jt, sd_t1_jt = np.std(preds_joint[:, 0]), np.std(preds_joint[:, 1])
    print(f"Prediction Standard Deviations:")
    print(f"  Ground Truth: t0={sd_t0_true:.4f}, t1={sd_t1_true:.4f}")
    print(f"  Direct Head:  t0={sd_t0_dir:.4f}, t1={sd_t1_dir:.4f} (Ratio: {sd_t0_dir/sd_t0_true:.2f}, {sd_t1_dir/sd_t1_true:.2f})")
    print(f"  Joint Head:   t0={sd_t0_jt:.4f}, t1={sd_t1_jt:.4f} (Ratio: {sd_t0_jt/sd_t0_true:.2f}, {sd_t1_jt/sd_t1_true:.2f})")


def sweep_gamma_and_calibrate(
    preds_direct: np.ndarray,
    preds_joint: np.ndarray,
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
        blend_0 = (1.0 - g0) * preds_direct[:, 0] + g0 * preds_joint[:, 0]
        r0 = weighted_pearson(targets[:, 0], blend_0)
        for g1 in gamma_candidates:
            blend_1 = (1.0 - g1) * preds_direct[:, 1] + g1 * preds_joint[:, 1]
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
    model: RegimeJointResConnectomeGRU,
    gamma: Union[float, np.ndarray, torch.Tensor],
    alpha: np.ndarray,
    beta: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    """
    Exports single-step CalibratedRegimeJointStepModel to ONNX and packages submission zip.
    Prunes jump and destination auxiliary heads from the exported computational graph.
    """
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedRegimeJointStepModel(model, gamma=gamma, alpha=alpha, beta=beta).eval()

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
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")

    session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "features": np.zeros((1, 1, 112), dtype=np.float32),
        "hidden_0": np.zeros((1, 1, 128), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, 128), dtype=np.float32),
    }

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for _ in range(100):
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
Competition submission solution for RegimeJointResConnectomeGRU (Experiment B).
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

def train_regime_joint_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_regime_joint_resgru",
    epochs: int = 5,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    num_regimes: int = 4,
    regime_dim: int = 16,
    K_joint: int = 128,
    lambda_joint_level: float = 1.0,
    lambda_joint_ce: float = 0.05,
    lambda_jump: float = 0.01,
    lambda_dest: float = 0.05,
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
    print(" Experiment B: Regime-Conditioned Joint-State ResGRU")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(f" Latent Regimes R: {num_regimes}, Regime Dim: {regime_dim}")
    print(f" Joint states K_joint: {K_joint}, tau: {tau}")
    print(f" Multi-Task Loss: lambda_joint_level={lambda_joint_level}, lambda_joint_ce={lambda_joint_ce}, lambda_jump={lambda_jump}, lambda_dest={lambda_dest}, lambda_corr={lambda_corr}")
    print(f" Include valid in training: {include_valid}")
    print("=" * 70)

    # 1. Derive joint state centroids and scales from training data
    centroids, scales, mu, std = compute_joint_states(train_path, n_seqs=300, K_joint=K_joint, n_iter=30)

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
    model = RegimeJointResConnectomeGRU(
        centroids=centroids,
        scales=scales,
        input_dim=112,
        hidden_dim=128,
        head_dim=64,
        num_regimes=num_regimes,
        regime_dim=regime_dim,
        K_joint=K_joint,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"RegimeJointResConnectomeGRU parameters: {n_params:,}")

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
        epoch_jt_lev = 0.0
        epoch_jt_ce = 0.0
        epoch_jump = 0.0
        epoch_dest = 0.0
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
            batch_tot_jt_lev = 0.0
            batch_tot_jt_ce = 0.0
            batch_tot_jump = 0.0
            batch_tot_dest = 0.0
            batch_tot_corr = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_direct, pred_joint, reg_p, reg_l, z_logits, u_jump, d_dest, next_h0, next_h1 = model(
                        x_chunk, h0, h1
                    )
                    tot_loss, l_dir, l_jt_lev, l_jt_ce, l_jmp, l_dst, l_corr = regime_joint_multi_task_loss(
                        pred_direct=pred_direct,
                        pred_joint=pred_joint,
                        z_logits=z_logits,
                        u_jump=u_jump,
                        d_dest=d_dest,
                        target=y_chunk,
                        mask=m_chunk,
                        centroids=model.centroids,
                        lambda_joint_level=lambda_joint_level,
                        lambda_joint_ce=lambda_joint_ce,
                        lambda_jump=lambda_jump,
                        lambda_dest=lambda_dest,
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
                batch_tot_jt_lev += l_jt_lev.item()
                batch_tot_jt_ce += l_jt_ce.item()
                batch_tot_jump += l_jmp.item()
                batch_tot_dest += l_dst.item()
                batch_tot_corr += l_corr.item()

            n_batches += 1
            epoch_loss += batch_tot_loss / chunks_per_seq
            epoch_dir += batch_tot_dir / chunks_per_seq
            epoch_jt_lev += batch_tot_jt_lev / chunks_per_seq
            epoch_jt_ce += batch_tot_jt_ce / chunks_per_seq
            epoch_jump += batch_tot_jump / chunks_per_seq
            epoch_dest += batch_tot_dest / chunks_per_seq
            epoch_corr += batch_tot_corr / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_l = epoch_loss / n_batches
                avg_dir = epoch_dir / n_batches
                avg_jt_lev = epoch_jt_lev / n_batches
                avg_jt_ce = epoch_jt_ce / n_batches
                avg_jmp = epoch_jump / n_batches
                avg_dst = epoch_dest / n_batches
                avg_corr = epoch_corr / n_batches
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_l:.4f} (Dir: {avg_dir:.4f}, JtLev: {avg_jt_lev:.4f}, JtCE: {avg_jt_ce:.4f}, Jmp: {avg_jmp:.4f}, Dst: {avg_dst:.4f}, Corr: {avg_corr:.4f}) | "
                    f"LR: {cur_lr:.2e}"
                )

        # Post-epoch evaluation using EMA weights and validation gamma sweep
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model)
        ema.apply_to(val_model)
        val_model.to(device)

        preds_dir, preds_jt, val_targets, val_rprobs, val_z = evaluate_regime_joint(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )

        # 1. Regime Diagnostics
        diagnose_regimes_and_states(
            regime_probs=val_rprobs,
            preds_direct=preds_dir,
            preds_joint=preds_jt,
            targets=val_targets,
            centroids=val_model.centroids.cpu().numpy(),
        )

        # 2. Sweep shared gamma in {0.0, 0.25, 0.5, 0.75, 1.0}
        print("\nSweeping shared blending parameter gamma in {0.0, 0.25, 0.5, 0.75, 1.0}:")
        for g_cand in [0.0, 0.25, 0.5, 0.75, 1.0]:
            cand_blend = (1.0 - g_cand) * preds_dir + g_cand * preds_jt
            r0_c = weighted_pearson(val_targets[:, 0], cand_blend[:, 0])
            r1_c = weighted_pearson(val_targets[:, 1], cand_blend[:, 1])
            print(f"  gamma = {g_cand:4.2f} -> Raw WP: {0.5 * (r0_c + r1_c):.6f} (t0: {r0_c:.6f}, t1: {r1_c:.6f})")

        opt_gamma_vec, raw_wp, r0, r1, alpha_opt, beta_opt, cal_wp = sweep_gamma_and_calibrate(
            preds_dir, preds_jt, val_targets, gamma_candidates=[0.0, 0.25, 0.5, 0.75, 1.0]
        )
        print(f"Selected Optimal Gamma: [{opt_gamma_vec[0]:.2f}, {opt_gamma_vec[1]:.2f}] | Raw WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")
        print(f"Calibrated WP: {cal_wp:.6f} (alpha: {alpha_opt}, beta: {beta_opt})")

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            best_gamma = opt_gamma_vec
            best_alpha = alpha_opt
            best_beta = beta_opt
            ckpt_path = art_dir / "regime_joint_best_checkpoint.pt"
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

            # Export pruned CalibratedRegimeJointStepModel to ONNX
            export_submission_package(
                val_model.cpu(),
                gamma=best_gamma,
                alpha=best_alpha,
                beta=best_beta,
                output_zip_path=art_dir / "submission_regime_joint_smoketest.zip" if smoke_test else art_dir / "submission_regime_joint_resgru.zip",
                artifacts_dir=art_dir,
            )
            val_model.to(device)

    print("\n" + "=" * 70)
    print(" Final Regime-Conditioned Joint ResGRU Training Summary")
    print("=" * 70)
    print(f"Best Calibrated Validation WP: {best_val_wp:.6f}")
    print(f"Optimal Gamma: [{best_gamma[0]:.2f}, {best_gamma[1]:.2f}]")
    print(f"Optimal Alpha: {best_alpha}, Optimal Beta: {best_beta}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Regime-Conditioned Joint-State Residual ResGRU (Experiment B)")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--num-regimes", type=int, default=4)
    parser.add_argument("--regime-dim", type=int, default=16)
    parser.add_argument("--K-joint", type=int, default=128)
    parser.add_argument("--lambda-joint-level", type=float, default=1.0)
    parser.add_argument("--lambda-joint-ce", type=float, default=0.05)
    parser.add_argument("--lambda-jump", type=float, default=0.01)
    parser.add_argument("--lambda-dest", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.05)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_regime_joint_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        num_regimes=args.num_regimes,
        regime_dim=args.regime_dim,
        K_joint=args.K_joint,
        lambda_joint_level=args.lambda_joint_level,
        lambda_joint_ce=args.lambda_joint_ce,
        lambda_jump=args.lambda_jump,
        lambda_dest=args.lambda_dest,
        lambda_corr=args.lambda_corr,
        tau=args.tau,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
