"""
Training Script for ResConnectomeAuxiliaryGRU (Regime-Aware FiLM Gated Direct Head,
Auxiliary Jump/Delta/Regime Multi-Task Heads, Plateau Consistency, & DDG-DA Weighting).

Architecture:
  - Backbone: 2-layer Pre-Norm Residual GRU (dim=128, head_dim=64), LayerNorm and monolithic input projection.
  - Multi-Task Heads:
    1. head_direct (RegimeFiLMDirectHead): Ultra-lite FiLM-modulated head predicting t0 and t1 directly.
    2. head_p: Auxiliary sigmoid logits estimating 1-step jump P(|Delta y_j| > tau).
    3. head_delta: Auxiliary linear outputs predicting conditional jump innovation Delta y_j = y_{t,j} - y_{t-1,j}.
    4. head_regime: Auxiliary logits predicting rolling local jump-cluster regime activity.
  - Inference:
    - Pure direct output through FiLM-gated head: y_hat_t = y_{direct,t}.
    - All 3 auxiliary heads (head_p, head_delta, head_regime) are excluded from ONNX export.
    - Zero additional inference state accumulation: standard (hidden_0, hidden_1) recurrent state.

Loss Function:
  L_total = L_v2 + lambda_jump * L_jump + lambda_delta * L_delta + lambda_corr * L_corr
            + lambda_regime * L_regime + lambda_plateau * L_plateau + lambda_spread * L_spread
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

# Set deterministic single-threaded runtime flags
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")


# ==============================================================================
# 1. Model Architecture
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


class RegimeFiLMDirectHead(nn.Module):
    """
    Ultra-lite FiLM (Feature-wise Linear Modulation) Direct Prediction Head.
    Uses the normalized GRU hidden state to generate a dynamic regime scale (gamma)
    and shift (beta) that modulates the prediction head activations:
      h_mod = GELU(W_in * h) * (1 + tanh(gamma(h))) + beta(h)
    Allows the direct head to dampen spurious drift during flat plateaus and
    expand amplitude during turbulent jump regimes at ~1us CPU cost.
    """
    def __init__(self, hidden_dim: int = 128, head_dim: int = 64, output_dim: int = 2, dropout: float = 0.10):
        super().__init__()
        self.fc_in = nn.Linear(hidden_dim, head_dim)
        self.film_proj = nn.Linear(hidden_dim, head_dim * 2)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc_out = nn.Linear(head_dim, output_dim)

        # Initialize FiLM gate near identity (gamma=0, beta=0 -> scale=1, shift=0)
        nn.init.zeros_(self.film_proj.weight)
        nn.init.zeros_(self.film_proj.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        h_base = F.gelu(self.fc_in(h))
        gamma, beta = self.film_proj(h).chunk(2, dim=-1)
        h_mod = h_base * (1.0 + torch.tanh(gamma)) + beta
        return self.fc_out(self.drop(h_mod))


class ResConnectomeAuxiliaryGRU(nn.Module):
    """
    2-Layer Residual GRU with FiLM Regime-Gated Direct Head and
    Auxiliary Jump, Delta, and Rolling Regime Heads.
    """
    def __init__(
        self,
        input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        output_dim: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout

        # 1. Monolithic input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. Pre-Norm Residual GRU blocks (2 layers)
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout),
            PreNormGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Multi-Task Heads
        # Primary Direct Level Head with Ultra-Lite FiLM Regime Modulation
        self.head_direct = RegimeFiLMDirectHead(
            hidden_dim=hidden_dim,
            head_dim=head_dim,
            output_dim=output_dim,
            dropout=dropout,
        )

        # Auxiliary Jump Probability Head (predicts logits for P(|Delta y_j| > tau))
        self.head_p = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Auxiliary Delta Regression Head (predicts Delta y_j = y_{t,j} - y_{t-1,j})
        self.head_delta = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Auxiliary Rolling Regime Head (predicts local jump-cluster density over window W)
        self.head_regime = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Head weight initialization:
        # Jump head bias set to -2.5 (~7% empirical jump rate prior)
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.constant_(self.head_regime[-1].bias, -2.0)
        # Delta head initialized near zero
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
    ]:
        """
        Batched sequence forward pass.
        In training: returns (y_direct, p_logits, delta, regime_logits, next_h0, next_h1).
        In eval: returns (y_direct, None, None, None, next_h0, next_h1).
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        y_direct = self.head_direct(h)

        if not self.training:
            return y_direct, None, None, None, next_h0, next_h1

        p_logits = self.head_p(h)
        delta = self.head_delta(h)
        regime_logits = self.head_regime(h)
        return y_direct, p_logits, delta, regime_logits, next_h0, next_h1

    def forward_step(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass (features: 1, 1, 112).
        Auxiliary heads are completely bypassed for minimal CPU latency.
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)
        y_direct = self.head_direct(h)
        return y_direct, next_h0, next_h1


class CalibratedStepModel(nn.Module):
    """
    Self-contained single-step inference model with in-graph affine calibration.
    Computes:
      calibrated_pred = clamp(y_direct * alpha + beta, -2.0, 2.0)
    Directly exportable to ONNX for 1-thread deployment.
    """
    def __init__(
        self,
        model: ResConnectomeAuxiliaryGRU,
        alpha: np.ndarray | torch.Tensor,
        beta: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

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
        """
        Single-step inference forward pass.
        features: (1, 1, 112)
        hidden_0: (1, 1, 128)
        hidden_1: (1, 1, 128)
        """
        y_direct, next_h0, next_h1 = self.model.forward_step(features, hidden_0, hidden_1)
        calibrated_pred = torch.clamp(
            y_direct * self.cal_alpha + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, next_h0, next_h1


# ==============================================================================
# 2. Multi-Task Auxiliary & Regime-Aware Loss Function
# ==============================================================================

def compute_rolling_jump_regime(q: torch.Tensor, window: int = 32) -> torch.Tensor:
    """
    Computes the rolling local jump density over `window` steps for each target.
    q: (B, T-1, 2) binary jump indicator.
    Returns soft regime target in [0, 1] of shape (B, T-1, 2) representing
    the local probability of being in an active jump cluster vs. a flat plateau.
    """
    if window <= 1:
        return q
    # Transpose to (B, 2, T-1) for 1D causal average pooling
    q_t = q.permute(0, 2, 1)
    # Causal pad on the left so step t summarizes recent + immediate local regime
    half_l = window // 2
    half_r = window - 1 - half_l
    q_pad = F.pad(q_t, (half_l, half_r), mode="replicate")
    rolling_density = F.avg_pool1d(q_pad, kernel_size=window, stride=1)
    # Scale density so a cluster with >=25% jump steps saturates toward 1.0
    regime_target = (rolling_density * 3.0).clamp(0.0, 1.0)
    return regime_target.permute(0, 2, 1)


def auxiliary_jump_delta_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    regime_logits: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    seq_weights: Optional[torch.Tensor] = None,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.15,
    lambda_regime: float = 0.02,
    lambda_plateau: float = 0.05,
    lambda_spread: float = 0.10,
    regime_window: int = 32,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes total regime-aware multi-task loss:
      L_total = L_v2 + lambda_jump * L_jump + lambda_delta * L_delta
                + lambda_corr * L_corr + lambda_regime * L_regime + lambda_plateau * L_plateau
                + lambda_spread * L_spread
    Supports DDG-DA per-sequence importance weights `seq_weights` of shape (B,).
    """
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)  # (B, T, 1)

    if seq_weights is not None:
        sw = seq_weights.view(-1, 1, 1).to(pred.dtype)
        m_weighted = m * sw
    else:
        m_weighted = m

    # 1. Direct-level loss: exact v2 balanced weighted MSE with baseline floor (or masked MSE)
    level_err = (pred - target_clip).square()
    # Keep exact competition weight w_level = |y|*m for Pearson correlation loss_corr
    w_level = target_clip.abs() * m_weighted

    # Add 0.15 floor for MSE level loss so near-zero plateaus aren't ignored!
    w_mse = (target_clip.abs() + 0.15) * m_weighted
    if weighted_level:
        w0 = w_mse[..., 0].sum().clamp_min(eps)
        w1 = w_mse[..., 1].sum().clamp_min(eps)
        loss_level = 0.5 * (
            (w_mse[..., 0] * level_err[..., 0]).sum() / w0
            + (w_mse[..., 1] * level_err[..., 1]).sum() / w1
        )
    else:
        den_m = m_weighted.sum().clamp_min(eps)
        loss_level = 0.5 * (
            (m_weighted[..., 0] * level_err[..., 0]).sum() / den_m
            + (m_weighted[..., 0] * level_err[..., 1]).sum() / den_m
        )

    # 2. Differences across adjacent valid timesteps within sequence
    dy = target_clip[:, 1:] - target_clip[:, :-1]  # (B, T-1, 2)
    dpred = pred[:, 1:] - pred[:, :-1]  # (B, T-1, 2)
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)  # (B, T-1)
    if seq_weights is not None:
        adj_valid = adj_valid * seq_weights.view(-1, 1).to(pred.dtype)

    q = (dy.abs() > tau).to(pred.dtype)  # (B, T-1, 2)

    # Jump classification loss with target-specific pos_weights
    pw = torch.tensor([pos_weight_0, pos_weight_1], device=pred.device, dtype=pred.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q, pos_weight=pw, reduction="none"
    )  # (B, T-1, 2)
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * bce_raw[..., 0]).sum() / den_adj
        + (adj_valid * bce_raw[..., 1]).sum() / den_adj
    )

    # 3. Conditional delta loss on actual jump steps
    huber_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")  # (B, T-1, 2)
    w_delta = q * adj_valid.unsqueeze(-1)  # (B, T-1, 2)
    den_d0 = w_delta[..., 0].sum()
    den_d1 = w_delta[..., 1].sum()
    loss_d0 = (
        (w_delta[..., 0] * huber_err[..., 0]).sum() / den_d0
        if den_d0 > 0
        else torch.zeros((), device=pred.device, dtype=pred.dtype)
    )
    loss_d1 = (
        (w_delta[..., 1] * huber_err[..., 1]).sum() / den_d1
        if den_d1 > 0
        else torch.zeros((), device=pred.device, dtype=pred.dtype)
    )
    loss_delta = 0.5 * (loss_d0 + loss_d1)

    # 4. Auxiliary Rolling Regime Classification Loss (Flat Plateau vs. Jump Cluster)
    regime_target = compute_rolling_jump_regime(q, window=regime_window)
    regime_bce = F.binary_cross_entropy_with_logits(
        regime_logits[:, 1:], regime_target, reduction="none"
    )
    loss_regime = 0.5 * (
        (adj_valid * regime_bce[..., 0]).sum() / den_adj
        + (adj_valid * regime_bce[..., 1]).sum() / den_adj
    )

    # 5. Plateau Holding Consistency Loss
    # Penalizes spurious oscillation in `pred` during flat plateau steps (|dy| <= tau)
    w_plateau = (1.0 - q) * adj_valid.unsqueeze(-1)  # (B, T-1, 2)
    plateau_err = (dpred - dy).square()
    den_p0 = w_plateau[..., 0].sum().clamp_min(eps)
    den_p1 = w_plateau[..., 1].sum().clamp_min(eps)
    loss_plateau = 0.5 * (
        (w_plateau[..., 0] * plateau_err[..., 0]).sum() / den_p0
        + (w_plateau[..., 1] * plateau_err[..., 1]).sum() / den_p1
    )

    # 6. Differentiable weighted Pearson correlation loss
    loss_corr_list = []
    for j in range(2):
        w_j = w_level[..., j]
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

        denom_corr = torch.sqrt(var_p * var_y + eps) + eps
        corr = cov / denom_corr
        loss_corr_list.append(1.0 - corr)

    loss_corr = 0.5 * (loss_corr_list[0] + loss_corr_list[1])

    # 7. Inverse-Spread Consistency Term (t0 - t1)
    # Since t0 and t1 move as inverse complements, penalizing the error on their difference
    # forces both outputs to respect their shared jump timing
    spread_err = ((pred[..., 0] - pred[..., 1]) - (target_clip[..., 0] - target_clip[..., 1])).square()
    w_spread = 0.5 * (w_mse[..., 0] + w_mse[..., 1])
    loss_spread = (w_spread * spread_err).sum() / w_spread.sum().clamp_min(eps)

    # Total combined objective
    total_loss = (
        loss_level
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_corr * loss_corr
        + lambda_regime * loss_regime
        + lambda_plateau * loss_plateau
        + lambda_spread * loss_spread
    )
    return total_loss, loss_level, loss_jump, loss_delta, loss_corr, loss_regime, loss_plateau, loss_spread


# ==============================================================================
# 3. Dataset, Sequence Streaming & DDG-DA Regime Adaptation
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


@dataclass
class RegimeProfile:
    """Summary statistics of the target validation regime for DDG-DA weighting."""
    mean_jump_rate: np.ndarray  # shape (2,)
    std_jump_rate: np.ndarray   # shape (2,)
    mean_abs_level: np.ndarray  # shape (2,)
    std_abs_level: np.ndarray   # shape (2,)


def compute_val_regime_profile(
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    tau: float = 0.05,
) -> RegimeProfile:
    """Computes the target regime distribution from cached validation sequences (zero disk I/O)."""
    jump_rates = []
    abs_levels = []
    for t, m in zip(val_targs, val_masks):
        t_clip = np.clip(t, -2.0, 2.0)
        dy = np.abs(t_clip[1:] - t_clip[:-1])
        valid_adj = m[1:] & m[:-1]
        if np.any(valid_adj):
            jr = (dy[valid_adj] > tau).mean(axis=0)
            jump_rates.append(jr)
        if np.any(m):
            al = np.abs(t_clip[m]).mean(axis=0)
            abs_levels.append(al)

    jr_arr = np.stack(jump_rates, axis=0)
    al_arr = np.stack(abs_levels, axis=0)
    return RegimeProfile(
        mean_jump_rate=jr_arr.mean(axis=0),
        std_jump_rate=jr_arr.std(axis=0) + 1e-4,
        mean_abs_level=al_arr.mean(axis=0),
        std_abs_level=al_arr.std(axis=0) + 1e-4,
    )


def compute_batch_ddg_weights(
    y_chunk: torch.Tensor,
    profile: RegimeProfile,
    tau: float = 0.05,
    min_weight: float = 0.6,
    max_weight: float = 1.6,
) -> torch.Tensor:
    """
    Computes DDG-DA style importance weights for each sequence in the chunk
    based on statistical proximity to the validation regime distribution.
    Returns normalized weights of shape (B,) with mean ~1.0.
    """
    with torch.no_grad():
        y_clip = y_chunk.clamp(-2.0, 2.0)
        dy = (y_clip[:, 1:] - y_clip[:, :-1]).abs()
        jr = (dy > tau).float().mean(dim=1).cpu().numpy()  # (B, 2)
        al = y_clip.abs().mean(dim=1).cpu().numpy()        # (B, 2)

        z_jr = np.abs(jr - profile.mean_jump_rate) / profile.std_jump_rate
        z_al = np.abs(al - profile.mean_abs_level) / profile.std_abs_level
        dist = 0.5 * (z_jr.mean(axis=-1) + z_al.mean(axis=-1))

        # Gaussian similarity kernel: sequences matching validation regime get higher weight
        raw_w = np.exp(-0.35 * dist)
        raw_w = raw_w / max(raw_w.mean(), 1e-6)
        clipped_w = np.clip(raw_w, min_weight, max_weight)
        return torch.from_numpy(clipped_w.astype(np.float32)).to(y_chunk.device)


# ==============================================================================
# 4. Exponential Moving Average (EMA)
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
# 5. Validation and 2D (Alpha, Beta) Calibration
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: nn.Module,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Runs chunked evaluation across cached validation sequences."""
    model.eval()
    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, 128, device=device)
        h1 = torch.zeros(1, 1, 128, device=device)
        seq_preds = []

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            x_chunk = torch.from_numpy(feats[s:e]).unsqueeze(0).to(device)
            pred_chunk, _, _, _, h0, h1 = model(x_chunk, h0, h1)
            seq_preds.append(pred_chunk.squeeze(0).cpu().numpy())

        full_pred = np.vstack(seq_preds)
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

    r0 = weighted_pearson(t0, p0)
    r1 = weighted_pearson(t1, p1)
    wp = 0.5 * (r0 + r1)
    return wp, r0, r1, np.stack([p0, p1], axis=-1), np.stack([t0, t1], axis=-1)


def fit_affine_calibration(
    preds: np.ndarray,
    targets: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Fits per-target 2D affine transformation: y_cal = clamp(alpha * y + beta, -2.0, 2.0).
    Jointly searches over scaling factor `alpha` (to correct amplitude compression)
    and offset `beta` (to fix peak density shift) to maximize Weighted Pearson.
    """
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_rs = []

    alpha_grid = np.linspace(0.70, 1.85, 47)
    beta_grid = np.linspace(-0.20, 0.20, 41)

    for j in range(2):
        p_j = preds[:, j]
        t_j = targets[:, j]
        best_r = weighted_pearson(t_j, np.clip(p_j, -2.0, 2.0))
        best_a = 1.0
        best_b = 0.0

        # Two-pass coordinate ascent over (alpha, beta)
        for _ in range(2):
            for a_cand in alpha_grid:
                p_cand = np.clip(p_j * a_cand + best_b, -2.0, 2.0)
                r_cand = weighted_pearson(t_j, p_cand)
                if r_cand > best_r:
                    best_r = r_cand
                    best_a = float(a_cand)

            for b_cand in beta_grid:
                p_cand = np.clip(p_j * best_a + b_cand, -2.0, 2.0)
                r_cand = weighted_pearson(t_j, p_cand)
                if r_cand > best_r:
                    best_r = r_cand
                    best_b = float(b_cand)

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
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
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    """
    Exports single-step CalibratedStepModel to ONNX and packages submission.zip.
    """
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedStepModel(model, alpha, beta).eval()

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

    # Measure CPU single-step latency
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

    # Warmup
    for _ in range(50):
        session.run(None, ort_inputs)

    # Benchmark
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
Competition submission solution for ResConnectomeAuxiliaryGRU.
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

    # Create submission zip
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
# 7. Main Training Loop
# ==============================================================================

def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_auxiliary",
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.15,
    lambda_regime: float = 0.02,
    lambda_plateau: float = 0.05,
    lambda_spread: float = 0.10,
    regime_window: int = 32,
    ddg_reweight: bool = True,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Alfa Connectome: Regime-Aware ResConnectome FiLM-GRU Multi-Task Training")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(
        f" Multi-Task Loss: lambda_jump={lambda_jump}, lambda_delta={lambda_delta}, "
        f"lambda_corr={lambda_corr}, lambda_regime={lambda_regime}, lambda_plateau={lambda_plateau}, "
        f"lambda_spread={lambda_spread}"
    )
    print(
        f" Regime & Jump params: window={regime_window}, ddg_reweight={ddg_reweight}, "
        f"tau={tau}, huber_delta={huber_delta}, pos_weight=({pos_weight_0}, {pos_weight_1})"
    )
    print(f" Include valid in training: {include_valid}")
    print("=" * 70)

    # 1. Cache validation data & extract target RegimeProfile for DDG-DA weighting
    print(f"\nCaching {n_val_seqs} held-out validation sequences...")
    t_val_start = time.time()
    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=n_val_seqs, seed=42
    )
    val_regime_profile = compute_val_regime_profile(val_targs, val_masks, tau=tau)
    print(
        f"Cached {len(val_feats)} validation sequences in {time.time() - t_val_start:.1f}s | "
        f"Val Jump Rate: {val_regime_profile.mean_jump_rate.round(4)} | "
        f"Val |y| Mean: {val_regime_profile.mean_abs_level.round(4)}"
    )

    # 2. Build training sources list
    pf_train = pq.ParquetFile(str(train_path))
    train_only_sources: List[Tuple[pq.ParquetFile, int]] = [
        (pf_train, g) for g in range(pf_train.num_row_groups)
    ]
    valid_train_sources: List[Tuple[pq.ParquetFile, int]] = []
    if include_valid:
        pf_valid = pq.ParquetFile(str(valid_path))
        held_out_set = set(held_out_groups)
        valid_train_sources = [
            (pf_valid, g) for g in range(pf_valid.num_row_groups) if g not in held_out_set
        ]

    train_sources = train_only_sources + valid_train_sources
    if smoke_test:
        train_sources = train_sources[:batch_size]

    total_seqs = len(train_sources)
    print(f"Total training sequences: {total_seqs}")

    # 3. Initialize Model, Optimizer, Scheduler, EMA
    model = ResConnectomeAuxiliaryGRU(
        input_dim=112,
        hidden_dim=128,
        head_dim=64,
        output_dim=2,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"ResConnectomeAuxiliaryGRU parameters: {n_params:,}")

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

    # Pre-evaluate initial score
    init_wp, init_r0, init_r1, _, _ = evaluate_model_val(
        model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
    )
    print(f"Initial untrained score: WP = {init_wp:.6f} (t0: {init_r0:.6f}, t1: {init_r1:.6f})")

    best_val_wp = -1.0
    best_alpha = np.array([1.0, 1.0], dtype=np.float32)
    best_beta = np.array([0.0, 0.0], dtype=np.float32)
    global_step = 0

    scored_mask_np = np.ones(SEQUENCE_LENGTH, dtype=bool)
    scored_mask_np[:WARMUP] = False
    need_mask = torch.from_numpy(scored_mask_np).to(device)

    # Track per-sequence regime similarity scores discovered during Epoch 1 for DDG-DA sampling
    seq_similarity_cache: Dict[int, float] = {}

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        rng = random.Random(42 + epoch)

        # DDG-DA Curriculum: In final epoch, prioritize sequences closest to validation regime
        epoch_sources = list(train_sources)
        if ddg_reweight and epoch == epochs and len(seq_similarity_cache) == len(train_sources) and not smoke_test:
            # Sort by regime similarity and replace bottom 20% drift sequences with top regime matches
            ranked_indices = sorted(
                range(len(train_sources)),
                key=lambda idx: seq_similarity_cache.get(idx, 1.0),
                reverse=True,
            )
            cutoff = int(len(train_sources) * 0.80)
            top_pool = [train_sources[i] for i in ranked_indices[: max(1, int(len(train_sources) * 0.25))]]
            kept_sources = [train_sources[i] for i in ranked_indices[:cutoff]]
            replacements = [rng.choice(top_pool) for _ in range(len(train_sources) - cutoff)]
            epoch_sources = kept_sources + replacements
            print(f"[DDG-DA] Final Epoch Regime Curriculum active: replaced {len(replacements)} high-drift sequences.")

        rng.shuffle(epoch_sources)

        epoch_loss = 0.0
        epoch_level = 0.0
        epoch_jump = 0.0
        epoch_delta = 0.0
        epoch_corr = 0.0
        epoch_regime = 0.0
        epoch_plateau = 0.0
        epoch_spread = 0.0
        n_batches = 0

        for b_start in range(0, total_seqs, batch_size):
            b_end = min(b_start + batch_size, total_seqs)
            batch_pairs = epoch_sources[b_start:b_end]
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
            batch_tot_level = 0.0
            batch_tot_jump = 0.0
            batch_tot_delta = 0.0
            batch_tot_corr = 0.0
            batch_tot_regime = 0.0
            batch_tot_plateau = 0.0
            batch_tot_spread = 0.0
            seq_w_accum = np.zeros(B, dtype=np.float32)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                seq_weights = (
                    compute_batch_ddg_weights(y_chunk, val_regime_profile, tau=tau)
                    if ddg_reweight
                    else None
                )
                if seq_weights is not None:
                    seq_w_accum += seq_weights.cpu().numpy() / chunks_per_seq

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_chunk, p_logits, delta_chunk, regime_logits, next_h0, next_h1 = model(
                        x_chunk, h0, h1
                    )
                    tot_loss, l_lev, l_jmp, l_del, l_corr, l_reg, l_plat, l_spr = auxiliary_jump_delta_loss(
                        pred_chunk,
                        p_logits,
                        delta_chunk,
                        regime_logits,
                        y_chunk,
                        m_chunk,
                        seq_weights=seq_weights,
                        lambda_jump=lambda_jump,
                        lambda_delta=lambda_delta,
                        lambda_corr=lambda_corr,
                        lambda_regime=lambda_regime,
                        lambda_plateau=lambda_plateau,
                        lambda_spread=lambda_spread,
                        regime_window=regime_window,
                        tau=tau,
                        huber_delta=huber_delta,
                        pos_weight_0=pos_weight_0,
                        pos_weight_1=pos_weight_1,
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

                # Detach recurrent states for next TBPTT chunk
                h0 = next_h0.detach()
                h1 = next_h1.detach()

                batch_tot_loss += tot_loss.item()
                batch_tot_level += l_lev.item()
                batch_tot_jump += l_jmp.item()
                batch_tot_delta += l_del.item()
                batch_tot_corr += l_corr.item()
                batch_tot_regime += l_reg.item()
                batch_tot_plateau += l_plat.item()
                batch_tot_spread += l_spr.item()

            # Cache sequence regime similarity scores during Epoch 1
            if ddg_reweight and epoch == 1:
                for local_i, pair in enumerate(batch_pairs):
                    orig_idx = train_sources.index(pair)
                    seq_similarity_cache[orig_idx] = float(seq_w_accum[local_i])

            n_batches += 1
            epoch_loss += batch_tot_loss / chunks_per_seq
            epoch_level += batch_tot_level / chunks_per_seq
            epoch_jump += batch_tot_jump / chunks_per_seq
            epoch_delta += batch_tot_delta / chunks_per_seq
            epoch_corr += batch_tot_corr / chunks_per_seq
            epoch_regime += batch_tot_regime / chunks_per_seq
            epoch_plateau += batch_tot_plateau / chunks_per_seq
            epoch_spread += batch_tot_spread / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_l = epoch_loss / n_batches
                avg_lev = epoch_level / n_batches
                avg_jmp = epoch_jump / n_batches
                avg_del = epoch_delta / n_batches
                avg_corr = epoch_corr / n_batches
                avg_reg = epoch_regime / n_batches
                avg_plat = epoch_plateau / n_batches
                avg_spr = epoch_spread / n_batches
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_l:.4f} (Lev: {avg_lev:.4f}, Jmp: {avg_jmp:.4f}, Del: {avg_del:.4f}, "
                    f"Reg: {avg_reg:.4f}, Plat: {avg_plat:.4f}, Spr: {avg_spr:.4f}, Corr: {avg_corr:.4f}) | LR: {cur_lr:.2e}"
                )

        # Post-epoch evaluation using EMA weights
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model)
        ema.apply_to(val_model)
        val_model.to(device)

        raw_wp, r0, r1, val_preds, val_targets = evaluate_model_val(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )
        print(f"Raw EMA WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")

        alpha_opt, beta_opt, cal_wp, cal_r0, cal_r1 = fit_affine_calibration(val_preds, val_targets)
        print(
            f"Calibrated WP: {cal_wp:.6f} "
            f"(t0: {cal_r0:.6f} [alpha_0={alpha_opt[0]:.2f}, beta_0={beta_opt[0]:+.3f}], "
            f"t1: {cal_r1:.6f} [alpha_1={alpha_opt[1]:.2f}, beta_1={beta_opt[1]:+.3f}])"
        )

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            best_alpha = alpha_opt
            best_beta = beta_opt
            ckpt_path = art_dir / "resgru_auxiliary_best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": val_model.state_dict(),
                    "cal_wp": cal_wp,
                    "alpha": alpha_opt,
                    "beta": beta_opt,
                },
                ckpt_path,
            )
            print(f"Saved new best checkpoint -> {ckpt_path.name}")

            # Export calibrated ONNX model
            export_submission_package(
                val_model.cpu(),
                best_alpha,
                best_beta,
                output_zip_path=Path("submission_resgru_auxiliary.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)

    print("\n" + "=" * 70)
    print(" Final Training Summary")
    print("=" * 70)
    print(f"Best Calibrated Validation WP: {best_val_wp:.6f}")
    print(f"Optimal Alpha: {best_alpha}, Optimal Beta: {best_beta}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Regime-Aware ResConnectomeAuxiliaryGRU")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.05)
    parser.add_argument("--lambda-delta", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.15)
    parser.add_argument("--lambda-regime", type=float, default=0.02)
    parser.add_argument("--lambda-plateau", type=float, default=0.05)
    parser.add_argument("--lambda-spread", type=float, default=0.10)
    parser.add_argument("--regime-window", type=int, default=32)
    parser.add_argument("--ddg-reweight", action="store_true", default=True)
    parser.add_argument("--no-ddg-reweight", dest="ddg_reweight", action="store_false")
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--pos-weight-0", type=float, default=3.5)
    parser.add_argument("--pos-weight-1", type=float, default=3.5)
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
        lambda_jump=args.lambda_jump,
        lambda_delta=args.lambda_delta,
        lambda_corr=args.lambda_corr,
        lambda_regime=args.lambda_regime,
        lambda_plateau=args.lambda_plateau,
        lambda_spread=args.lambda_spread,
        regime_window=args.regime_window,
        ddg_reweight=args.ddg_reweight,
        tau=args.tau,
        huber_delta=args.huber_delta,
        pos_weight_0=args.pos_weight_0,
        pos_weight_1=args.pos_weight_1,
        weighted_level=args.weighted_level,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()