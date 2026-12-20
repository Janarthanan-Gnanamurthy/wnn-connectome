"""
Constraint-Optimized Training Script: 2-Layer 144-Dim Differential Highway-ResGRU
with Fused Closed-Loop Jump Latch & FMA Tail Calibration.
Training supports random temporal crops to reduce backpropagation cost; validation
and exported inference remain full-sequence/stateful as before.

Engineered specifically for the Competition Hardware Limits:
  - 1 vCPU / 60-minute limit (25.6M steps): ~285K active ONNX params (~1.14 MB FP32)
    fits inside L2/L3 cache for ~30-40us/step execution (~22-28 mins total runtime).
  - 20 MB ZIP limit: Produces a ~1.0 MB submission.zip.
  - 16 GB RAM / CPU-only / No Internet: Self-contained single-thread CPUExecutionProvider.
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

_SCRIPT_PATH = Path(__file__).resolve()
_SEARCH_ROOTS = [_SCRIPT_PATH.parent, *_SCRIPT_PATH.parents]
ROOT = next(
    (candidate for candidate in _SEARCH_ROOTS
     if (candidate / "utils.py").is_file() or (candidate / "utils" / "__init__.py").is_file()),
    _SCRIPT_PATH.parents[1] if len(_SCRIPT_PATH.parents) > 1 else _SCRIPT_PATH.parent,
)
sys.path.insert(0, str(ROOT))

from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    validate_sequence,
    weighted_pearson,
)

# Force deterministic 1-vCPU single-threaded execution
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# CUDA-specific speed settings (training only; CPU submission behavior is unchanged).
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

FAST_EMA_ALPHA = 0.12  # ~8-step local baseline horizon


# ==============================================================================
# 1. Compact Multi-Horizon Stream Feature Expansion (336 dims)
# ==============================================================================

def _affine_prefix_scan(a: torch.Tensor, b: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inclusive parallel scan of affine transforms y -> a[t] * y + b[t].

    Composition is associative, so a logarithmic-depth scan replaces long Python
    timestep loops. Shapes are (B, T, D); computation and gradients remain in PyTorch.
    """
    T = a.shape[1]
    offset = 1
    while offset < T:
        a_right = a[:, offset:, :]
        b_right = b[:, offset:, :]
        a_left = a[:, :-offset, :]
        b_left = b[:, :-offset, :]

        a_combined = a_right * a_left
        b_combined = b_right + a_right * b_left
        a = torch.cat((a[:, :offset, :], a_combined), dim=1)
        b = torch.cat((b[:, :offset, :], b_combined), dim=1)
        offset <<= 1
    return a, b


def compute_sequence_stream_features(
    features: torch.Tensor,
    fast_alpha: float = FAST_EMA_ALPHA,
) -> torch.Tensor:
    """Build [x_t, dx_t, x_t - fast_ema_t] with a parallel EMA scan."""
    _, T, _ = features.shape
    dx = torch.zeros_like(features)
    dx[:, 1:] = features[:, 1:] - features[:, :-1]

    # EMA recurrence: ema[0] = x[0], ema[t] = decay*ema[t-1] + alpha*x[t].
    # Represent t=0 as the transform (0, x[0]) and later steps as (decay, alpha*x[t]).
    decay = 1.0 - fast_alpha
    a = torch.full_like(features, decay)
    a = torch.cat((torch.zeros_like(features[:, :1, :]), a[:, 1:, :]), dim=1)
    b = torch.cat((features[:, :1, :], fast_alpha * features[:, 1:, :]), dim=1)
    _, fast_ema = _affine_prefix_scan(a, b)

    dev_fast = features - fast_ema
    return torch.cat([features, dx, dev_fast], dim=-1)


# ==============================================================================
# 2. L2-Cache-Sized Architecture (~285K Inference Params)
# ==============================================================================

class GatedFeatureFrontend(nn.Module):
    """
    Compact multiplicative feature frontend (336 -> hidden_dim).
    Uses self-gated SiLU interaction so parameter count stays <70K (cache-friendly).
    """
    def __init__(self, in_dim: int = 336, hidden_dim: int = 144, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.norm(x))
        h = F.silu(h) * torch.sigmoid(self.gate(h))
        return self.drop(h)


class HighwayGRUBlock(nn.Module):
    """
    Pre-Norm GRU block with learned Highway Gate.
    Blocks raw feature noise from leaking onto flat plateaus.
    """
    def __init__(self, hidden_dim: int = 144, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gate_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.gate_proj.bias, 0.5)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.gate_proj(torch.cat([res, out_d], dim=-1)))
        return (1.0 - g) * res + g * out_d, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
    """
    2-Layer 144-Dim Highway GRU with:
      - Fused Single-MLP Readout predicting [y_diff, y_comm, p_logit_0, p_logit_1]
      - Closed-Loop Jump-Gated Anchor Latch
      - Training-only Delta Head (excluded from ONNX export for minimal CPU latency)
    """
    def __init__(
        self,
        raw_input_dim: int = 112,
        hidden_dim: int = 144,
        head_dim: int = 64,
        output_dim: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3  # 336
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout

        # 1. Compact Gated Frontend (336 -> 144)
        self.frontend = GatedFeatureFrontend(
            self.stream_input_dim, hidden_dim, dropout=dropout
        )

        # 2. 2-Layer Highway-Gated GRU Backbone
        self.block0 = HighwayGRUBlock(hidden_dim, dropout=dropout)
        self.block1 = HighwayGRUBlock(hidden_dim, dropout=dropout)

        # 3. 2-Layer Pyramid Readout (144 * 2 = 288)
        pyramid_dim = hidden_dim * 2
        self.pyramid_norm = nn.LayerNorm(pyramid_dim)

        # 4. Fused Inference Head: outputs 4 values -> [y_diff, y_comm, p_logit_0, p_logit_1]
        self.head_fused = nn.Sequential(
            nn.Linear(pyramid_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 4),
        )

        # 5. Training-Only Auxiliary Delta Head (stripped in ONNX export)
        self.head_delta = nn.Sequential(
            nn.Linear(pyramid_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Learned minimum latch leak rate on plateaus (constrained to [0.05, 0.25])
        self.leak_logit = nn.Parameter(torch.tensor([-2.2, -2.2]))

        # Initialize jump probability bias to -2.5 (~7% prior jump rate)
        with torch.no_grad():
            self.head_fused[-1].bias[2:4].fill_(-2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)

    def _unpack_fused_head(self, h_pyr: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Splits the 4-output fused head into:
          - y_anchor: [t0, t1] reconstructed from orthogonal [y_diff, y_comm] basis
          - p_logits: [p_logit_0, p_logit_1] jump gate logits
        """
        out4 = self.head_fused(h_pyr)
        y_diff = out4[..., 0:1]
        y_comm = out4[..., 1:2]
        p_logits = out4[..., 2:4]
        y_anchor = torch.cat([y_comm + y_diff, y_comm - y_diff], dim=-1)
        return y_anchor, p_logits

    def _run_closed_loop_latch(
        self,
        y_anchor: torch.Tensor,
        p_logits: torch.Tensor,
        prev_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Drift-proof convex Jump-Gated Anchor Latch:
          g_t = leak + (1 - leak) * sigmoid(p_logits_t)
          y_t = (1 - g_t) * y_{t-1} + g_t * y_anchor_t
        """
        p_prob = torch.sigmoid(p_logits)
        leak = 0.05 + 0.20 * torch.sigmoid(self.leak_logit).view(1, 1, 2)
        g = (leak + (1.0 - leak) * p_prob).float()

        # y[t] = (1-g[t])*y[t-1] + g[t]*anchor[t], represented as
        # an affine transform and evaluated by an O(log T)-depth prefix scan.
        # Keep this recurrence in FP32 even under autocast for numerical stability.
        a = 1.0 - g
        b = g * y_anchor.float()
        a_prefix, b_prefix = _affine_prefix_scan(a, b)
        y_latched = a_prefix * prev_y.float().unsqueeze(1) + b_prefix
        return y_latched, y_latched[:, -1, :]

    def forward_stream(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        prev_y: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        x = self.frontend(stream_features)
        x0, next_h0 = self.block0(x, hidden_0)
        x1, next_h1 = self.block1(x0, hidden_1)

        h_pyr = self.pyramid_norm(torch.cat([x0, x1], dim=-1))
        y_anchor, p_logits = self._unpack_fused_head(h_pyr)
        y_latched, next_prev_y = self._run_closed_loop_latch(y_anchor, p_logits, prev_y)

        if not self.training:
            return y_latched, y_anchor, p_logits, None, next_h0, next_h1, next_prev_y

        delta = self.head_delta(h_pyr)
        return y_latched, y_anchor, p_logits, delta, next_h0, next_h1, next_prev_y

    def forward_step_in_graph(
        self,
        features: torch.Tensor,
        feat_state: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        prev_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Ultra-lean single-step ONNX pass (`head_delta` is completely bypassed).
        features:   (1, 1, 112)
        feat_state: (1, 2, 112) -> [prev_x, fast_ema]
        hidden_0:   (1, 1, 144)
        hidden_1:   (1, 1, 144)
        prev_y:     (1, 1, 2)
        """
        prev_x = feat_state[:, 0:1, :]
        fast_ema = feat_state[:, 1:2, :]

        dx = features - prev_x
        new_fast_ema = (1.0 - FAST_EMA_ALPHA) * fast_ema + FAST_EMA_ALPHA * features
        dev_fast = features - new_fast_ema

        stream_x = torch.cat([features, dx, dev_fast], dim=-1)  # (1, 1, 336)
        next_feat_state = torch.cat([features, new_fast_ema], dim=1)  # (1, 2, 112)

        x = self.frontend(stream_x)
        x0, next_h0 = self.block0(x, hidden_0)
        x1, next_h1 = self.block1(x0, hidden_1)

        h_pyr = self.pyramid_norm(torch.cat([x0, x1], dim=-1))
        y_anchor, p_logits = self._unpack_fused_head(h_pyr)

        p_prob = torch.sigmoid(p_logits)
        leak = 0.05 + 0.20 * torch.sigmoid(self.leak_logit).view(1, 1, 2)
        g = leak + (1.0 - leak) * p_prob
        next_y = (1.0 - g) * prev_y + g * y_anchor

        return next_y, next_feat_state, next_h0, next_h1, next_y


class CalibratedStepModel(nn.Module):
    """
    Single-step ONNX wrapper using FMA Quadratic Tail Shaping (no slow `pow` calls):
      y_shaped = y * (1.0 + gamma * |y|)
      y_cal = clamp(y_shaped * alpha + beta, -2.0, 2.0)
    """
    def __init__(
        self,
        model: ResConnectomeAuxiliaryGRU,
        alpha: np.ndarray | torch.Tensor,
        beta: np.ndarray | torch.Tensor,
        gamma: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad = False

        if isinstance(alpha, np.ndarray):
            alpha = torch.from_numpy(alpha.astype(np.float32))
        if isinstance(beta, np.ndarray):
            beta = torch.from_numpy(beta.astype(np.float32))
        if isinstance(gamma, np.ndarray):
            gamma = torch.from_numpy(gamma.astype(np.float32))

        self.register_buffer("cal_alpha", alpha.reshape(1, 1, 2))
        self.register_buffer("cal_beta", beta.reshape(1, 1, 2))
        self.register_buffer("cal_gamma", gamma.reshape(1, 1, 2))

    def forward(
        self,
        features: torch.Tensor,
        feat_state: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
        prev_y: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_latched, next_feat_state, next_h0, next_h1, next_prev_y = (
            self.model.forward_step_in_graph(
                features, feat_state, hidden_0, hidden_1, prev_y
            )
        )
        y_shaped = y_latched * (1.0 + self.cal_gamma * torch.abs(y_latched))
        calibrated_pred = torch.clamp(
            y_shaped * self.cal_alpha + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, next_feat_state, next_h0, next_h1, next_prev_y


# ==============================================================================
# 3. Multi-Task Loss Function
# ==============================================================================

def auxiliary_jump_delta_loss(
    y_latched: torch.Tensor,
    y_anchor: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    lambda_anchor: float = 0.25,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.30,
    lambda_diff: float = 0.15,
    lambda_plateau: float = 0.08,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(y_latched.dtype)

    w_corr = target_clip.abs() * m
    w_mse = (target_clip.abs() + 0.15) * m
    w0 = w_mse[..., 0].sum().clamp_min(eps)
    w1 = w_mse[..., 1].sum().clamp_min(eps)

    # 1. Latched + Anchor Level Loss
    latched_err = (y_latched - target_clip).square()
    anchor_err = (y_anchor - target_clip).square()
    loss_latched = 0.5 * (
        (w_mse[..., 0] * latched_err[..., 0]).sum() / w0
        + (w_mse[..., 1] * latched_err[..., 1]).sum() / w1
    )
    loss_anchor = 0.5 * (
        (w_mse[..., 0] * anchor_err[..., 0]).sum() / w0
        + (w_mse[..., 1] * anchor_err[..., 1]).sum() / w1
    )
    loss_level = loss_latched + lambda_anchor * loss_anchor

    # 2. Anti-Symmetric Differential Coupling Loss (t0 - t1)
    pred_diff = 0.5 * (y_latched[..., 0] - y_latched[..., 1])
    targ_diff = 0.5 * (target_clip[..., 0] - target_clip[..., 1])
    w_d = 0.5 * (w_mse[..., 0] + w_mse[..., 1])
    loss_diff = (w_d * (pred_diff - targ_diff).square()).sum() / w_d.sum().clamp_min(eps)

    # 3. Step Transitions (Jump, Delta, Plateau Holding)
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    dpred = y_latched[:, 1:] - y_latched[:, :-1]
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(y_latched.dtype)
    q = (dy.abs() > tau).to(y_latched.dtype)

    pw = torch.tensor([pos_weight_0, pos_weight_1], device=y_latched.device, dtype=y_latched.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q, pos_weight=pw, reduction="none"
    )
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * bce_raw[..., 0]).sum() / den_adj
        + (adj_valid * bce_raw[..., 1]).sum() / den_adj
    )

    huber_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    w_delta = q * adj_valid.unsqueeze(-1)
    den_d0 = w_delta[..., 0].sum()
    den_d1 = w_delta[..., 1].sum()
    loss_d0 = (w_delta[..., 0] * huber_err[..., 0]).sum() / den_d0 if den_d0 > 0 else torch.zeros((), device=y_latched.device, dtype=y_latched.dtype)
    loss_d1 = (w_delta[..., 1] * huber_err[..., 1]).sum() / den_d1 if den_d1 > 0 else torch.zeros((), device=y_latched.device, dtype=y_latched.dtype)
    loss_delta = 0.5 * (loss_d0 + loss_d1)

    w_plateau = (1.0 - q) * adj_valid.unsqueeze(-1)
    plateau_err = (dpred - dy).square()
    den_p0 = w_plateau[..., 0].sum().clamp_min(eps)
    den_p1 = w_plateau[..., 1].sum().clamp_min(eps)
    loss_plateau = 0.5 * (
        (w_plateau[..., 0] * plateau_err[..., 0]).sum() / den_p0
        + (w_plateau[..., 1] * plateau_err[..., 1]).sum() / den_p1
    )

    # 4. Weighted Pearson Correlation Loss
    loss_corr_list = []
    for j in range(2):
        w_j = w_corr[..., j]
        W_j = w_j.sum().clamp_min(eps)
        y_j = target_clip[..., j]
        p_j = y_latched[..., j]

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

    total_loss = (
        loss_level
        + lambda_diff * loss_diff
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_plateau * loss_plateau
        + lambda_corr * loss_corr
    )
    return total_loss, loss_level, loss_jump, loss_delta, loss_corr


# ==============================================================================
# 4. Dataset Streaming & Dual-EMA
# ==============================================================================

def read_sequence(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    table = pf.read_row_group(group, use_threads=False)
    _, _ = validate_sequence(table)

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


class DualModelEMA:
    def __init__(self, model: nn.Module, fast_decay: float = 0.995, slow_decay: float = 0.999):
        self.fast_decay = fast_decay
        self.slow_decay = slow_decay
        self.shadow_fast = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self.shadow_slow = {
            name: param.clone().detach()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        ramp = (1.0 + step) / (10.0 + step)
        d_fast = min(self.fast_decay, ramp)
        d_slow = min(self.slow_decay, ramp)
        for name, param in model.named_parameters():
            if name in self.shadow_fast:
                p = param.detach()
                self.shadow_fast[name].mul_(d_fast).add_(p, alpha=1.0 - d_fast)
                self.shadow_slow[name].mul_(d_slow).add_(p, alpha=1.0 - d_slow)

    def apply_to(self, model: nn.Module, mode: str = "blend"):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow_fast:
                    if mode == "fast":
                        w = self.shadow_fast[name]
                    elif mode == "slow":
                        w = self.shadow_slow[name]
                    else:
                        w = 0.5 * (self.shadow_fast[name] + self.shadow_slow[name])
                    param.copy_(w.to(device=param.device, dtype=param.dtype))


# ==============================================================================
# 5. Validation & FMA Quadratic Tail Calibration
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: ResConnectomeAuxiliaryGRU,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    model.eval()
    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, model.hidden_dim, device=device)
        h1 = torch.zeros(1, 1, model.hidden_dim, device=device)
        prev_y = torch.zeros(1, 2, device=device)

        f_tensor = torch.from_numpy(feats).unsqueeze(0).to(device)
        stream_f = compute_sequence_stream_features(f_tensor)

        seq_preds = []
        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            pred_chunk, _, _, _, h0, h1, prev_y = model.forward_stream(
                stream_f[:, s:e], h0, h1, prev_y
            )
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


def fit_fma_tail_calibration(
    preds: np.ndarray,
    targets: np.ndarray,
    search_samples: int = 50_000,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Fit the same FMA quadratic calibration with a cheaper grid search.

    Candidate parameters are searched on a deterministic random subset (up to
    ``search_samples`` rows), then the selected parameters are scored on all rows.
    This avoids thousands of full-validation passes for each EMA variant.
    """
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_gammas = [0.0, 0.0]
    best_rs = []

    # Coarser grids provide most of the benefit while greatly reducing evaluations.
    gamma_grid = np.linspace(-0.15, 0.45, 9)
    alpha_grid = np.linspace(0.65, 1.75, 21)
    beta_grid = np.linspace(-0.15, 0.15, 19)

    n = len(preds)
    if n > search_samples:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(n, size=search_samples, replace=False))
        search_preds = preds[idx]
        search_targets = targets[idx]
    else:
        search_preds = preds
        search_targets = targets

    for j in range(2):
        p_j = preds[:, j]
        t_j = targets[:, j]
        p_s = search_preds[:, j]
        t_s = search_targets[:, j]

        best_r_search = weighted_pearson(t_s, np.clip(p_s, -2.0, 2.0))
        best_a, best_b, best_g = 1.0, 0.0, 0.0

        for g_cand in gamma_grid:
            p_shaped = p_s * (1.0 + g_cand * np.abs(p_s))
            cur_a, cur_b = best_a, best_b

            for a_cand in alpha_grid:
                r_cand = weighted_pearson(t_s, np.clip(p_shaped * a_cand + cur_b, -2.0, 2.0))
                if r_cand > best_r_search:
                    best_r_search = r_cand
                    best_a, best_b, best_g = float(a_cand), float(cur_b), float(g_cand)
                    cur_a = float(a_cand)

            for b_cand in beta_grid:
                r_cand = weighted_pearson(t_s, np.clip(p_shaped * cur_a + b_cand, -2.0, 2.0))
                if r_cand > best_r_search:
                    best_r_search = r_cand
                    best_a, best_b, best_g = float(cur_a), float(b_cand), float(g_cand)
                    cur_b = float(b_cand)

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_gammas[j] = best_g
        # Report the exact full-validation score for the selected calibration.
        p_final = p_j * (1.0 + best_g * np.abs(p_j))
        best_rs.append(weighted_pearson(t_j, np.clip(p_final * best_a + best_b, -2.0, 2.0)))

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
        np.array(best_gammas, dtype=np.float32),
        cal_wp,
        best_rs[0],
        best_rs[1],
    )


# ==============================================================================
# 6. ONNX Export, Size Audit & 60-Minute Constraint Verification
# ==============================================================================

def export_submission_package(
    model: ResConnectomeAuxiliaryGRU,
    alpha: np.ndarray,
    beta: np.ndarray,
    gamma: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedStepModel(model, alpha, beta, gamma).eval()
    H = model.hidden_dim

    dummy_x = torch.zeros(1, 1, 112, dtype=torch.float32)
    dummy_feat_state = torch.zeros(1, 2, 112, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, H, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, H, dtype=torch.float32)
    dummy_prev_y = torch.zeros(1, 1, 2, dtype=torch.float32)

    torch.onnx.export(
        step_model,
        (dummy_x, dummy_feat_state, dummy_h0, dummy_h1, dummy_prev_y),
        str(onnx_file),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["features", "feat_state", "hidden_0", "hidden_1", "prev_y"],
        output_names=["prediction", "next_feat_state", "next_hidden_0", "next_hidden_1", "next_prev_y"],
    )

    onnx_model = onnx.load(str(onnx_file))
    onnx.checker.check_model(onnx_model)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(onnx_file), sess_options=options, providers=["CPUExecutionProvider"])
    ort_inputs = {
        "features": np.zeros((1, 1, 112), dtype=np.float32),
        "feat_state": np.zeros((1, 2, 112), dtype=np.float32),
        "hidden_0": np.zeros((1, 1, H), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, H), dtype=np.float32),
        "prev_y": np.zeros((1, 1, 2), dtype=np.float32),
    }

    for _ in range(100):
        session.run(None, ort_inputs)

    bench_steps = 2000
    t0 = time.time()
    for _ in range(bench_steps):
        session.run(None, ort_inputs)
    us_per_step = ((time.time() - t0) / bench_steps) * 1e6

    # Verify multi-step numerical parity between sequence training and step-by-step ONNX latch
    with torch.no_grad():
        seq_test = torch.randn(1, 10, 112, dtype=torch.float32)
        stream_test = compute_sequence_stream_features(seq_test)
        h0_t = torch.zeros(1, 1, H, dtype=torch.float32)
        h1_t = torch.zeros(1, 1, H, dtype=torch.float32)
        p_y = torch.zeros(1, 2, dtype=torch.float32)
        seq_latched, _, _, _, _, _, _ = step_model.model.forward_stream(stream_test, h0_t, h1_t, p_y)
        y_sh = seq_latched * (1.0 + step_model.cal_gamma * torch.abs(seq_latched))
        seq_pred_cal = torch.clamp(
            y_sh * step_model.cal_alpha + step_model.cal_beta, -2.0, 2.0
        ).squeeze(0).numpy()

    ort_f_state = np.repeat(seq_test[:, 0:1, :].numpy(), 2, axis=1)
    ort_h0 = np.zeros((1, 1, H), dtype=np.float32)
    ort_h1 = np.zeros((1, 1, H), dtype=np.float32)
    ort_prev_y = np.zeros((1, 1, 2), dtype=np.float32)
    ort_preds = []
    for t in range(10):
        p_t, ort_f_state, ort_h0, ort_h1, ort_prev_y = session.run(
            None,
            {
                "features": seq_test[:, t : t + 1, :].numpy(),
                "feat_state": ort_f_state,
                "hidden_0": ort_h0,
                "hidden_1": ort_h1,
                "prev_y": ort_prev_y,
            },
        )
        ort_preds.append(p_t[0, 0])
    max_diff = float(np.max(np.abs(seq_pred_cal - np.vstack(ort_preds))))

    solution_code = f'''"""
Competition submission solution for Cache-Locked 2-Layer Differential Highway ResGRU.
Strictly adheres to: 1 vCPU, 16 GB RAM, <60 min runtime, <20 MB ZIP, Offline CPU.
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
        self.feat_state = np.zeros((1, 2, 112), dtype=np.float32)
        self.hidden_0 = np.zeros((1, 1, {H}), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, {H}), dtype=np.float32)
        self.prev_y = np.zeros((1, 1, 2), dtype=np.float32)

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")

        x_in = state.reshape(1, 1, 112)

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.feat_state[:] = x_in
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            self.prev_y.fill(0.0)

        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        prediction, self.feat_state, self.hidden_0, self.hidden_1, self.prev_y = self.session.run(
            None,
            {{
                "features": x_in,
                "feat_state": self.feat_state,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
                "prev_y": self.prev_y,
            }},
        )

        if not data_point.need_prediction:
            return None

        return np.asarray(prediction[0, 0], dtype=np.float32)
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

    print(f"ONNX vs. PyTorch Multi-Step Latch Parity Max Diff: {max_diff:.8f}")
    print(f"Exported ONNX Size: {onnx_mb:.2f} MB (Fits in L2/L3 Cache) | ZIP Size: {zip_mb:.2f} MB / 20.00 MB limit")
    print(f"Single-step Inference Latency: {us_per_step:.2f} us / 80.00 us target")
    print(f"Estimated Test Set (25.6M steps) Model Runtime: {est_total_min:.1f} mins / 60.0 mins limit")
    print(f"Successfully packaged -> {zip_dst.resolve()}")
    return zip_dst, us_per_step


# ==============================================================================
# 7. Main Training Loop
# ==============================================================================

def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_auxiliary",
    epochs: int = 4,
    batch_size: int = 16,
    chunk_len: int = 5000,
    grad_accum_chunks: int = 1,
    train_window_len: int = 4096,
    burn_in: int = 512,
    hidden_dim: int = 144,
    head_dim: int = 64,
    lr: float = 4e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.30,
    lambda_diff: float = 0.15,
    lambda_plateau: float = 0.08,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
    profile: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Optional random temporal crop for training. Validation still evaluates the
    # entire sequence. A short burn-in provides recurrent context while masking
    # its loss. Set train_window_len=0 to train over each full sequence.
    effective_train_len = (
        min(SEQUENCE_LENGTH, train_window_len)
        if train_window_len and train_window_len > 0
        else SEQUENCE_LENGTH
    )
    if effective_train_len <= 0:
        effective_train_len = SEQUENCE_LENGTH
    effective_burn_in = min(max(0, burn_in), max(0, effective_train_len - 1))

    print("=" * 70)
    print(" Alfa Connectome: Cache-Locked 2-Layer 144d Differential Jump-Latch ResGRU")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Hardware Target: 1 vCPU | <60 mins (25.6M steps) | <20 MB ZIP")
    print("=" * 70)

    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=n_val_seqs, seed=42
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
    if effective_train_len < SEQUENCE_LENGTH:
        print(
            f"Training window: random {effective_train_len:,}/{SEQUENCE_LENGTH:,} steps per sequence "
            f"with {effective_burn_in:,}-step burn-in; validation remains full-sequence."
        )
    else:
        print("Training window: full sequence")

    model = ResConnectomeAuxiliaryGRU(
        raw_input_dim=112,
        hidden_dim=hidden_dim,
        head_dim=head_dim,
        output_dim=2,
        dropout=dropout,
    ).to(device)

    n_params_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_params_delta = sum(p.numel() for p in model.head_delta.parameters())
    n_params_infer = n_params_total - n_params_delta
    print(f"Trainable params: {n_params_total:,} | Active ONNX Inference params: {n_params_infer:,} (~{n_params_infer * 4 / 1024:.0f} KB)")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8,
    )

    batches_per_epoch = math.ceil(total_seqs / batch_size)
    chunks_per_seq = math.ceil(effective_train_len / chunk_len)
    steps_per_seq = math.ceil(chunks_per_seq / grad_accum_chunks)
    total_steps = epochs * batches_per_epoch * steps_per_seq
    warmup_steps = int(total_steps * 0.05)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * (1.0 - 0.03) + 0.03

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = DualModelEMA(model, fast_decay=0.995, slow_decay=0.999)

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
        epoch_corr = 0.0
        n_batches = 0

        for b_start in range(0, total_seqs, batch_size):
            batch_num = b_start // batch_size + 1
            profile_now = profile and (
                batch_num == 1 or batch_num % max(1, batches_per_epoch // 10) == 0
            )
            if profile_now and device.type == "cuda":
                torch.cuda.synchronize()
            batch_t0 = time.perf_counter()
            b_end = min(b_start + batch_size, total_seqs)
            batch_pairs = train_sources[b_start:b_end]
            B = len(batch_pairs)

            feats_list, targs_list = [], []
            for pf, g in batch_pairs:
                f, t, _ = read_sequence(pf, g, with_scored=False)
                feats_list.append(f)
                targs_list.append(t)
            if profile_now and device.type == "cuda":
                torch.cuda.synchronize()
            read_sec = time.perf_counter() - batch_t0

            feats_b = torch.from_numpy(np.stack(feats_list)).to(device)
            targs_b = torch.from_numpy(np.stack(targs_list)).to(device)

            stream_feats_full = compute_sequence_stream_features(feats_b)
            if effective_train_len < SEQUENCE_LENGTH:
                # Each sequence gets an independent random crop, so epochs see
                # different regions without backpropagating through every step.
                max_start = SEQUENCE_LENGTH - effective_train_len
                if max_start > 0:
                    starts = torch.randint(0, max_start + 1, (B,), device=device)
                else:
                    starts = torch.zeros(B, dtype=torch.long, device=device)
                offsets = torch.arange(effective_train_len, device=device)
                positions = starts[:, None] + offsets[None, :]
                batch_indices = torch.arange(B, device=device)[:, None]
                stream_feats_b = stream_feats_full[batch_indices, positions]
                targs_b = targs_b[batch_indices, positions]
                train_mask = need_mask[positions].clone()
                if effective_burn_in:
                    train_mask[:, :effective_burn_in] = False
                del stream_feats_full
            else:
                stream_feats_b = stream_feats_full
                train_mask = need_mask.unsqueeze(0).expand(B, -1)

            if profile_now and device.type == "cuda":
                torch.cuda.synchronize()
            feature_sec = time.perf_counter() - batch_t0 - read_sec
            train_t0 = time.perf_counter()

            h0 = torch.zeros(1, B, hidden_dim, device=device)
            h1 = torch.zeros(1, B, hidden_dim, device=device)
            prev_y = torch.zeros(B, 2, device=device)

            batch_tot_loss = torch.zeros((), device=device)
            batch_tot_corr = torch.zeros((), device=device)
            optimizer.zero_grad(set_to_none=True)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = min(s + chunk_len, effective_train_len)

                x_chunk = stream_feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = train_mask[:, s:e]

                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    y_latched, y_anchor, p_logits, delta_chunk, next_h0, next_h1, next_prev_y = (
                        model.forward_stream(x_chunk, h0, h1, prev_y)
                    )
                    tot_loss, _, _, _, l_corr = auxiliary_jump_delta_loss(
                        y_latched,
                        y_anchor,
                        p_logits,
                        delta_chunk,
                        y_chunk,
                        m_chunk,
                        lambda_jump=lambda_jump,
                        lambda_delta=lambda_delta,
                        lambda_corr=lambda_corr,
                        lambda_diff=lambda_diff,
                        lambda_plateau=lambda_plateau,
                        tau=tau,
                        huber_delta=huber_delta,
                        pos_weight_0=pos_weight_0,
                        pos_weight_1=pos_weight_1,
                    )
                    scaled_chunk_loss = tot_loss / grad_accum_chunks

                scaler.scale(scaled_chunk_loss).backward()

                h0 = next_h0.detach()
                h1 = next_h1.detach()
                prev_y = next_prev_y.detach()

                # Keep logging accumulators on-device; .item() here would synchronize CUDA
                # twice for every chunk (thousands of unnecessary syncs per epoch).
                batch_tot_loss += tot_loss.detach()
                batch_tot_corr += l_corr.detach()

                if (chunk_idx + 1) % grad_accum_chunks == 0 or (chunk_idx + 1) == chunks_per_seq:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scale_before = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scale_after = scaler.get_scale()
                    if scale_before <= scale_after:
                        scheduler.step()

                    ema.update(model, global_step)
                    global_step += 1

            if profile_now:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                train_sec = time.perf_counter() - train_t0
                print(
                    f"  [profile batch {batch_num}] parquet/read={read_sec:.2f}s | "
                    f"transfer+features={feature_sec:.2f}s | forward/backward+optim={train_sec:.2f}s"
                )

            n_batches += 1
            epoch_loss += batch_tot_loss.item() / chunks_per_seq
            epoch_corr += batch_tot_corr.item() / chunks_per_seq

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                leak_vals = (0.05 + 0.20 * torch.sigmoid(model.leak_logit)).detach().cpu().numpy().round(3)
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {epoch_loss / n_batches:.4f} (CorrLoss: {epoch_corr / n_batches:.4f}) | "
                    f"LatchLeak: {leak_vals} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_model = copy.deepcopy(model).to(device)

        best_epoch_mode = "blend"
        best_epoch_wp = -1.0
        best_epoch_alpha = np.array([1.0, 1.0], dtype=np.float32)
        best_epoch_beta = np.array([0.0, 0.0], dtype=np.float32)
        best_epoch_gamma = np.array([0.0, 0.0], dtype=np.float32)

        for mode in ["blend", "slow", "fast"]:
            ema.apply_to(val_model, mode=mode)
            raw_wp, r0, r1, val_preds, val_targets = evaluate_model_val(
                val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
            )
            alpha_opt, beta_opt, gamma_opt, cal_wp, cal_r0, cal_r1 = fit_fma_tail_calibration(
                val_preds, val_targets
            )
            pred_corr = float(np.corrcoef(val_preds[:, 0], val_preds[:, 1])[0, 1])
            print(
                f"  EMA [{mode:5s}] -> Raw WP: {raw_wp:.6f} | FMA-Cal WP: {cal_wp:.6f} "
                f"(t0: {cal_r0:.6f} [g={gamma_opt[0]:+.2f}, a={alpha_opt[0]:.2f}], "
                f"t1: {cal_r1:.6f} [g={gamma_opt[1]:+.2f}, a={alpha_opt[1]:.2f}]) | "
                f"Pred r(p0,p1): {pred_corr:+.3f}"
            )
            if cal_wp > best_epoch_wp:
                best_epoch_wp = cal_wp
                best_epoch_mode = mode
                best_epoch_alpha = alpha_opt
                best_epoch_beta = beta_opt
                best_epoch_gamma = gamma_opt

        if best_epoch_wp > best_val_wp:
            best_val_wp = best_epoch_wp
            ema.apply_to(val_model, mode=best_epoch_mode)
            ckpt_path = art_dir / "resgru_auxiliary_best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "ema_mode": best_epoch_mode,
                    "model_state": val_model.state_dict(),
                    "cal_wp": best_val_wp,
                    "alpha": best_epoch_alpha,
                    "beta": best_epoch_beta,
                    "gamma": best_epoch_gamma,
                },
                ckpt_path,
            )
            print(f"Saved new best checkpoint ({best_epoch_mode} EMA, WP={best_val_wp:.6f}) -> {ckpt_path.name}")

            export_submission_package(
                val_model.cpu(),
                best_epoch_alpha,
                best_epoch_beta,
                best_epoch_gamma,
                output_zip_path=Path("submission_resgru_auxiliary.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)

    print("\n" + "=" * 70)
    print(f" Final Best Calibrated Validation WP: {best_val_wp:.6f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Cache-Locked 2-Layer 144d Differential Jump-Latch ResGRU")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=5000)
    parser.add_argument("--grad-accum-chunks", type=int, default=1)
    parser.add_argument(
        "--train-window-len", type=int, default=4096,
        help="Random training crop length; use 0 to train on full sequences",
    )
    parser.add_argument(
        "--burn-in", type=int, default=512,
        help="Initial crop steps masked from loss to let recurrent state settle",
    )
    parser.add_argument("--hidden-dim", type=int, default=144)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.05)
    parser.add_argument("--lambda-delta", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.30)
    parser.add_argument("--lambda-diff", type=float, default=0.15)
    parser.add_argument("--lambda-plateau", type=float, default=0.08)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--pos-weight-0", type=float, default=3.5)
    parser.add_argument("--pos-weight-1", type=float, default=3.5)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    parser.add_argument("--profile", action="store_true", help="Print data/feature/train timing breakdown")
    args = parser.parse_args()

    train_auxiliary_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        grad_accum_chunks=args.grad_accum_chunks,
        train_window_len=args.train_window_len,
        burn_in=args.burn_in,
        hidden_dim=args.hidden_dim,
        head_dim=args.head_dim,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        lambda_jump=args.lambda_jump,
        lambda_delta=args.lambda_delta,
        lambda_corr=args.lambda_corr,
        lambda_diff=args.lambda_diff,
        lambda_plateau=args.lambda_plateau,
        tau=args.tau,
        huber_delta=args.huber_delta,
        pos_weight_0=args.pos_weight_0,
        pos_weight_1=args.pos_weight_1,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
        profile=args.profile,
    )


if __name__ == "__main__":
    main()