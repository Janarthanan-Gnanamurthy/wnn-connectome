"""
Training Script for Stateful Edge-Aware Highway ResGRU with Jump-Gated Filtering.

Key Architectural Upgrades over Baseline ResConnectomeAuxiliaryGRU:
  1. Explicit Stream Edge Features: Computes [x_t, dx_t = x_t - x_{t-1}, dev_t = x_t - EMA(x_t)]
     (336 dims) so the model sees instantaneous step transitions without wasting GRU state capacity.
  2. Highway-Gated Recurrent Blocks: Replaces un-gated `res + out` with a learned sigmoid
     highway gate `g * res + (1 - g) * out` to block raw feature noise from leaking onto flat plateaus.
  3. Dual State + Backbone Readout: Concatenates the final GRU hidden state with the normalized
     backbone representation before predicting [t0, t1].
  4. Zero-Drift Jump-Gated Filter: Uses predicted jump probability p_jump at inference time in a
     bounded convex filter `y_t = (1 - g_t) * y_{t-1} + g_t * y_direct` tuned directly on validation WP.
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

EMA_ALPHA_FEAT = 0.10  # Fast 10-step feature EMA for local baseline deviation


# ==============================================================================
# 1. Vectorized & Single-Step Stream Feature Expansion
# ==============================================================================

def compute_sequence_stream_features(features: torch.Tensor, alpha: float = EMA_ALPHA_FEAT) -> torch.Tensor:
    """
    Vectorized computation of [x_t, dx_t, x_t - ema_t] across sequences (B, T, D) -> (B, T, 3*D).
    """
    B, T, D = features.shape
    dx = torch.zeros_like(features)
    dx[:, 1:] = features[:, 1:] - features[:, :-1]

    # Compute causal exponential moving average along time dimension
    ema = torch.empty_like(features)
    cur = features[:, 0]
    ema[:, 0] = cur
    one_minus_a = 1.0 - alpha
    for t in range(1, T):
        cur = one_minus_a * cur + alpha * features[:, t]
        ema[:, t] = cur

    dev = features - ema
    return torch.cat([features, dx, dev], dim=-1)


# ==============================================================================
# 2. Highway-Gated Model Architecture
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
        # Learned gate deciding how much recurrent state vs. residual stream to pass
        self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.highway_gate.bias, 0.5)  # Favor recurrent state initially

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        # g=1 uses gated GRU output, g=0 passes residual
        mixed = (1.0 - g) * res + g * out_d
        return mixed, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
    """
    2-Layer Highway-Gated GRU with Stream Edge Features ([x, dx, x - ema])
    and Dual State Readout.
    """
    def __init__(
        self,
        raw_input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 64,
        output_dim: int = 2,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3  # [x_t, dx_t, dev_t]
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout

        # 1. Stream feature normalization + projection (336 -> 128)
        self.in_norm = nn.LayerNorm(self.stream_input_dim)
        self.input_proj = nn.Linear(self.stream_input_dim, hidden_dim)

        # 2. Highway-Gated GRU blocks (2 layers)
        self.blocks = nn.ModuleList([
            HighwayGRUBlock(hidden_dim, dropout=dropout),
            HighwayGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm on concatenated [backbone_out, gru_layer1_out] (256 dims)
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Multi-Task Heads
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

        self.head_delta = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)

    def forward_from_stream_features(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Forward pass given precomputed (B, T, 336) stream features.
        Returns (y_direct, p_logits, delta, next_h0, next_h1).
        """
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        y_direct = self.head_direct(h)
        p_logits = self.head_p(h)

        if not self.training:
            return y_direct, p_logits, None, next_h0, next_h1

        delta = self.head_delta(h)
        return y_direct, p_logits, delta, next_h0, next_h1

    def forward_step(
        self,
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass (stream_features: 1, 1, 336).
        Returns (y_direct, p_prob, next_h0, next_h1).
        """
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)
        y_direct = self.head_direct(h)
        p_prob = torch.sigmoid(self.head_p(h))
        return y_direct, p_prob, next_h0, next_h1


class CalibratedStepModel(nn.Module):
    """
    Self-contained single-step ONNX inference model.
    Outputs calibrated direct prediction and jump probability so solution.py
    can apply zero-drift jump-gated plateau filtering.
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
        stream_features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        y_direct, p_prob, next_h0, next_h1 = self.model.forward_step(
            stream_features, hidden_0, hidden_1
        )
        calibrated_pred = torch.clamp(
            y_direct * self.cal_alpha + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, p_prob, next_h0, next_h1


# ==============================================================================
# 3. Loss Function (Baseline-Floored Weighted MSE + Jump/Delta + Correlation)
# ==============================================================================

def auxiliary_jump_delta_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.15,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)

    # 1. Direct-level loss with 0.10 weight floor so near-zero plateaus don't hallucinate waves
    level_err = (pred - target_clip).square()
    w_corr = target_clip.abs() * m
    w_mse = (target_clip.abs() + 0.10) * m
    if weighted_level:
        w0 = w_mse[..., 0].sum().clamp_min(eps)
        w1 = w_mse[..., 1].sum().clamp_min(eps)
        loss_level = 0.5 * (
            (w_mse[..., 0] * level_err[..., 0]).sum() / w0
            + (w_mse[..., 1] * level_err[..., 1]).sum() / w1
        )
    else:
        den_m = m.sum().clamp_min(eps)
        loss_level = 0.5 * (
            (m[..., 0] * level_err[..., 0]).sum() / den_m
            + (m[..., 0] * level_err[..., 1]).sum() / den_m
        )

    # 2. Adjacent step differences
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)
    q = (dy.abs() > tau).to(pred.dtype)

    pw = torch.tensor([pos_weight_0, pos_weight_1], device=pred.device, dtype=pred.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q, pos_weight=pw, reduction="none"
    )
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * bce_raw[..., 0]).sum() / den_adj
        + (adj_valid * bce_raw[..., 1]).sum() / den_adj
    )

    # 3. Conditional delta loss on jump steps + plateau consistency on non-jump steps
    huber_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    w_delta = q * adj_valid.unsqueeze(-1)
    den_d0 = w_delta[..., 0].sum()
    den_d1 = w_delta[..., 1].sum()
    loss_d0 = (w_delta[..., 0] * huber_err[..., 0]).sum() / den_d0 if den_d0 > 0 else torch.zeros((), device=pred.device, dtype=pred.dtype)
    loss_d1 = (w_delta[..., 1] * huber_err[..., 1]).sum() / den_d1 if den_d1 > 0 else torch.zeros((), device=pred.device, dtype=pred.dtype)
    loss_delta = 0.5 * (loss_d0 + loss_d1)

    # 4. Exact competition Weighted Pearson loss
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

        denom_corr = torch.sqrt(var_p * var_y + eps) + eps
        corr = cov / denom_corr
        loss_corr_list.append(1.0 - corr)

    loss_corr = 0.5 * (loss_corr_list[0] + loss_corr_list[1])

    total_loss = (
        loss_level
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_corr * loss_corr
    )
    return total_loss, loss_level, loss_jump, loss_delta, loss_corr


# ==============================================================================
# 4. Dataset & Validation Utilities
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
# 5. Validation & Jump-Gated Filter Tuning
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: ResConnectomeAuxiliaryGRU,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    """
    Evaluates model on validation sequences and returns per-sequence predictions & jump probs
    so we can tune both affine calibration and the jump-gated leaky filter.
    """
    model.eval()
    seq_preds_list, seq_probs_list = [], []
    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []

    for feats, targets, mask in zip(val_feats, val_targs, val_masks):
        T = feats.shape[0]
        h0 = torch.zeros(1, 1, 128, device=device)
        h1 = torch.zeros(1, 1, 128, device=device)

        # Compute full-sequence stream features [x, dx, dev]
        f_tensor = torch.from_numpy(feats).unsqueeze(0).to(device)
        stream_f = compute_sequence_stream_features(f_tensor)

        seq_preds, seq_probs = [], []
        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            pred_chunk, p_logits_chunk, _, h0, h1 = model.forward_from_stream_features(
                stream_f[:, s:e], h0, h1
            )
            seq_preds.append(pred_chunk.squeeze(0).cpu().numpy())
            seq_probs.append(torch.sigmoid(p_logits_chunk).squeeze(0).cpu().numpy())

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

    r0 = weighted_pearson(t0, p0)
    r1 = weighted_pearson(t1, p1)
    wp = 0.5 * (r0 + r1)
    return wp, r0, r1, seq_preds_list, seq_probs_list, val_targs, val_masks


def apply_jump_filter_seq(
    preds: np.ndarray,
    probs: np.ndarray,
    base_rate: float,
    jump_gain: float,
    target_idx: int,
) -> np.ndarray:
    """
    Applies bounded convex jump-gated filter along sequence:
      g_t = clip(base_rate + jump_gain * p_prob_t, 0.05, 1.0)
      y_filt[t] = (1 - g_t) * y_filt[t-1] + g_t * y_raw[t]
    If base_rate == 1.0, returns y_raw unchanged.
    """
    if base_rate >= 0.999:
        return preds[:, target_idx]

    y_raw = preds[:, target_idx]
    p_j = probs[:, target_idx]
    g = np.clip(base_rate + jump_gain * p_j, 0.05, 1.0)

    out = np.empty_like(y_raw)
    cur = y_raw[0]
    out[0] = cur
    for t in range(1, len(y_raw)):
        gt = g[t]
        cur = (1.0 - gt) * cur + gt * y_raw[t]
        out[t] = cur
    return out


def fit_calibration_and_filter(
    seq_preds_list: List[np.ndarray],
    seq_probs_list: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Jointly tunes:
      1. Convex jump-gated plateau filter (base_rate, jump_gain)
      2. Affine calibration (alpha, beta)
    Includes base_rate=1.0 (no filter) in the grid so it strictly improves or matches raw WP.
    """
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_base_rates = [1.0, 1.0]
    best_jump_gains = [0.0, 0.0]
    best_rs = []

    targs_cat = [
        np.concatenate([t[m, 0] for t, m in zip(val_targs, val_masks)]),
        np.concatenate([t[m, 1] for t, m in zip(val_targs, val_masks)]),
    ]

    # Candidate filter configs: (base_rate, jump_gain). (1.0, 0.0) = pure un-filtered direct output
    filter_candidates = [
        (1.00, 0.00),
        (0.75, 0.25),
        (0.60, 0.40),
        (0.45, 0.55),
        (0.30, 0.70),
    ]

    for j in range(2):
        t_j = targs_cat[j]
        best_r = -1.0
        best_a, best_b = 1.0, 0.0
        best_br, best_jg = 1.0, 0.0

        for br, jg in filter_candidates:
            filt_chunks = [
                apply_jump_filter_seq(p, pr, br, jg, j)[m]
                for p, pr, m in zip(seq_preds_list, seq_probs_list, val_masks)
            ]
            p_j = np.concatenate(filt_chunks)

            # Tune alpha and beta for this filter setting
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
                best_br, best_jg = br, jg

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_base_rates[j] = best_br
        best_jump_gains[j] = best_jg
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
        np.array(best_base_rates, dtype=np.float32),
        np.array(best_jump_gains, dtype=np.float32),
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
    base_rates: np.ndarray,
    jump_gains: np.ndarray,
    output_zip_path: str | Path,
    artifacts_dir: str | Path,
) -> Tuple[Path, float]:
    art_path = Path(artifacts_dir)
    art_path.mkdir(parents=True, exist_ok=True)
    onnx_file = art_path / "model.onnx"

    step_model = CalibratedStepModel(model, alpha, beta).eval()

    dummy_stream_x = torch.zeros(1, 1, 336, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, 128, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, 128, dtype=torch.float32)

    torch.onnx.export(
        step_model,
        (dummy_stream_x, dummy_h0, dummy_h1),
        str(onnx_file),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["stream_features", "hidden_0", "hidden_1"],
        output_names=["prediction", "jump_prob", "next_hidden_0", "next_hidden_1"],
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
        "stream_features": np.zeros((1, 1, 336), dtype=np.float32),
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

    solution_code = f'''"""
Competition submission solution for Edge-Aware Highway ResConnectomeAuxiliaryGRU.
Computes [x_t, dx_t, x_t - ema_t] stream features and runs single-threaded ONNX Runtime.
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
BASE_RATES = np.array([{base_rates[0]:.6f}, {base_rates[1]:.6f}], dtype=np.float32)
JUMP_GAINS = np.array([{jump_gains[0]:.6f}, {jump_gains[1]:.6f}], dtype=np.float32)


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
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 1, 336), dtype=np.float32)
        self.filt_y = np.zeros((2,), dtype=np.float32)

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

        # Populate [x_t, dx_t, dev_t] in preallocated buffer
        self.stream_buf[0, 0, :112] = state
        self.stream_buf[0, 0, 112:224] = state - self.prev_x
        self.stream_buf[0, 0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)

        prediction, jump_prob, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {{
                "stream_features": self.stream_buf,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            }},
        )

        y_cal = prediction[0, 0]
        p_jmp = jump_prob[0, 0]
        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            g = np.clip(BASE_RATES + JUMP_GAINS * p_jmp, 0.05, 1.0)
            self.filt_y = (1.0 - g) * self.filt_y + g * y_cal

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
# 7. Main Training Loop
# ==============================================================================

def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_auxiliary",
    epochs: int = 4,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 4e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.15,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
    resume_from: Optional[str | Path] = None,
    start_epoch: Optional[int] = None,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Alfa Connectome: Edge-Aware Highway ResGRU + Jump-Gated Filter")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Stream Input Features: 336 ([x_t, dx_t, x_t - EMA(x_t)])")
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

    model = ResConnectomeAuxiliaryGRU(
        raw_input_dim=112,
        hidden_dim=128,
        head_dim=64,
        output_dim=2,
        dropout=dropout,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Highway ResConnectomeAuxiliaryGRU parameters: {n_params:,}")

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

    best_val_wp = -1.0
    global_step = 0
    start_epoch_num = 1

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {resume_path}")
        print(f"Loading resume checkpoint from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"], strict=False)
        elif isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
        elif isinstance(ckpt, dict) and any("weight" in k for k in ckpt.keys()):
            model.load_state_dict(ckpt, strict=False)

        if isinstance(ckpt, dict) and "best_val_wp" in ckpt:
            best_val_wp = float(ckpt["best_val_wp"])
        elif isinstance(ckpt, dict) and "cal_wp" in ckpt:
            best_val_wp = float(ckpt["cal_wp"])

        if start_epoch is not None:
            start_epoch_num = int(start_epoch)
        elif isinstance(ckpt, dict) and "epoch" in ckpt:
            start_epoch_num = int(ckpt["epoch"]) + 1
        print(f"Successfully resumed! Starting from epoch {start_epoch_num}/{epochs} (Best WP: {best_val_wp:.6f})")

    if start_epoch_num > 1:
        global_step = (start_epoch_num - 1) * batches_per_epoch * chunks_per_seq

    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda, last_epoch=global_step - 1)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=0.999)

    scored_mask_np = np.ones(SEQUENCE_LENGTH, dtype=bool)
    scored_mask_np[:WARMUP] = False
    need_mask = torch.from_numpy(scored_mask_np).to(device)

    for epoch in range(start_epoch_num, epochs + 1):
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

            feats_list, targs_list = [], []
            for pf, g in batch_pairs:
                f, t, _ = read_sequence(pf, g, with_scored=False)
                feats_list.append(f)
                targs_list.append(t)

            feats_b = torch.from_numpy(np.stack(feats_list)).to(device)
            targs_b = torch.from_numpy(np.stack(targs_list)).to(device)

            # Vectorized computation of [x, dx, x - ema] over full sequence before chunking
            stream_feats_b = compute_sequence_stream_features(feats_b)

            h0 = torch.zeros(1, B, 128, device=device)
            h1 = torch.zeros(1, B, 128, device=device)

            batch_tot_loss = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = stream_feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_chunk, p_logits, delta_chunk, next_h0, next_h1 = model.forward_from_stream_features(
                        x_chunk, h0, h1
                    )
                    tot_loss, _, _, _, _ = auxiliary_jump_delta_loss(
                        pred_chunk,
                        p_logits,
                        delta_chunk,
                        y_chunk,
                        m_chunk,
                        lambda_jump=lambda_jump,
                        lambda_delta=lambda_delta,
                        lambda_corr=lambda_corr,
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

                h0 = next_h0.detach()
                h1 = next_h1.detach()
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

        raw_wp, r0, r1, seq_preds_list, seq_probs_list, _, _ = evaluate_model_val(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )
        print(f"Raw EMA WP: {raw_wp:.6f} (t0: {r0:.6f}, t1: {r1:.6f})")

        alpha_opt, beta_opt, br_opt, jg_opt, cal_wp, cal_r0, cal_r1 = fit_calibration_and_filter(
            seq_preds_list, seq_probs_list, val_targs, val_masks
        )
        print(
            f"Calibrated + Jump-Filtered WP: {cal_wp:.6f} "
            f"(t0: {cal_r0:.6f} [alpha={alpha_opt[0]:.2f}, base_rate={br_opt[0]:.2f}], "
            f"t1: {cal_r1:.6f} [alpha={alpha_opt[1]:.2f}, base_rate={br_opt[1]:.2f}])"
        )

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            ckpt_payload = {
                "epoch": epoch,
                "model_state": val_model.state_dict(),
                "best_val_wp": best_val_wp,
                "cal_alpha": alpha_opt,
                "cal_beta": beta_opt,
                "base_rates": br_opt,
                "jump_gains": jg_opt,
                "global_step": global_step,
            }
            torch.save(ckpt_payload, art_dir / "resgru_auxiliary_best_checkpoint.pt")
            torch.save(ckpt_payload, art_dir / f"resgru_auxiliary_epoch{epoch}.pt")
            print(f"Saved checkpoint -> {art_dir / 'resgru_auxiliary_best_checkpoint.pt'}")
            export_submission_package(
                val_model.cpu(),
                alpha_opt,
                beta_opt,
                br_opt,
                jg_opt,
                output_zip_path=Path("submission_resgru_auxiliary.zip"),
                artifacts_dir=art_dir,
            )
            val_model.to(device)


def main():
    parser = argparse.ArgumentParser(description="Train Edge-Aware Highway ResConnectomeAuxiliaryGRU")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.05)
    parser.add_argument("--lambda-delta", type=float, default=0.05)
    parser.add_argument("--lambda-corr", type=float, default=0.15)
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
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume from")
    parser.add_argument("--start-epoch", type=int, default=None, help="Epoch to start from (defaults to ckpt['epoch'] + 1)")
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
        tau=args.tau,
        huber_delta=args.huber_delta,
        pos_weight_0=args.pos_weight_0,
        pos_weight_1=args.pos_weight_1,
        weighted_level=args.weighted_level,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
        resume_from=args.resume,
        start_epoch=args.start_epoch,
    )


if __name__ == "__main__":
    main()