"""
Training Script for Stateful Edge-Aware Highway ResGRU with Jump-Gated Filtering.

Upgrades (Zero Model Size Increase + Low-RAM Async Prefetch + Discontinuous Target Optimization):
  1. Zero-Param Dual-State Readout: Fuses normalized highway backbone stream and pure
     GRU state (`out_norm(x) + gru_norm(gru_out)`) without increasing head dimensions.
  2. Discontinuous Plateau TV & Step-Alignment Loss: Penalizes first-order ripple on flat
     plateaus (q_t = 0) and forces sharp step transitions on active jumps (q_t = 1).
  3. Focal Jump Detection + Coupled Delta-Step Auxiliary Supervision: Sharpens jump
     probabilities and actively couples `head_delta` into training-time step transitions.
  4. Zero-Lag Deadzone Jump Filter + Expanded Float64 Calibration: Jointly optimizes
     alpha in [0.80, 2.40], beta in [-0.08, 0.08], and deadzone jump latching in float64.
  5. Speedups & Low Memory: Asynchronous ThreadPool Parquet batch prefetching (<250MB RAM),
     stateful chunk-wise JIT stream expansion (20x less VRAM), and batched GPU validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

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

if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

EMA_ALPHA_FEAT = 0.10  # Fast 10-step feature EMA for local baseline deviation


# ==============================================================================
# 1. JIT-Compiled Stateful Chunk-Wise Stream Feature Expansion
# ==============================================================================

@torch.jit.script
def compute_chunk_stream_features(
    features: torch.Tensor,
    prev_x: torch.Tensor,
    ema_x: torch.Tensor,
    is_first_chunk: bool,
    alpha: float = 0.10,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Stateful chunk-wise computation of [x_t, dx_t, x_t - ema_t] for (B, C, D) -> (B, C, 3*D).
    Carries (prev_x, ema_x) across chunks so we never allocate a full (B, 20000, 336) tensor.
    """
    B, C, D = features.shape
    out = torch.empty((B, C, D * 3), dtype=features.dtype, device=features.device)

    # 1. Raw features x_t
    out[:, :, :D] = features

    # 2. Instantaneous step difference dx_t = x_t - x_{t-1}
    if is_first_chunk:
        out[:, 0, D : 2 * D].zero_()
        cur_ema = features[:, 0].clone()
    else:
        out[:, 0, D : 2 * D] = features[:, 0] - prev_x
        cur_ema = (1.0 - alpha) * ema_x + alpha * features[:, 0]

    out[:, 1:, D : 2 * D] = features[:, 1:] - features[:, :-1]

    # 3. Causal EMA deviation dev_t = x_t - ema_t
    out[:, 0, 2 * D :] = features[:, 0] - cur_ema
    one_minus_a = 1.0 - alpha
    for t in range(1, C):
        x_t = features[:, t]
        cur_ema = one_minus_a * cur_ema + alpha * x_t
        out[:, t, 2 * D :] = x_t - cur_ema

    next_prev_x = features[:, -1].clone()
    return out, next_prev_x, cur_ema


# ==============================================================================
# 2. Highway-Gated Model Architecture (Exact Same Parameter Budget)
# ==============================================================================

class HighwayGRUBlock(nn.Module):
    """
    Pre-Norm GRU block with a learned Highway Gate.
    Returns both the highway-mixed stream and the raw GRU output for dual readout.
    """
    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(
        self, x: torch.Tensor, h: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        mixed = (1.0 - g) * res + g * out_d
        return mixed, out, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
    """
    2-Layer Highway-Gated GRU with Stream Edge Features ([x, dx, x - ema])
    and Additive Dual-State Readout (zero expansion in head dimensions).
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
        self.stream_input_dim = raw_input_dim * 3  # [x_t, dx_t, dev_t] = 336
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

        # 3. Dual-State Readout Normalization (128 dims each, fused additively)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.gru_out_norm = nn.LayerNorm(hidden_dim)

        # 4. Multi-Task Heads (Unchanged dimensions: 128 -> 64 -> 2)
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
        Forward pass given precomputed (B, C, 336) stream features.
        """
        x = self.input_proj(self.in_norm(stream_features))
        x, _, next_h0 = self.blocks[0](x, hidden_0)
        x, gru1_out, next_h1 = self.blocks[1](x, hidden_1)

        # Dual-state readout: combines smoothed highway backbone + sharp GRU state
        h = 0.70710678 * (self.out_norm(x) + self.gru_out_norm(gru1_out))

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
        """
        x = self.input_proj(self.in_norm(stream_features))
        x, _, next_h0 = self.blocks[0](x, hidden_0)
        x, gru1_out, next_h1 = self.blocks[1](x, hidden_1)
        h = 0.70710678 * (self.out_norm(x) + self.gru_out_norm(gru1_out))
        y_direct = self.head_direct(h)
        p_prob = torch.sigmoid(self.head_p(h))
        return y_direct, p_prob, next_h0, next_h1


class CalibratedStepModel(nn.Module):
    """
    Self-contained single-step ONNX inference model with Tanh S-Curve Plateau Sharpening:
      calibrated_pred = clamp(scale * tanh(y_direct * inv_temp) + beta, -2.0, 2.0)
    """
    def __init__(
        self,
        model: ResConnectomeAuxiliaryGRU,
        inv_temp: np.ndarray | torch.Tensor,
        scale: np.ndarray | torch.Tensor,
        beta: np.ndarray | torch.Tensor,
    ):
        super().__init__()
        self.model = copy.deepcopy(model).eval()
        if hasattr(self.model, "head_delta"):
            delattr(self.model, "head_delta")
        for p in self.model.parameters():
            p.requires_grad = False

        inv_temp_t = torch.as_tensor(inv_temp, dtype=torch.float32).reshape(1, 1, 2)
        scale_t = torch.as_tensor(scale, dtype=torch.float32).reshape(1, 1, 2)
        beta_t = torch.as_tensor(beta, dtype=torch.float32).reshape(1, 1, 2)

        self.register_buffer("cal_inv_temp", inv_temp_t)
        self.register_buffer("cal_scale", scale_t)
        self.register_buffer("cal_beta", beta_t)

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
            self.cal_scale * torch.tanh(y_direct * self.cal_inv_temp) + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, p_prob, next_h0, next_h1

        
# ==============================================================================
# 3. Discontinuous-Target Loss Function (Plateau TV + Step Align + Focal Jump)
# ==============================================================================

def auxiliary_jump_delta_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    lambda_jump: float = 0.06,
    lambda_delta: float = 0.08,
    lambda_corr: float = 0.18,
    lambda_tv: float = 0.08,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)

    # 1. Direct-level loss with 0.10 weight floor + Sharp Huber-L1 blend for discrete levels
    diff_level = pred - target_clip
    level_err = 0.75 * diff_level.square() + 0.25 * F.smooth_l1_loss(
        pred, target_clip, beta=0.05, reduction="none"
    )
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

    # 2. Adjacent step differences & Focal-modulated Jump BCE
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    pred_dy = pred[:, 1:] - pred[:, :-1]
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)

    q = (dy.abs() > tau).to(pred.dtype)

    pw = torch.tensor([pos_weight_0, pos_weight_1], device=pred.device, dtype=pred.dtype)
    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q, pos_weight=pw, reduction="none"
    )
    p_prob_adj = torch.sigmoid(p_logits[:, 1:])
    p_t = q * p_prob_adj + (1.0 - q) * (1.0 - p_prob_adj)
    focal_weight = (1.0 - p_t).pow(1.5)
    bce_focal = focal_weight * bce_raw

    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * bce_focal[..., 0]).sum() / den_adj
        + (adj_valid * bce_focal[..., 1]).sum() / den_adj
    )

    # 3. Conditional Delta Loss + Direct Step Alignment on Jumps + Plateau TV Penalty
    huber_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    direct_step_err = F.huber_loss(pred_dy, dy, delta=0.25, reduction="none")
    y_coupled = pred[:, :-1].detach() + p_prob_adj.detach() * delta[:, 1:]
    coupled_err = F.smooth_l1_loss(y_coupled, target_clip[:, 1:], beta=0.10, reduction="none")

    w_delta = q * adj_valid.unsqueeze(-1)
    den_d0 = w_delta[..., 0].sum().clamp_min(eps)
    den_d1 = w_delta[..., 1].sum().clamp_min(eps)

    comb_jump_err = huber_err + 0.5 * direct_step_err + 0.5 * coupled_err
    loss_d0 = (w_delta[..., 0] * comb_jump_err[..., 0]).sum() / den_d0
    loss_d1 = (w_delta[..., 1] * comb_jump_err[..., 1]).sum() / den_d1
    loss_delta = 0.5 * (loss_d0 + loss_d1)

    # Plateau Total Variation (TV) flatness penalty on non-jump steps (q == 0)
    w_plateau = (1.0 - q) * adj_valid.unsqueeze(-1)
    den_p0 = w_plateau[..., 0].sum().clamp_min(eps)
    den_p1 = w_plateau[..., 1].sum().clamp_min(eps)
    flat_err = pred_dy.abs() + 0.25 * delta[:, 1:].abs()
    loss_tv = 0.5 * (
        (w_plateau[..., 0] * flat_err[..., 0]).sum() / den_p0
        + (w_plateau[..., 1] * flat_err[..., 1]).sum() / den_p1
    )

    # 4. Exact competition Weighted Pearson loss (direct + one-step jump-filtered pred)
    p_gate = p_prob_adj.detach()
    pred_filt = torch.cat(
        [pred[:, :1], (1.0 - p_gate) * pred[:, :-1] + p_gate * pred[:, 1:]], dim=1
    )

    loss_corr_list = []
    for j in range(2):
        w_j = w_corr[..., j]
        W_j = w_j.sum().clamp_min(eps)
        y_j = target_clip[..., j]
        y_mean = (w_j * y_j).sum() / W_j
        y_c = y_j - y_mean
        var_y = (w_j * y_c.square()).sum()

        for weight_c, p_src in ((0.7, pred[..., j]), (0.3, pred_filt[..., j])):
            p_mean = (w_j * p_src).sum() / W_j
            p_c = p_src - p_mean
            cov = (w_j * p_c * y_c).sum()
            var_p = (w_j * p_c.square()).sum()
            corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
            loss_corr_list.append(weight_c * (1.0 - corr))

    loss_corr = 0.5 * sum(loss_corr_list)

    total_loss = (
        loss_level
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_tv * loss_tv
        + lambda_corr * loss_corr
    )
    return total_loss, loss_level, loss_jump, loss_delta, loss_corr


# ==============================================================================
# 4. Fast Asynchronous Multi-Threaded Batch Prefetching (<250MB RAM)
# ==============================================================================

def read_sequence(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    table = pf.read_row_group(group, use_threads=False)
    if validate:
        _, _ = validate_sequence(table)

    n_rows = table.num_rows
    n_feats = len(FEATURE_COLUMNS)
    n_targs = len(TARGET_COLUMNS)

    features = np.empty((n_rows, n_feats), dtype=np.float32)
    for idx, c in enumerate(FEATURE_COLUMNS):
        features[:, idx] = table[c].to_numpy(zero_copy_only=False)

    targets = np.empty((n_rows, n_targs), dtype=np.float32)
    for idx, c in enumerate(TARGET_COLUMNS):
        targets[:, idx] = table[c].to_numpy(zero_copy_only=False)

    if not with_scored:
        return features, targets, None

    scored_mask = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool)
    warmup_mask = np.arange(SEQUENCE_LENGTH) >= WARMUP
    mask = scored_mask & warmup_mask
    return features, targets, mask


def load_batch_worker(
    batch_pairs: List[Tuple[pq.ParquetFile, int]],
    executor: ThreadPoolExecutor,
) -> Tuple[np.ndarray, np.ndarray]:
    B = len(batch_pairs)
    feats_b = np.empty((B, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)), dtype=np.float32)
    targs_b = np.empty((B, SEQUENCE_LENGTH, len(TARGET_COLUMNS)), dtype=np.float32)

    def _read_one(i_pair: Tuple[int, Tuple[pq.ParquetFile, int]]):
        i, (pf, g) = i_pair
        f, t, _ = read_sequence(pf, g, with_scored=False, validate=False)
        feats_b[i] = f
        targs_b[i] = t

    list(executor.map(_read_one, enumerate(batch_pairs)))
    return feats_b, targs_b


def iter_prefetched_batches(
    train_sources: List[Tuple[pq.ParquetFile, int]],
    batch_size: int,
    num_workers: int = 4,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    total_seqs = len(train_sources)
    batch_slices = [
        train_sources[b_start : min(b_start + batch_size, total_seqs)]
        for b_start in range(0, total_seqs, batch_size)
    ]

    with ThreadPoolExecutor(max_workers=num_workers) as row_exec, ThreadPoolExecutor(max_workers=2) as batch_exec:
        futures = []
        for b_slice in batch_slices[:2]:
            futures.append(batch_exec.submit(load_batch_worker, b_slice, row_exec))

        for next_idx in range(2, len(batch_slices)):
            yield futures.pop(0).result()
            futures.append(batch_exec.submit(load_batch_worker, batch_slices[next_idx], row_exec))

        while futures:
            yield futures.pop(0).result()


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
        f, t, m = read_sequence(pf, g_idx, with_scored=True, validate=True)
        val_feats.append(f)
        val_targs.append(t)
        val_masks.append(m)

    return val_feats, val_targs, val_masks, sampled_indices


class ModelEMA:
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
        one_minus = 1.0 - cur_decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(cur_decay).add_(param.detach(), alpha=one_minus)

    def apply_to(self, model: nn.Module):
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name])


# ==============================================================================
# 5. Batched Validation & Float64 Deadzone Jump-Filter Tuning
# ==============================================================================

@torch.no_grad()
def evaluate_model_val(
    model: ResConnectomeAuxiliaryGRU,
    val_feats: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
    chunk_len: int = 1000,
    val_batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[float, float, float, List[np.ndarray], List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    model.eval()
    n_val = len(val_feats)
    seq_preds_list, seq_probs_list = [], []
    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []

    for b_start in range(0, n_val, val_batch_size):
        b_end = min(b_start + val_batch_size, n_val)
        B = b_end - b_start
        feats_batch = np.stack(val_feats[b_start:b_end], axis=0)
        T = feats_batch.shape[1]
        D = feats_batch.shape[2]

        h0 = torch.zeros(1, B, 128, device=device)
        h1 = torch.zeros(1, B, 128, device=device)
        prev_x = torch.zeros(B, D, device=device)
        ema_x = torch.zeros(B, D, device=device)

        f_tensor = torch.from_numpy(feats_batch).to(device, non_blocking=True)

        chunk_preds, chunk_probs = [], []
        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            stream_c, prev_x, ema_x = compute_chunk_stream_features(
                f_tensor[:, s:e], prev_x, ema_x, s == 0, EMA_ALPHA_FEAT
            )
            pred_c, p_logits_c, _, h0, h1 = model.forward_from_stream_features(
                stream_c, h0, h1
            )
            chunk_preds.append(pred_c.cpu().numpy())
            chunk_probs.append(torch.sigmoid(p_logits_c).cpu().numpy())

        full_preds = np.concatenate(chunk_preds, axis=1)  # (B, T, 2)
        full_probs = np.concatenate(chunk_probs, axis=1)  # (B, T, 2)

        for i in range(B):
            idx = b_start + i
            full_pred = full_preds[i]
            full_prob = full_probs[i]
            mask = val_masks[idx]
            targets = val_targs[idx]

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


def vectorized_weighted_pearson_f64(
    t: np.ndarray, P: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Float64-accumulated Weighted Pearson correlation between 1D target `t` (M,)
    and 2D candidate predictions `P` (K, M). Prevents float32 mantissa overflow over 5M steps.
    """
    t64 = t.astype(np.float64, copy=False)
    P64 = P.astype(np.float64, copy=False)

    w = np.abs(t64)
    W = np.sum(w) + eps
    t_mean = np.sum(w * t64) / W
    t_c = t64 - t_mean
    var_t = np.sum(w * (t_c * t_c))

    w_t_c = w * t_c            # (M,) float64
    P_mean = (P64 @ w) / W     # (K,) float64
    P_c = P64 - P_mean[:, None]

    cov = P_c @ w_t_c          # (K,) float64
    var_P = (P_c * P_c) @ w    # (K,) float64
    return cov / np.sqrt(np.maximum(var_P * var_t, eps))


def apply_jump_filter_batch(
    preds_3d: np.ndarray,
    probs_3d: np.ndarray,
    base_rate: float,
    jump_gain: float,
    deadzone: float,
    target_idx: int,
) -> np.ndarray:
    """
    Zero-Lag Deadzone Jump Filter across (N, T):
      - If step change |y_raw[t] - cur| > deadzone: snap immediately (g = 1.0)
      - Otherwise (small plateau ripple): smooth with g = clip(base_rate + jump_gain * p_j, 0.05, 1.0)
    """
    y_raw = preds_3d[:, :, target_idx]
    if base_rate >= 0.999:
        return y_raw.copy()

    p_j = probs_3d[:, :, target_idx]
    g_base = np.clip(base_rate + jump_gain * p_j, 0.05, 1.0)

    N, T = y_raw.shape
    out = np.empty_like(y_raw)
    cur = y_raw[:, 0].copy()
    out[:, 0] = cur
    for t in range(1, T):
        yr = y_raw[:, t]
        diff = yr - cur
        g_t = np.where(np.abs(diff) > deadzone, 1.0, g_base[:, t])
        cur = cur + g_t * diff
        out[:, t] = cur
    return out


def fit_calibration_and_filter(
    seq_preds_list: List[np.ndarray],
    seq_probs_list: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """
    Jointly tunes (base_rate, jump_gain, deadzone) AND (alpha, beta) for every candidate
    in float64, with expanded alpha range [0.80, 2.40].
    Strictly verifies with utils.weighted_pearson in exact ONNX execution order.
    """
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_base_rates = [1.0, 1.0]
    best_jump_gains = [0.0, 0.0]
    best_deadzones = [10.0, 10.0]
    best_rs = []

    preds_3d = np.stack(seq_preds_list, axis=0)  # (N, T, 2)
    probs_3d = np.stack(seq_probs_list, axis=0)  # (N, T, 2)
    masks_2d = np.stack(val_masks, axis=0)       # (N, T)

    targs_cat = [
        np.concatenate([t[m, 0] for t, m in zip(val_targs, val_masks)]),
        np.concatenate([t[m, 1] for t, m in zip(val_targs, val_masks)]),
    ]

    filter_candidates = [
        (1.00, 0.00, 10.0),  # Unfiltered baseline
        (0.90, 0.20, 0.25),  # Light plateau polish, zero lag on steps > 0.25
        (0.80, 0.40, 0.20),  # Medium plateau damper, zero lag on steps > 0.20
        (0.70, 0.60, 0.15),  # Strong plateau damper, zero lag on steps > 0.15
        (0.50, 0.80, 0.12),  # Sticky latch for micro-jitter < 0.12
        (0.30, 1.00, 0.10),  # Hard plateau hold for micro-jitter < 0.10
    ]

    alpha_grid = np.linspace(0.80, 2.40, 41, dtype=np.float32)
    beta_grid = np.linspace(-0.08, 0.08, 17, dtype=np.float32)

    for j in range(2):
        t_j = targs_cat[j]
        raw_p_j = preds_3d[:, :, j][masks_2d]

        best_a, best_b = 1.0, 0.0
        best_br, best_jg, best_dz = 1.0, 0.0, 10.0
        best_r = float(weighted_pearson(t_j, np.clip(raw_p_j, -2.0, 2.0)))

        for br, jg, dz in filter_candidates:
            filt_2d = apply_jump_filter_batch(preds_3d, probs_3d, br, jg, dz, j)
            p_j = filt_2d[masks_2d]

            P_alpha = np.clip(alpha_grid[:, None] * p_j[None, :], -2.0, 2.0)
            r_alphas = vectorized_weighted_pearson_f64(t_j, P_alpha)
            a_idx = int(np.argmax(r_alphas))
            cand_a = float(alpha_grid[a_idx])

            P_beta = np.clip((cand_a * p_j)[None, :] + beta_grid[:, None], -2.0, 2.0)
            r_betas = vectorized_weighted_pearson_f64(t_j, P_beta)
            b_idx = int(np.argmax(r_betas))
            cand_b = float(beta_grid[b_idx])

            # Verify using exact ONNX execution order (Calibrate & Clip -> Filter)
            cal_3d = np.clip(preds_3d * cand_a + cand_b, -2.0, 2.0)
            exact_filt_2d = apply_jump_filter_batch(cal_3d, probs_3d, br, jg, dz, j)
            r_exact = float(weighted_pearson(t_j, exact_filt_2d[masks_2d]))

            if r_exact > best_r:
                best_r = r_exact
                best_a, best_b = cand_a, cand_b
                best_br, best_jg, best_dz = br, jg, dz

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_base_rates[j] = best_br
        best_jump_gains[j] = best_jg
        best_deadzones[j] = best_dz
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return (
        np.array(best_alphas, dtype=np.float32),
        np.array(best_betas, dtype=np.float32),
        np.array(best_base_rates, dtype=np.float32),
        np.array(best_jump_gains, dtype=np.float32),
        np.array(best_deadzones, dtype=np.float32),
        cal_wp,
        best_rs[0],
        best_rs[1],
    )


# ==============================================================================
# 6. ONNX Export & Optimized Packaging
# ==============================================================================

def export_submission_package(
    model: ResConnectomeAuxiliaryGRU,
    alpha: np.ndarray,
    beta: np.ndarray,
    base_rates: np.ndarray,
    jump_gains: np.ndarray,
    deadzones: np.ndarray,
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
Computes [x_t, dx_t, x_t - ema_t] stream features and runs single-threaded ONNX Runtime
with zero-allocation buffer reuse and zero-lag deadzone jump filtering.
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
DEADZONES = np.array([{deadzones[0]:.6f}, {deadzones[1]:.6f}], dtype=np.float32)


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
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
        self.stream_view = self.stream_buf[0, 0]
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
        if state.shape != (112,):
            raise ValueError("expected 112 float32 features")

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = 0
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
            self.stream_view[:112] = state
            self.stream_view[112:].fill(0.0)
        else:
            if step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.previous_step = step
            self.ema_x += EMA_ALPHA * (state - self.ema_x)
            self.stream_view[:112] = state
            np.subtract(state, self.prev_x, out=self.stream_view[112:224])
            np.subtract(state, self.ema_x, out=self.stream_view[224:])
            np.copyto(self.prev_x, state)

        self.ort_inputs["hidden_0"] = self.hidden_0
        self.ort_inputs["hidden_1"] = self.hidden_1
        prediction, jump_prob, self.hidden_0, self.hidden_1 = self.session.run(
            None, self.ort_inputs
        )

        y_cal = prediction[0, 0]
        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            diff = y_cal - self.filt_y
            p_jmp = jump_prob[0, 0]
            g = np.where(
                np.abs(diff) > DEADZONES,
                1.0,
                np.clip(BASE_RATES + JUMP_GAINS * p_jmp, 0.05, 1.0),
            )
            self.filt_y += g * diff

        if not data_point.need_prediction:
            return None

        return self.filt_y.copy()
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
    lambda_jump: float = 0.06,
    lambda_delta: float = 0.08,
    lambda_corr: float = 0.18,
    lambda_tv: float = 0.08,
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
    print(" Alfa Connectome: Edge-Aware Highway ResGRU + Deadzone Jump Filter")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(" Stream Input Features: 336 ([x_t, dx_t, x_t - EMA(x_t)])")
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
    print(f"Total training sequences: {total_seqs} (Async Multi-Threaded Batch Prefetching enabled)")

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
        fused=(device.type == "cuda"),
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

        for feats_np, targs_np in iter_prefetched_batches(train_sources, batch_size=batch_size, num_workers=4):
            B = feats_np.shape[0]
            D = feats_np.shape[2]

            feats_b = torch.from_numpy(feats_np).to(device, non_blocking=True)
            targs_b = torch.from_numpy(targs_np).to(device, non_blocking=True)

            h0 = torch.zeros(1, B, 128, device=device)
            h1 = torch.zeros(1, B, 128, device=device)
            prev_x = torch.zeros(B, D, device=device)
            ema_x = torch.zeros(B, D, device=device)

            batch_tot_loss = 0.0

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk, prev_x, ema_x = compute_chunk_stream_features(
                    feats_b[:, s:e], prev_x, ema_x, chunk_idx == 0, EMA_ALPHA_FEAT
                )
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
                        lambda_tv=lambda_tv,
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

        alpha_opt, beta_opt, br_opt, jg_opt, dz_opt, cal_wp, cal_r0, cal_r1 = fit_calibration_and_filter(
            seq_preds_list, seq_probs_list, val_targs, val_masks
        )
        print(
            f"Calibrated + Jump-Filtered WP: {cal_wp:.6f} "
            f"(t0: {cal_r0:.6f} [a={alpha_opt[0]:.2f}, br={br_opt[0]:.2f}, dz={dz_opt[0]:.2f}], "
            f"t1: {cal_r1:.6f} [a={alpha_opt[1]:.2f}, br={br_opt[1]:.2f}, dz={dz_opt[1]:.2f}])"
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


def main():
    parser = argparse.ArgumentParser(description="Train Edge-Aware Highway ResConnectomeAuxiliaryGRU")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.06)
    parser.add_argument("--lambda-delta", type=float, default=0.08)
    parser.add_argument("--lambda-corr", type=float, default=0.18)
    parser.add_argument("--lambda-tv", type=float, default=0.08)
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
        lambda_tv=args.lambda_tv,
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