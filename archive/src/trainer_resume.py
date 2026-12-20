"""
Optimized Training Script for Stateful Edge-Aware Highway ResGRU with Jump-Gated Filtering.
Supports full PyTorch checkpoint saving/resuming (--resume) and weight recovery from exported ONNX (--init-from-onnx).
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import copy
import math
import os
import random
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnx
from onnx import numpy_helper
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

EMA_ALPHA_FEAT = 0.10  # Fast 10-step feature EMA for local baseline deviation


# ==============================================================================
# 1. JIT-Compiled & Vectorized Stream Feature Expansion
# ==============================================================================

@torch.jit.script
def _ema_loop_jit(features: torch.Tensor, alpha: float) -> torch.Tensor:
    """
    TorchScript-compiled EMA loop to eliminate Python interpreter overhead
    while preserving exact recurrent float32 semantics.
    """
    B, T, D = features.shape
    ema = torch.empty_like(features)
    cur = features[:, 0]
    ema[:, 0] = cur
    one_minus_a = 1.0 - alpha
    for t in range(1, T):
        cur = one_minus_a * cur + alpha * features[:, t]
        ema[:, t] = cur
    return ema


def compute_sequence_stream_features(
    features: torch.Tensor, alpha: float = EMA_ALPHA_FEAT
) -> torch.Tensor:
    """
    Fast computation of [x_t, dx_t, x_t - ema_t] across sequences (B, T, D) -> (B, T, 3*D).
    """
    dx = torch.zeros_like(features)
    dx[:, 1:] = features[:, 1:] - features[:, :-1]
    ema = _ema_loop_jit(features, alpha)
    dev = features - ema
    return torch.cat([features, dx, dev], dim=-1)


# ==============================================================================
# 2. Highway-Gated Model Architecture
# ==============================================================================

class HighwayGRUBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        mixed = torch.lerp(res, out_d, g)  # Fused (1.0 - g) * res + g * out_d
        return mixed, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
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
        self.stream_input_dim = raw_input_dim * 3
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout

        self.in_norm = nn.LayerNorm(self.stream_input_dim)
        self.input_proj = nn.Linear(self.stream_input_dim, hidden_dim)

        self.blocks = nn.ModuleList([
            HighwayGRUBlock(hidden_dim, dropout=dropout),
            HighwayGRUBlock(hidden_dim, dropout=dropout),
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
        x = self.input_proj(self.in_norm(stream_features))
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)
        y_direct = self.head_direct(h)
        p_prob = torch.sigmoid(self.head_p(h))
        return y_direct, p_prob, next_h0, next_h1


class CalibratedStepModel(nn.Module):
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
# 2b. Checkpoint & ONNX Weight Recovery Utilities
# ==============================================================================

def load_weights_from_onnx(model: ResConnectomeAuxiliaryGRU, onnx_path: str | Path) -> None:
    """
    Recovers trained weights from an exported CalibratedStepModel ONNX file back into
    ResConnectomeAuxiliaryGRU (handles both named parameters and constant-folded GRU/Linear ops).
    Note: `head_delta` is training-only and not present in `model.onnx`, so it remains initialized.
    """
    onnx_model = onnx.load(str(onnx_path))
    init_map: Dict[str, np.ndarray] = {
        init.name: numpy_helper.to_array(init) for init in onnx_model.graph.initializer
    }
    sd = model.state_dict()
    loaded_keys = set()

    # 1. Direct name match (strips 'model.' prefix from CalibratedStepModel)
    for k, v in sd.items():
        for cand in (f"model.{k}", k):
            if cand in init_map and init_map[cand].shape == tuple(v.shape):
                sd[k].copy_(torch.from_numpy(init_map[cand].copy()))
                loaded_keys.add(k)
                break

    # 2. Graph node traversal for constant-folded Linear (Gemm/MatMul) and GRU nodes
    gru_nodes = [n for n in onnx_model.graph.node if n.op_type == "GRU"]
    for idx, gru_node in enumerate(gru_nodes):
        if idx >= len(model.blocks):
            break
        # ONNX GRU inputs: [X, W, R, B, sequence_lens, initial_h]
        # Note: ONNX GRU gates are ordered [z, r, h], whereas PyTorch GRU is [r, z, n]!
        w_name, r_name, b_name = gru_node.input[1], gru_node.input[2], gru_node.input[3]
        if w_name in init_map and r_name in init_map and b_name in init_map:
            W_onnx = init_map[w_name][0]  # (3*H, H) in [z, r, h]
            R_onnx = init_map[r_name][0]  # (3*H, H) in [z, r, h]
            B_onnx = init_map[b_name][0]  # (6*H,)   in [Wz, Wr, Wh, Rz, Rr, Rh]
            H = model.hidden_dim

            def _zrh_to_rzn(arr: np.ndarray) -> np.ndarray:
                z, r, h = arr[:H], arr[H:2*H], arr[2*H:3*H]
                return np.concatenate([r, z, h], axis=0)

            w_ih = _zrh_to_rzn(W_onnx)
            w_hh = _zrh_to_rzn(R_onnx)
            b_ih = _zrh_to_rzn(B_onnx[:3*H])
            b_hh = _zrh_to_rzn(B_onnx[3*H:6*H])

            prefix = f"blocks.{idx}.gru"
            sd[f"{prefix}.weight_ih_l0"].copy_(torch.from_numpy(w_ih.copy()))
            sd[f"{prefix}.weight_hh_l0"].copy_(torch.from_numpy(w_hh.copy()))
            sd[f"{prefix}.bias_ih_l0"].copy_(torch.from_numpy(b_ih.copy()))
            sd[f"{prefix}.bias_hh_l0"].copy_(torch.from_numpy(b_hh.copy()))
            loaded_keys.update([
                f"{prefix}.weight_ih_l0",
                f"{prefix}.weight_hh_l0",
                f"{prefix}.bias_ih_l0",
                f"{prefix}.bias_hh_l0",
            ])

    # 3. Match remaining Linear weights folded as transposed MatMul initializers
    unused_inits = [
        (name, arr) for name, arr in init_map.items()
        if not name.startswith("model.")
    ]
    for k, v in sd.items():
        if k in loaded_keys or k.startswith("head_delta"):
            continue
        shape = tuple(v.shape)
        # Check if an initializer matches transposed 2D weight (e.g. onnx::MatMul_*)
        if len(shape) == 2:
            t_shape = (shape[1], shape[0])
            for name, arr in list(unused_inits):
                if arr.shape == t_shape:
                    sd[k].copy_(torch.from_numpy(arr.T.copy()))
                    loaded_keys.add(k)
                    unused_inits.remove((name, arr))
                    break

    model.load_state_dict(sd)
    print(f"[ONNX Init] Successfully recovered {len(loaded_keys)}/{len(sd)} parameter tensors from {onnx_path}")


# ==============================================================================
# 3. Vectorized Loss Function
# ==============================================================================

def auxiliary_jump_delta_loss(
    pred: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pos_weight_tensor: torch.Tensor,
    lambda_jump: float = 0.05,
    lambda_delta: float = 0.05,
    lambda_corr: float = 0.15,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    weighted_level: bool = True,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    target_clip = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).to(pred.dtype)

    # 1. Direct-level loss (vectorized over both targets simultaneously)
    level_err = (pred - target_clip).square()
    w_corr = target_clip.abs() * m
    w_mse = (target_clip.abs() + 0.10) * m
    if weighted_level:
        w_sum = w_mse.sum(dim=(0, 1)).clamp_min(eps)
        loss_level = ((w_mse * level_err).sum(dim=(0, 1)) / w_sum).mean()
    else:
        den_m = m.sum().clamp_min(eps)
        loss_level = ((m * level_err).sum(dim=(0, 1)) / den_m).mean()

    # 2. Adjacent step differences
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred.dtype)
    q = (dy.abs() > tau).to(pred.dtype)

    bce_raw = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], q, pos_weight=pos_weight_tensor.to(pred.dtype), reduction="none"
    )
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = ((adj_valid.unsqueeze(-1) * bce_raw).sum(dim=(0, 1)) / den_adj).mean()

    # 3. Conditional delta loss (avoid GPU-CPU sync from `if den_d0 > 0`)
    huber_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    w_delta = q * adj_valid.unsqueeze(-1)
    den_d = w_delta.sum(dim=(0, 1))
    loss_d = torch.where(
        den_d > 0,
        (w_delta * huber_err).sum(dim=(0, 1)) / den_d.clamp_min(eps),
        torch.zeros_like(den_d),
    )
    loss_delta = loss_d.mean()

    # 4. Vectorized Weighted Pearson loss over both targets at once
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

    total_loss = (
        loss_level
        + lambda_jump * loss_jump
        + lambda_delta * loss_delta
        + lambda_corr * loss_corr
    )
    return total_loss, loss_level, loss_jump, loss_delta, loss_corr


# ==============================================================================
# 4. Fast Parallel Dataset Loading & GPU-Resident ModelEMA
# ==============================================================================

_ALL_READ_COLS = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS)


def read_sequence_fast(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
    validate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    cols = _ALL_READ_COLS + (["is_scored"] if with_scored and not validate else [])
    table = pf.read_row_group(group, columns=None if validate else cols, use_threads=True)
    if validate:
        _, _ = validate_sequence(table)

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


def load_cached_validation(
    valid_parquet_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray], List[int]]:
    pf = pq.ParquetFile(str(valid_parquet_path))
    num_groups = pf.num_row_groups
    rng = random.Random(seed)
    sampled_indices = sorted(rng.sample(range(num_groups), min(n_seqs, num_groups)))

    def _load_one(g_idx: int):
        return read_sequence_fast(pf, g_idx, with_scored=True, validate=True)

    with ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        results = list(ex.map(_load_one, sampled_indices))

    val_feats = [r[0] for r in results]
    val_targs = [r[1] for r in results]
    val_masks = [r[2] for r in results]
    return val_feats, val_targs, val_masks, sampled_indices


class ModelEMA:
    """
    GPU-resident ModelEMA using fused multi-tensor `_foreach_lerp_` to avoid
    per-chunk GPU->CPU synchronization. Supports state_dict saving and loading.
    """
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

    @torch.no_grad()
    def copy_from(self, model: nn.Module):
        src_params = [p for p in model.parameters() if p.requires_grad]
        for s_p, src_p in zip(self.shadow, src_params):
            s_p.copy_(src_p.detach().to(s_p.device))

    def state_dict(self) -> Dict[str, object]:
        return {
            "decay": self.decay,
            "shadow": [s.detach().cpu() for s in self.shadow],
        }

    def load_state_dict(self, state_dict: Dict[str, object]) -> None:
        self.decay = float(state_dict.get("decay", self.decay))
        saved_shadow = state_dict["shadow"]
        for s_p, saved_p in zip(self.shadow, saved_shadow):
            s_p.copy_(saved_p.to(s_p.device))


# ==============================================================================
# 5. Batched Validation & Vectorized Jump-Gated Filter Tuning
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
    seq_preds_list: List[np.ndarray] = []
    seq_probs_list: List[np.ndarray] = []

    for b_start in range(0, n_val, val_batch_size):
        b_end = min(b_start + val_batch_size, n_val)
        B = b_end - b_start

        feats_batch = np.stack(val_feats[b_start:b_end])  # (B, T, D)
        T = feats_batch.shape[1]

        h0 = torch.zeros(1, B, 128, device=device)
        h1 = torch.zeros(1, B, 128, device=device)

        f_tensor = torch.from_numpy(feats_batch).to(device, non_blocking=True)
        stream_f = compute_sequence_stream_features(f_tensor)

        batch_preds, batch_probs = [], []
        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            pred_chunk, p_logits_chunk, _, h0, h1 = model.forward_from_stream_features(
                stream_f[:, s:e], h0, h1
            )
            batch_preds.append(pred_chunk.cpu().numpy())
            batch_probs.append(torch.sigmoid(p_logits_chunk).cpu().numpy())

        full_preds = np.concatenate(batch_preds, axis=1)  # (B, T, 2)
        full_probs = np.concatenate(batch_probs, axis=1)  # (B, T, 2)

        for i in range(B):
            seq_preds_list.append(full_preds[i])
            seq_probs_list.append(full_probs[i])

    all_preds_0, all_targs_0 = [], []
    all_preds_1, all_targs_1 = [], []
    for full_pred, targets, mask in zip(seq_preds_list, val_targs, val_masks):
        if mask.any():
            all_preds_0.append(full_pred[mask, 0])
            all_targs_0.append(targets[mask, 0])
            all_preds_1.append(full_pred[mask, 1])
            all_targs_1.append(targets[mask, 1])

    p0 = np.concatenate(all_preds_0)
    t0 = np.concatenate(all_targs_0)
    p1 = np.concatenate(all_preds_1)
    t1 = np.concatenate(all_targs_1)

    r0 = weighted_pearson(t0, p0)
    r1 = weighted_pearson(t1, p1)
    wp = 0.5 * (r0 + r1)
    return wp, r0, r1, seq_preds_list, seq_probs_list, val_targs, val_masks


def apply_jump_filter_batch(
    preds_all: np.ndarray,
    probs_all: np.ndarray,
    base_rate: float,
    jump_gain: float,
    target_idx: int,
) -> np.ndarray:
    if base_rate >= 0.999:
        return preds_all[:, :, target_idx]

    y_raw = preds_all[:, :, target_idx]  # (N, T)
    p_j = probs_all[:, :, target_idx]    # (N, T)
    g = np.clip(base_rate + jump_gain * p_j, 0.05, 1.0)

    out = np.empty_like(y_raw)
    cur = y_raw[:, 0].copy()
    out[:, 0] = cur
    T = y_raw.shape[1]
    for t in range(1, T):
        gt = g[:, t]
        cur = (1.0 - gt) * cur + gt * y_raw[:, t]
        out[:, t] = cur
    return out


def _batch_weighted_pearson(t: np.ndarray, P: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    w = np.abs(t)
    W = np.maximum(w.sum(), eps)
    t_mean = (w * t).sum() / W
    t_c = t - t_mean
    var_t = (w * (t_c ** 2)).sum()

    p_mean = (P * w[None, :]).sum(axis=1, keepdims=True) / W
    P_c = P - p_mean
    cov = (P_c * (w * t_c)[None, :]).sum(axis=1)
    var_p = ((P_c ** 2) * w[None, :]).sum(axis=1)

    denom = np.sqrt(var_p * var_t)
    return np.where(denom > eps, cov / denom, 0.0)


def fit_calibration_and_filter(
    seq_preds_list: List[np.ndarray],
    seq_probs_list: List[np.ndarray],
    val_targs: List[np.ndarray],
    val_masks: List[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_base_rates = [1.0, 1.0]
    best_jump_gains = [0.0, 0.0]
    best_rs = []

    preds_all = np.stack(seq_preds_list)  # (N, T, 2)
    probs_all = np.stack(seq_probs_list)  # (N, T, 2)
    masks_all = np.stack(val_masks)       # (N, T)

    targs_cat = [
        np.concatenate([t[m, 0] for t, m in zip(val_targs, val_masks)]),
        np.concatenate([t[m, 1] for t, m in zip(val_targs, val_masks)]),
    ]

    filter_candidates = [
        (1.00, 0.00),
        (0.75, 0.25),
        (0.60, 0.40),
        (0.45, 0.55),
        (0.30, 0.70),
    ]

    a_cands = np.linspace(0.75, 1.65, 37, dtype=np.float32)
    b_cands = np.linspace(-0.15, 0.15, 31, dtype=np.float32)

    for j in range(2):
        t_j = targs_cat[j]
        best_r = -1.0
        best_a, best_b = 1.0, 0.0
        best_br, best_jg = 1.0, 0.0

        for br, jg in filter_candidates:
            filt_2d = apply_jump_filter_batch(preds_all, probs_all, br, jg, j)
            p_j = filt_2d[masks_all]

            cur_a, cur_b = 1.0, 0.0
            cur_r = float(weighted_pearson(t_j, np.clip(p_j, -2.0, 2.0)))

            # Vectorized alpha search
            P_a = np.clip(a_cands[:, None] * p_j[None, :] + cur_b, -2.0, 2.0)
            r_a = _batch_weighted_pearson(t_j, P_a)
            max_idx_a = int(np.argmax(r_a))
            if r_a[max_idx_a] > cur_r:
                cur_r = float(r_a[max_idx_a])
                cur_a = float(a_cands[max_idx_a])

            # Vectorized beta search
            scaled_p = p_j * cur_a
            P_b = np.clip(scaled_p[None, :] + b_cands[:, None], -2.0, 2.0)
            r_b = _batch_weighted_pearson(t_j, P_b)
            max_idx_b = int(np.argmax(r_b))
            if r_b[max_idx_b] > cur_r:
                cur_r = float(r_b[max_idx_b])
                cur_b = float(b_cands[max_idx_b])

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

    step_model = CalibratedStepModel(model, alpha, beta).cpu().eval()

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
# 7. Main Training Loop with Asynchronous Prefetching & Checkpointing
# ==============================================================================

def _load_batch_sequences(
    batch_pairs: List[Tuple[pq.ParquetFile, int]],
    pin_memory: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    feats_list, targs_list = [], []
    for pf, g in batch_pairs:
        f, t, _ = read_sequence_fast(pf, g, with_scored=False, validate=False)
        feats_list.append(f)
        targs_list.append(t)
    feats_b = torch.from_numpy(np.stack(feats_list))
    targs_b = torch.from_numpy(np.stack(targs_list))
    if pin_memory:
        try:
            feats_b = feats_b.pin_memory()
            targs_b = targs_b.pin_memory()
        except RuntimeError:
            pass  # Gracefully fall back to pageable memory if driver pinned pool is full
    return feats_b, targs_b

def save_training_checkpoint(
    path: Path,
    epoch: int,
    global_step: int,
    best_val_wp: float,
    model: nn.Module,
    ema: ModelEMA,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
) -> None:
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "best_val_wp": best_val_wp,
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }
    tmp_path = path.with_suffix(".tmp")
    torch.save(ckpt, tmp_path)
    tmp_path.replace(path)


def train_auxiliary_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_auxiliary",
    epochs: int = 4,
    start_epoch: int = 1,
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
    resume_path: Optional[str | Path] = None,
    init_from_onnx: Optional[str | Path] = None,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    print("=" * 70)
    print(" Alfa Connectome: Edge-Aware Highway ResGRU + Jump-Gated Filter")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if use_cuda else 'CPU'})")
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
        fused=use_cuda,
    )

    batches_per_epoch = math.ceil(total_seqs / batch_size)
    chunks_per_seq = SEQUENCE_LENGTH // chunk_len
    total_steps = epochs * batches_per_epoch * chunks_per_seq
    warmup_steps = int(total_steps * 0.05)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress)) * (1.0 - 0.03) + 0.03

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
    ema = ModelEMA(model, decay=0.999)
    val_model = copy.deepcopy(model).to(device)

    best_val_wp = -1.0
    global_step = 0

    # --- Option A: Resume from a full PyTorch checkpoint (.pt) ---
    if resume_path is not None:
        ckpt_file = Path(resume_path)
        if not ckpt_file.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_file}")
        print(f"Resuming training state from checkpoint: {ckpt_file}")
        ckpt = torch.load(ckpt_file, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ema.load_state_dict(ckpt["ema_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and use_cuda:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_val_wp = float(ckpt.get("best_val_wp", -1.0))
        print(
            f" -> Resumed at Epoch {start_epoch}/{epochs} "
            f"(global_step={global_step}, best_val_wp={best_val_wp:.6f})"
        )

# --- Option B: Warm-start from exported model.onnx if no .pt checkpoint exists ---
    elif init_from_onnx is not None:
        onnx_file = Path(init_from_onnx)
        if not onnx_file.exists():
            raise FileNotFoundError(f"ONNX file not found: {onnx_file}")
        load_weights_from_onnx(model, onnx_file)
        ema.copy_from(model)
        ema.apply_to(val_model)

        # Advance scheduler and global_step without triggering optimizer.step() warning
        completed_epochs = max(0, start_epoch - 1)
        global_step = completed_epochs * batches_per_epoch * chunks_per_seq
        if global_step > 0:
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lr_lambda, last_epoch=global_step - 1
            )

        # Evaluate recovered ONNX weights on validation to set baseline best_val_wp
        raw_wp, r0, r1, seq_preds_list, seq_probs_list, _, _ = evaluate_model_val(
            val_model, val_feats, val_targs, val_masks, chunk_len=chunk_len, device=device
        )
        _, _, _, _, cal_wp, _, _ = fit_calibration_and_filter(
            seq_preds_list, seq_probs_list, val_targs, val_masks
        )
        best_val_wp = cal_wp
        del seq_preds_list, seq_probs_list
        if use_cuda:
            torch.cuda.empty_cache()

        print(
            f"[ONNX Init] Baseline Validation Raw WP: {raw_wp:.6f} | Calibrated WP: {cal_wp:.6f} | "
            f"Starting at Epoch {start_epoch}/{epochs} (step={global_step}, LR={scheduler.get_last_lr()[0]:.2e})"
        )

    scored_mask_np = np.ones(SEQUENCE_LENGTH, dtype=bool)
    scored_mask_np[:WARMUP] = False
    need_mask = torch.from_numpy(scored_mask_np).to(device)
    pos_weight_tensor = torch.tensor([pos_weight_0, pos_weight_1], device=device)

    for epoch in range(start_epoch, epochs + 1):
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

        # Bounded prefetch queue: keeps at most `max_prefetch` batches in RAM at any time
        max_prefetch = 2
        with ThreadPoolExecutor(max_workers=2) as prefetch_pool:
            slice_iter = iter(batch_slices)
            pending_futures = deque()

            for _ in range(min(max_prefetch, len(batch_slices))):
                pending_futures.append(
                    prefetch_pool.submit(_load_batch_sequences, next(slice_iter), use_cuda)
                )

            while pending_futures:
                future = pending_futures.popleft()
                feats_cpu, targs_cpu = future.result()
                del future  # Free reference immediately

                # Submit the next batch right as one is popped
                nxt_slice = next(slice_iter, None)
                if nxt_slice is not None:
                    pending_futures.append(
                        prefetch_pool.submit(_load_batch_sequences, nxt_slice, use_cuda)
                    )

                B = feats_cpu.shape[0]
                feats_b = feats_cpu.to(device, non_blocking=True)
                targs_b = targs_cpu.to(device, non_blocking=True)
                del feats_cpu, targs_cpu

                stream_feats_b = compute_sequence_stream_features(feats_b)

                h0 = torch.zeros(1, B, 128, device=device)
                h1 = torch.zeros(1, B, 128, device=device)

                batch_tot_loss_tensor = torch.zeros((), device=device)

                for chunk_idx in range(chunks_per_seq):
                    s = chunk_idx * chunk_len
                    e = s + chunk_len

                    x_chunk = stream_feats_b[:, s:e]
                    y_chunk = targs_b[:, s:e]
                    m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        pred_chunk, p_logits, delta_chunk, next_h0, next_h1 = (
                            model.forward_from_stream_features(x_chunk, h0, h1)
                        )
                        tot_loss, _, _, _, _ = auxiliary_jump_delta_loss(
                            pred_chunk,
                            p_logits,
                            delta_chunk,
                            y_chunk,
                            m_chunk,
                            pos_weight_tensor=pos_weight_tensor,
                            lambda_jump=lambda_jump,
                            lambda_delta=lambda_delta,
                            lambda_corr=lambda_corr,
                            tau=tau,
                            huber_delta=huber_delta,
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
                    batch_tot_loss_tensor += tot_loss.detach()

                n_batches += 1
                epoch_loss += (batch_tot_loss_tensor / chunks_per_seq).item()

                if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                    elapsed = time.time() - epoch_start
                    rate = n_batches / elapsed if elapsed > 0 else 0
                    print(
                        f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                        f"Loss: {epoch_loss / n_batches:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                    )

        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        ema.apply_to(val_model)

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

        is_best = cal_wp > best_val_wp
        if is_best:
            best_val_wp = cal_wp
            export_submission_package(
                val_model,
                alpha_opt,
                beta_opt,
                br_opt,
                jg_opt,
                output_zip_path=Path("submission_resgru_auxiliary.zip"),
                artifacts_dir=art_dir,
            )
            save_training_checkpoint(
                art_dir / "checkpoint_best.pt",
                epoch,
                global_step,
                best_val_wp,
                model,
                ema,
                optimizer,
                scheduler,
                scaler,
            )

        # Always save latest checkpoint at the end of every epoch
        save_training_checkpoint(
            art_dir / "checkpoint_latest.pt",
            epoch,
            global_step,
            best_val_wp,
            model,
            ema,
            optimizer,
            scheduler,
            scaler,
        )
        print(f"Saved checkpoint -> {(art_dir / 'checkpoint_latest.pt').resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Train Edge-Aware Highway ResConnectomeAuxiliaryGRU")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--start-epoch", type=int, default=1, help="Starting epoch (used with --init-from-onnx)")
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
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint_latest.pt or checkpoint_best.pt")
    parser.add_argument("--init-from-onnx", type=str, default=None, help="Path to exported model.onnx to warm-start from")
    args = parser.parse_args()

    train_auxiliary_resgru(
        epochs=args.epochs,
        start_epoch=args.start_epoch,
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
        resume_path=args.resume,
        init_from_onnx=args.init_from_onnx,
    )


if __name__ == "__main__":
    main()