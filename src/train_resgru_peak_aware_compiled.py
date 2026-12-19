"""
Training Script for Peak-Aware ResConnectomeAuxiliaryGRU (Compiled / Performance-Optimized).
Keeps the complete training sequence set and full sequence length; optimizations affect execution only.

Adds a peak-gated residual correction to the direct prediction, while retaining
auxiliary jump/delta objectives, the recurrent state interface, and ONNX packaging.

Architecture:
  - Backbone: 2-layer Pre-Norm Residual GRU (dim=128, head_dim=64), LayerNorm and monolithic input projection.
  - Multi-Task Heads:
    1. level_direct: Linear output units predicting t0 and t1 directly (no ScaledTanh).
    2. p_jump: Auxiliary sigmoid probabilities estimating P(|Delta y_j| > tau).
    3. delta: Auxiliary linear outputs predicting conditional jump innovation Delta y_j = y_{t,j} - y_{t-1,j}.
  - Inference:
    - y_hat = y_direct + sigmoid(peak_logits) * peak_residual.
    - Jump/delta auxiliary heads are excluded from ONNX; peak correction is included.
    - No extra recurrent state: standard (hidden_0, hidden_1).

Loss:
  L_level(final) + lambda_direct * L_level(direct) + lambda_peak_gate * L_peak_BCE
  + lambda_peak_resid * L_gated_peak_residual + lambda_jump * L_jump
  + lambda_delta * L_delta + lambda_corr * L_corr.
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

# Runtime settings: these do not alter sequence length or training-set size.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

if torch.cuda.is_available():
    # Useful for fixed-shape CUDA training on supported NVIDIA GPUs.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "set_float32_matmul_precision"):
        torch.set_float32_matmul_precision("high")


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


class ResConnectomeAuxiliaryGRU(nn.Module):
    """
    2-Layer Residual GRU with Auxiliary Jump and Delta Heads.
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
        # Primary Direct Level Head: Linear output predicting t0 and t1 directly
        self.head_direct = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, output_dim),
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

        # Peak gate and residual heads. The residual starts at zero so the
        # initial network behaves like the direct head; the low gate prior
        # keeps early corrections conservative.
        self.head_peak_gate = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )
        self.head_peak_resid = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, output_dim),
        )

        # Head weight initialization:
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)
        nn.init.constant_(self.head_peak_gate[-1].bias, -2.0)
        nn.init.zeros_(self.head_peak_resid[-1].weight)
        nn.init.zeros_(self.head_peak_resid[-1].bias)

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
        """
        Batched sequence forward pass.
        In training: returns final prediction, auxiliary predictions, recurrent states,
        and the direct/peak components needed by the training loss.
        In eval: returns (y_final, None, None, next_h0, next_h1).
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)

        y_direct = self.head_direct(h)
        peak_logits = self.head_peak_gate(h)
        peak_resid = self.head_peak_resid(h)
        y_final = y_direct + torch.sigmoid(peak_logits) * peak_resid

        if not self.training:
            return y_final, None, None, next_h0, next_h1

        p_logits = self.head_p(h)
        delta = self.head_delta(h)
        return (
            y_final, p_logits, delta, next_h0, next_h1,
            y_direct, peak_logits, peak_resid,
        )

    def forward_step(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-step inference pass (features: 1, 1, 112).
        Jump/delta heads are bypassed. Peak gate and residual correction are
        included because they directly affect the deployed prediction.
        """
        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        h = self.out_norm(x)
        y_direct = self.head_direct(h)
        peak_logits = self.head_peak_gate(h)
        peak_resid = self.head_peak_resid(h)
        y_final = y_direct + torch.sigmoid(peak_logits) * peak_resid
        return y_final, next_h0, next_h1


class CalibratedStepModel(nn.Module):
    """
    Self-contained single-step inference model with in-graph affine calibration.
    Computes:
      calibrated_pred = clamp(y_final * alpha + beta, -2.0, 2.0)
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
        y_final, next_h0, next_h1 = self.model.forward_step(features, hidden_0, hidden_1)
        calibrated_pred = torch.clamp(
            y_final * self.cal_alpha + self.cal_beta,
            -2.0,
            2.0,
        )
        return calibrated_pred, next_h0, next_h1


# ==============================================================================
# 2. Multi-Task Auxiliary Loss Function
# ==============================================================================

def auxiliary_jump_delta_loss(
    pred_final: torch.Tensor,
    p_logits: torch.Tensor,
    delta: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    pred_direct: torch.Tensor,
    peak_logits: torch.Tensor,
    peak_resid: torch.Tensor,
    lambda_jump: float = 0.01,
    lambda_delta: float = 0.01,
    lambda_corr: float = 0.05,
    lambda_peak_gate: float = 0.01,
    lambda_peak_resid: float = 0.05,
    lambda_direct: float = 0.25,
    tau: float = 0.05,
    peak_threshold_0: float = 0.90,
    peak_threshold_1: float = 0.90,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    peak_pos_weight_0: float = 3.0,
    peak_pos_weight_1: float = 3.0,
    weighted_level: bool = True,
    eps: float = 1e-6,
):
    """Combined level, peak-gate, peak-residual, jump, delta and correlation loss."""
    target_clip = target.clamp(-2.0, 2.0)
    valid = mask.unsqueeze(-1).to(pred_final.dtype)  # (B,T,1)
    w_level = target_clip.abs() * valid

    def level_loss(prediction):
        err = (prediction - target_clip).square()
        if weighted_level:
            losses = []
            for j in range(2):
                denom = w_level[..., j].sum().clamp_min(eps)
                losses.append((w_level[..., j] * err[..., j]).sum() / denom)
            return 0.5 * (losses[0] + losses[1])
        denom = valid.sum().clamp_min(eps)
        return 0.5 * sum((valid[..., 0] * err[..., j]).sum() / denom for j in range(2))

    loss_level = level_loss(pred_final)
    loss_direct = level_loss(pred_direct)

    # Peak means an extreme absolute level, not merely a large first difference.
    thresholds = torch.tensor(
        [peak_threshold_0, peak_threshold_1], device=target.device, dtype=target.dtype
    ).view(1, 1, 2)
    peak_labels = (target_clip.abs() >= thresholds).to(pred_final.dtype)
    peak_bce = F.binary_cross_entropy_with_logits(
        peak_logits,
        peak_labels,
        pos_weight=torch.tensor(
            [peak_pos_weight_0, peak_pos_weight_1], device=target.device, dtype=target.dtype
        ),
        reduction="none",
    )
    loss_peak_gate = (peak_bce * valid).sum() / (valid.sum() * target.shape[-1]).clamp_min(eps)

    # Train the *actual correction used at inference*, not the raw residual.
    # y_final = y_direct + sigmoid(peak_logits) * peak_resid, so the auxiliary
    # residual target must be matched by sigmoid(peak_logits) * peak_resid too.
    # Detaching y_direct makes this auxiliary term teach the correction branch;
    # the direct head is still trained by loss_level(pred_direct) and the final
    # prediction loss at every valid timestep.
    peak_gate = torch.sigmoid(peak_logits)
    gated_residual = peak_gate * peak_resid
    resid_target = target_clip - pred_direct.detach()
    resid_err = F.smooth_l1_loss(
        gated_residual, resid_target, beta=huber_delta, reduction="none"
    )
    peak_valid = peak_labels * valid
    peak_losses = []
    for j in range(2):
        denom = peak_valid[..., j].sum().clamp_min(1.0)
        peak_losses.append((peak_valid[..., j] * resid_err[..., j]).sum() / denom)
    loss_peak_resid = 0.5 * (peak_losses[0] + peak_losses[1])

    # Adjacent-step transition labels. Both timesteps must be valid.
    dy = target_clip[:, 1:] - target_clip[:, :-1]
    mask_b = mask.bool()
    adj_valid = (mask_b[:, 1:] & mask_b[:, :-1]).to(pred_final.dtype)
    jumps = (dy.abs() > tau).to(pred_final.dtype)
    pw = torch.tensor([pos_weight_0, pos_weight_1], device=target.device, dtype=target.dtype)
    jump_bce = F.binary_cross_entropy_with_logits(
        p_logits[:, 1:], jumps, pos_weight=pw, reduction="none"
    )
    den_adj = adj_valid.sum().clamp_min(eps)
    loss_jump = 0.5 * (
        (adj_valid * jump_bce[..., 0]).sum() / den_adj
        + (adj_valid * jump_bce[..., 1]).sum() / den_adj
    )

    delta_err = F.huber_loss(delta[:, 1:], dy, delta=huber_delta, reduction="none")
    jump_valid = jumps * adj_valid.unsqueeze(-1)
    delta_losses = []
    for j in range(2):
        denom = jump_valid[..., j].sum().clamp_min(1.0)
        delta_losses.append((jump_valid[..., j] * delta_err[..., j]).sum() / denom)
    loss_delta = 0.5 * (delta_losses[0] + delta_losses[1])

    # Weighted Pearson correlation loss on the final, deployed prediction.
    corr_losses = []
    for j in range(2):
        w = w_level[..., j]
        W = w.sum().clamp_min(eps)
        y = target_clip[..., j]
        p = pred_final[..., j]
        y_mean = (w * y).sum() / W
        p_mean = (w * p).sum() / W
        yc, pc = y - y_mean, p - p_mean
        cov = (w * pc * yc).sum()
        var_p = (w * pc.square()).sum()
        var_y = (w * yc.square()).sum()
        corr = cov / (torch.sqrt(var_p * var_y + eps) + eps)
        corr_losses.append(1.0 - corr)
    loss_corr = 0.5 * (corr_losses[0] + corr_losses[1])

    total = (
        loss_level + lambda_direct * loss_direct
        + lambda_peak_gate * loss_peak_gate
        + lambda_peak_resid * loss_peak_resid
        + lambda_jump * loss_jump + lambda_delta * loss_delta
        + lambda_corr * loss_corr
    )
    return total, loss_level, loss_jump, loss_delta, loss_corr, loss_peak_gate, loss_peak_resid


# ==============================================================================
# 3. Dataset and Sequence Streaming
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
# 4. Exponential Moving Average (EMA)
# ==============================================================================

class ModelEMA:
    """Exact per-step EMA kept on the model device to avoid GPU->CPU synchronization."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int):
        cur_decay = min(self.decay, (1.0 + step) / (10.0 + step))
        current = dict(model.named_parameters())
        names = [name for name in self.shadow if name in current]
        shadow_values = [self.shadow[name] for name in names]
        current_values = [current[name].detach() for name in names]
        # Fewer launches than a Python-level mul/add loop. Formula and every-step
        # update frequency match the original implementation.
        torch._foreach_mul_(shadow_values, cur_decay)
        torch._foreach_add_(shadow_values, current_values, alpha=1.0 - cur_decay)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        params = dict(model.named_parameters())
        for name, shadow in self.shadow.items():
            if name in params:
                params[name].copy_(shadow.to(device=params[name].device, dtype=params[name].dtype))


# ==============================================================================
# 5. Validation and Calibration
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
            pred_chunk, _, _, h0, h1 = model(x_chunk, h0, h1)
            # Keep chunks on-device and transfer once per sequence, avoiding a
            # CUDA synchronization for every validation chunk.
            seq_preds.append(pred_chunk.squeeze(0))

        full_pred = torch.cat(seq_preds, dim=0).cpu().numpy()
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
    Fits per-target affine transformation: y_cal = clamp(alpha * y + beta, -2.0, 2.0).
    Grid searches over scaling factor alpha to maximize Weighted Pearson.
    """
    best_alphas = [1.0, 1.0]
    best_betas = [0.0, 0.0]
    best_rs = []

    for j in range(2):
        p_j = preds[:, j]
        t_j = targets[:, j]
        best_r = weighted_pearson(t_j, p_j)
        best_a = 1.0
        best_b = 0.0

        for a_cand in np.linspace(0.80, 1.30, 26):
            p_cand = np.clip(p_j * a_cand, -2.0, 2.0)
            r_cand = weighted_pearson(t_j, p_cand)
            if r_cand > best_r:
                best_r = r_cand
                best_a = float(a_cand)

        best_alphas[j] = best_a
        best_betas[j] = best_b
        best_rs.append(best_r)

    cal_wp = 0.5 * (best_rs[0] + best_rs[1])
    return np.array(best_alphas, dtype=np.float32), np.array(best_betas, dtype=np.float32), cal_wp, best_rs[0], best_rs[1]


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
    artifacts_dir: str | Path = "artifacts_resgru_peak_aware",
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    lambda_jump: float = 0.01,
    lambda_delta: float = 0.01,
    lambda_corr: float = 0.05,
    lambda_peak_gate: float = 0.01,
    lambda_peak_resid: float = 0.05,
    lambda_direct: float = 0.25,
    peak_threshold_0: float = 0.90,
    peak_threshold_1: float = 0.90,
    peak_pos_weight_0: float = 3.0,
    peak_pos_weight_1: float = 3.0,
    tau: float = 0.05,
    huber_delta: float = 1.0,
    pos_weight_0: float = 3.5,
    pos_weight_1: float = 3.5,
    weighted_level: bool = True,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
    use_compile: bool = True,
    compile_mode: str = "default",
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Alfa Connectome: ResConnectome Auxiliary Jump & Delta Multi-Task Training")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(f" Loss weights: jump={lambda_jump}, delta={lambda_delta}, corr={lambda_corr}, "
          f"peak_gate={lambda_peak_gate}, peak_resid={lambda_peak_resid}, direct={lambda_direct}")
    print(f" Peak thresholds: ({peak_threshold_0}, {peak_threshold_1}); "
          f"jump tau={tau}; weighted_level={weighted_level}")
    print(f" Include valid in training: {include_valid}")
    print("=" * 70)

    # 1. Cache validation data
    print(f"\nCaching {n_val_seqs} held-out validation sequences...")
    t_val_start = time.time()
    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
        valid_path, n_seqs=n_val_seqs, seed=42
    )
    print(f"Cached {len(val_feats)} validation sequences in {time.time() - t_val_start:.1f}s.")

    # 2. Build training sources list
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

    optimizer_kwargs = dict(
        lr=lr,
        weight_decay=weight_decay,
        betas=(0.9, 0.98),
        eps=1e-8,
    )
    # Fused AdamW reduces Python/kernel-launch overhead on CUDA. Fall back
    # automatically on versions/devices that do not support it.
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(model.parameters(), fused=True, **optimizer_kwargs)
            print("Optimizer: fused AdamW")
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
            print("Optimizer: standard AdamW (fused unavailable)")
    else:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)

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
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=0.999)

    # Compile the training forward and loss on CUDA/PyTorch 2.x. GRU capture is
    # opt-in on some PyTorch versions, so enable it when the option is present.
    # Compilation is lazy; if the first compiled call fails, training falls back
    # to eager mode without dropping sequences or changing the loss/data.
    train_model = model
    train_loss_fn = auxiliary_jump_delta_loss
    model_compile_pending = False
    loss_compile_pending = False
    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        try:
            try:
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config") and hasattr(torch._dynamo.config, "allow_rnn"):
                    torch._dynamo.config.allow_rnn = True
            except Exception as exc:
                print(f"Note: could not enable experimental GRU capture: {exc}")
            train_model = torch.compile(model, mode=compile_mode, dynamic=False)
            model_compile_pending = True
            # Compile the loss independently so that reductions and elementwise
            # loss terms can be fused. Its parameters are captured as constants.
            def _loss_for_compile(pred_final, p_logits, delta, target, mask,
                                  pred_direct, peak_logits, peak_resid):
                return auxiliary_jump_delta_loss(
                    pred_final, p_logits, delta, target, mask,
                    pred_direct, peak_logits, peak_resid,
                    lambda_jump=lambda_jump, lambda_delta=lambda_delta,
                    lambda_corr=lambda_corr, lambda_peak_gate=lambda_peak_gate,
                    lambda_peak_resid=lambda_peak_resid, lambda_direct=lambda_direct,
                    tau=tau, peak_threshold_0=peak_threshold_0,
                    peak_threshold_1=peak_threshold_1,
                    huber_delta=huber_delta, pos_weight_0=pos_weight_0,
                    pos_weight_1=pos_weight_1,
                    peak_pos_weight_0=peak_pos_weight_0,
                    peak_pos_weight_1=peak_pos_weight_1,
                    weighted_level=weighted_level,
                )
            train_loss_fn = torch.compile(_loss_for_compile, mode="default", dynamic=False)
            loss_compile_pending = True
            print(f"torch.compile enabled (mode={compile_mode}); first steps will include compile overhead")
        except Exception as exc:
            print(f"torch.compile setup failed; using eager execution: {exc}")
            train_model = model
            train_loss_fn = auxiliary_jump_delta_loss
            model_compile_pending = False
            loss_compile_pending = False
    else:
        print("torch.compile disabled or unavailable; using eager execution")

    print("\nTraining schedule:")
    print(f"  Batches / epoch: {batches_per_epoch} (batch_size={batch_size})")
    print(f"  TBPTT chunks / seq: {chunks_per_seq} (chunk_len={chunk_len})")
    print(f"  Total optimizer steps: {total_steps}")
    print(f"  Sequence length: {SEQUENCE_LENGTH} (unchanged)")
    print(f"  Training sequences: {total_seqs} (all selected sources; no sequence cap)")
    print(f"  Validation sequences: {len(val_feats)} (n_val_seqs={n_val_seqs})")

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

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        rng = random.Random(42 + epoch)
        rng.shuffle(train_sources)

        epoch_loss = 0.0
        epoch_level = 0.0
        epoch_jump = 0.0
        epoch_delta = 0.0
        epoch_corr = 0.0
        epoch_peak_gate = 0.0
        epoch_peak_resid = 0.0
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

            # Accumulate scalar metrics on GPU and copy once per batch, rather
            # than synchronizing the CUDA stream seven times for every chunk.
            metric_sums = torch.zeros(7, device=device, dtype=torch.float32)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = min(s + chunk_len, SEQUENCE_LENGTH)

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    try:
                        outputs = train_model(x_chunk, h0, h1)
                    except Exception as exc:
                        if model_compile_pending and global_step == 0:
                            print(f"Compiled GRU forward failed on first call; falling back to eager: {exc}")
                            train_model = model
                            model_compile_pending = False
                            outputs = model(x_chunk, h0, h1)
                        else:
                            raise
                    (pred_chunk, p_logits, delta_chunk, next_h0, next_h1,
                     direct_chunk, peak_logits, peak_resid) = outputs
                    try:
                        loss_outputs = train_loss_fn(
                            pred_chunk, p_logits, delta_chunk, y_chunk, m_chunk,
                            direct_chunk, peak_logits, peak_resid,
                        )
                    except Exception as exc:
                        if loss_compile_pending and global_step == 0:
                            print(f"Compiled loss failed on first call; falling back to eager loss: {exc}")
                            train_loss_fn = auxiliary_jump_delta_loss
                            loss_compile_pending = False
                            loss_outputs = train_loss_fn(
                                pred_chunk, p_logits, delta_chunk, y_chunk, m_chunk,
                                direct_chunk, peak_logits, peak_resid,
                                lambda_jump=lambda_jump, lambda_delta=lambda_delta,
                                lambda_corr=lambda_corr, lambda_peak_gate=lambda_peak_gate,
                                lambda_peak_resid=lambda_peak_resid, lambda_direct=lambda_direct,
                                tau=tau, peak_threshold_0=peak_threshold_0,
                                peak_threshold_1=peak_threshold_1,
                                huber_delta=huber_delta, pos_weight_0=pos_weight_0,
                                pos_weight_1=pos_weight_1,
                                peak_pos_weight_0=peak_pos_weight_0,
                                peak_pos_weight_1=peak_pos_weight_1,
                                weighted_level=weighted_level,
                            )
                        else:
                            raise
                    (tot_loss, l_lev, l_jmp, l_del, l_corr,
                     l_peak_gate, l_peak_resid) = loss_outputs

                scaler.scale(tot_loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=True)
                scaler.step(optimizer)
                scaler.update()
                # Avoid per-step get_scale() GPU->CPU synchronization. Scheduler
                # follows attempted optimizer steps; skipped AMP-overflow steps are rare.
                scheduler.step()

                ema.update(model, global_step)
                global_step += 1

                # Detach recurrent states for next TBPTT chunk.
                h0 = next_h0.detach()
                h1 = next_h1.detach()

                metric_sums += torch.stack((
                    tot_loss.detach().float(), l_lev.detach().float(),
                    l_jmp.detach().float(), l_del.detach().float(),
                    l_corr.detach().float(), l_peak_gate.detach().float(),
                    l_peak_resid.detach().float(),
                ))

            n_batches += 1
            batch_metrics = (metric_sums / chunks_per_seq).detach().cpu().tolist()
            epoch_loss += batch_metrics[0]
            epoch_level += batch_metrics[1]
            epoch_jump += batch_metrics[2]
            epoch_delta += batch_metrics[3]
            epoch_corr += batch_metrics[4]
            epoch_peak_gate += batch_metrics[5]
            epoch_peak_resid += batch_metrics[6]

            if n_batches % max(1, batches_per_epoch // 10) == 0 or n_batches == batches_per_epoch:
                elapsed = time.time() - epoch_start
                rate = n_batches / elapsed if elapsed > 0 else 0
                avg_l = epoch_loss / n_batches
                avg_lev = epoch_level / n_batches
                avg_jmp = epoch_jump / n_batches
                avg_del = epoch_delta / n_batches
                avg_corr = epoch_corr / n_batches
                avg_peak_gate = epoch_peak_gate / n_batches
                avg_peak_resid = epoch_peak_resid / n_batches
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch {epoch}/{epochs} | Batch {n_batches}/{batches_per_epoch} ({rate:.1f} b/s) | "
                    f"Loss: {avg_l:.4f} (Level: {avg_lev:.4f}, Jump: {avg_jmp:.4f}, "
                    f"Delta: {avg_del:.4f}, Corr: {avg_corr:.4f}, "
                    f"PeakGate: {avg_peak_gate:.4f}, PeakResid: {avg_peak_resid:.4f}) | "
                    f"LR: {cur_lr:.2e}"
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
            f"(t0: {cal_r0:.6f} [alpha_0={alpha_opt[0]:.2f}], "
            f"t1: {cal_r1:.6f} [alpha_1={alpha_opt[1]:.2f}])"
        )

        if cal_wp > best_val_wp:
            best_val_wp = cal_wp
            best_alpha = alpha_opt
            best_beta = beta_opt
            ckpt_path = art_dir / "resgru_peak_aware_best_checkpoint.pt"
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
                output_zip_path=Path("submission_resgru_peak_aware.zip"),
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
    parser = argparse.ArgumentParser(description="Train ResConnectomeAuxiliaryGRU")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--lambda-jump", type=float, default=0.01)
    parser.add_argument("--lambda-delta", type=float, default=0.01)
    parser.add_argument("--lambda-corr", type=float, default=0.05)
    parser.add_argument("--lambda-peak-gate", type=float, default=0.01)
    parser.add_argument("--lambda-peak-resid", type=float, default=0.05)
    parser.add_argument("--lambda-direct", type=float, default=0.25)
    parser.add_argument("--peak-threshold-0", type=float, default=0.90)
    parser.add_argument("--peak-threshold-1", type=float, default=0.90)
    parser.add_argument("--peak-pos-weight-0", type=float, default=3.0)
    parser.add_argument("--peak-pos-weight-1", type=float, default=3.0)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--huber-delta", type=float, default=1.0)
    parser.add_argument("--pos-weight-0", type=float, default=3.5)
    parser.add_argument("--pos-weight-1", type=float, default=3.5)
    parser.add_argument("--weighted-level", action="store_true", default=True)
    parser.add_argument("--no-weighted-level", dest="weighted_level", action="store_false")
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False,
                        help="Debug only: intentionally trains on one batch")
    parser.add_argument("--no-compile", dest="use_compile", action="store_false",
                        help="Disable torch.compile and use eager PyTorch")
    parser.set_defaults(use_compile=True)
    parser.add_argument("--compile-mode", choices=("default", "reduce-overhead"), default="default",
                        help="torch.compile mode; reduce-overhead may use more CUDA memory")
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
        lambda_peak_gate=args.lambda_peak_gate,
        lambda_peak_resid=args.lambda_peak_resid,
        lambda_direct=args.lambda_direct,
        peak_threshold_0=args.peak_threshold_0,
        peak_threshold_1=args.peak_threshold_1,
        peak_pos_weight_0=args.peak_pos_weight_0,
        peak_pos_weight_1=args.peak_pos_weight_1,
        tau=args.tau,
        huber_delta=args.huber_delta,
        pos_weight_0=args.pos_weight_0,
        pos_weight_1=args.pos_weight_1,
        weighted_level=args.weighted_level,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
        use_compile=args.use_compile,
        compile_mode=args.compile_mode,
    )


if __name__ == "__main__":
    main()
