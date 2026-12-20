"""
Training Pipeline for Residual GRU with LayerNorm and Score Calibration.

Architecture (ResConnectomeGRU):
- Input Feature Projection: Linear(112, 128)
- 2x Pre-Norm Residual GRU Blocks:
    x -> LayerNorm(128) -> GRU(128, 128) -> Dropout(0.10) + x
- Output Normalization: LayerNorm(128)
- Prediction Head: Linear(128, 64) -> GELU() -> Dropout(0.10) -> Linear(64, 2)
- Total Parameters: 221,762
- Exact ONNX I/O contract matching the official competition callback:
    Inputs:  features (1, 1, 112), hidden_0 (1, 1, 128), hidden_1 (1, 1, 128)
    Outputs: prediction (1, 1, 2), next_hidden_0 (1, 1, 128), next_hidden_1 (1, 1, 128)

Key Features:
1. Truncated BPTT (TBPTT): Sequences are chunked into 1,000-step blocks carrying
   recurrent states across chunks for high-throughput GPU training.
2. Objective: |y|-weighted MSE on clipped targets, aligned with the Global WP metric.
3. Decoupled Weight Decay: 2D weights use weight_decay; LayerNorm and biases use 0.0.
4. Model EMA: Exponential moving average of weights (decay=0.999) for smooth test predictions.
5. Linear Head Calibration: Folds optimal affine scaling directly into the final linear layer,
   preventing clipping saturation at [-2, 2] with ZERO runtime inference overhead.
6. Automated ONNX Export & Submission Packaging: Exports step and seq ONNX graphs and
   packages submission_resgru.zip.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import shutil
import sys
import time
import zipfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

# Add starterpack root to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    GlobalAccumulator,
    validate_sequence,
    weighted_pearson,
)


# ==============================================================================
# 1. Model Architecture: Pre-Norm Residual GRU with LayerNorm
# ==============================================================================

class PreNormGRUBlock(nn.Module):
    """
    Pre-Norm Residual GRU block.
    Applies LayerNorm before the GRU and an identity skip connection around it:
        x_next = x + Dropout(GRU(LayerNorm(x), h))
    """
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.gru = nn.GRU(dim, dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out, h_next = self.gru(self.norm(x), h)
        return x + self.drop(out), h_next


class ResConnectomeGRU(nn.Module):
    """
    Stateful Residual GRU with LayerNorm for the Alfa Connectome competition.
    Preserves the official 2-layer hidden state contract while providing deep
    gradient flow via pre-norm residual skip connections.
    """
    def __init__(
        self,
        input_dim: int = 112,
        hidden_dim: int = 128,
        num_layers: int = 2,
        head_dim: int = 64,
        dropout: float = 0.10,
    ):
        super().__init__()
        assert num_layers == 2, "Maintains the 2-layer competition ONNX contract (hidden_0, hidden_1)"
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.head_dim = head_dim
        self.dropout = dropout

        # 1. Input projection from 112 features to hidden_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)

        # 2. Pre-Norm Residual GRU blocks
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout)
            for _ in range(num_layers)
        ])

        # 3. Output LayerNorm
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Multi-layer Prediction Head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 2),
        )

    def flatten_parameters(self):
        """Ensures GRU weights are contiguous in GPU memory for fast cuDNN execution."""
        for block in self.blocks:
            block.gru.flatten_parameters()

    def get_parameter_groups(self, weight_decay: float = 1e-2) -> List[Dict]:
        """Separates 2D weight tensors (decayed) from biases and LayerNorm parameters (no decay)."""
        decay_params = []
        no_decay_params = []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim < 2 or "norm" in name or "bias" in name:
                no_decay_params.append(p)
            else:
                decay_params.append(p)
        return [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

    def forward(
        self,
        features: torch.Tensor,
        hidden_0: torch.Tensor,
        hidden_1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Dual execution forward:
        - Batched sequences: features (B, T, 112), hidden_0 (1, B, 128), hidden_1 (1, B, 128)
        - Single online step: features (1, 1, 112), hidden_0 (1, 1, 128), hidden_1 (1, 1, 128)
        """
        if self.training:
            self.flatten_parameters()

        x = self.input_proj(features)
        x, next_h0 = self.blocks[0](x, hidden_0)
        x, next_h1 = self.blocks[1](x, hidden_1)
        pred = self.head(self.out_norm(x))
        return pred, next_h0, next_h1


def export_resgru_onnx(
    model: ResConnectomeGRU,
    step_path: str | Path,
    seq_path: Optional[str | Path] = None,
):
    """Exports ResConnectomeGRU to step and seq ONNX models with zero dropout."""
    model_cpu = copy.deepcopy(model).cpu().eval()

    # 1. Step ONNX (single 1x1x112 step for competition callback)
    dummy_feat = torch.zeros(1, 1, model.input_dim, dtype=torch.float32)
    dummy_h0 = torch.zeros(1, 1, model.hidden_dim, dtype=torch.float32)
    dummy_h1 = torch.zeros(1, 1, model.hidden_dim, dtype=torch.float32)

    torch.onnx.export(
        model_cpu,
        (dummy_feat, dummy_h0, dummy_h1),
        str(step_path),
        input_names=["features", "hidden_0", "hidden_1"],
        output_names=["prediction", "next_hidden_0", "next_hidden_1"],
        dynamic_axes=None,
        opset_version=17,
    )

    # 2. Sequence ONNX (variable B and T for fast local validation)
    if seq_path is not None:
        dummy_seq_feat = torch.zeros(2, 50, model.input_dim, dtype=torch.float32)
        dummy_seq_h0 = torch.zeros(1, 2, model.hidden_dim, dtype=torch.float32)
        dummy_seq_h1 = torch.zeros(1, 2, model.hidden_dim, dtype=torch.float32)

        torch.onnx.export(
            model_cpu,
            (dummy_seq_feat, dummy_seq_h0, dummy_seq_h1),
            str(seq_path),
            input_names=["features", "hidden_0", "hidden_1"],
            output_names=["prediction", "next_hidden_0", "next_hidden_1"],
            dynamic_axes={
                "features": {0: "B", 1: "T"},
                "hidden_0": {1: "B"},
                "hidden_1": {1: "B"},
                "prediction": {0: "B", 1: "T"},
                "next_hidden_0": {1: "B"},
                "next_hidden_1": {1: "B"},
            },
            opset_version=17,
        )


# ==============================================================================
# 2. Dataset and Sequence Reading
# ==============================================================================

def read_sequence(
    pf: pq.ParquetFile,
    group: int,
    with_scored: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Reads one full 20,000-step sequence from a parquet row group."""
    columns = list(FEATURE_COLUMNS) + list(TARGET_COLUMNS)
    if with_scored:
        columns.append("is_scored")
    table = pf.read_row_group(group, columns=columns, use_threads=False)
    if table.num_rows != SEQUENCE_LENGTH:
        raise ValueError(f"row group {group} has {table.num_rows} rows, expected {SEQUENCE_LENGTH}")

    feats = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targs = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
    scored = table["is_scored"].to_numpy().astype(bool) if with_scored else None
    return feats, targs, scored


class StreamSequenceDataset(Dataset):
    """Streams sequence row groups across parquet files on demand."""
    def __init__(
        self,
        items: List[Tuple[int, int]],
        paths: List[str],
    ):
        self.items = items
        self.paths = paths
        self._files: Dict[int, pq.ParquetFile] = {}

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        fid, group = self.items[idx]
        if fid not in self._files:
            self._files[fid] = pq.ParquetFile(self.paths[fid])
        pf = self._files[fid]
        feats, targs, _ = read_sequence(pf, group, with_scored=False)
        return torch.from_numpy(feats), torch.from_numpy(targs)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_files"] = {}
        return state


class EpochSampler(Sampler):
    """Deterministic epoch-based permutation sampler."""
    def __init__(self, n: int, seed: int = 42, epoch: int = 0):
        super().__init__(None)
        rng = np.random.default_rng(seed * 1000 + epoch)
        self.order = rng.permutation(n).tolist()

    def __iter__(self):
        return iter(self.order)

    def __len__(self) -> int:
        return len(self.order)


def cache_val_sequences(
    valid_path: str | Path,
    n_seqs: int = 256,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Caches a fixed held-out validation subset into RAM."""
    pf = pq.ParquetFile(str(valid_path))
    total_groups = pf.num_row_groups
    rng = np.random.default_rng(seed)
    n_select = min(n_seqs, total_groups)
    selected_groups = rng.choice(total_groups, size=n_select, replace=False).tolist()

    feats = np.empty((n_select, SEQUENCE_LENGTH, len(FEATURE_COLUMNS)), dtype=np.float32)
    targs = np.empty((n_select, SEQUENCE_LENGTH, 2), dtype=np.float32)
    masks = np.empty((n_select, SEQUENCE_LENGTH), dtype=bool)

    need = np.arange(SEQUENCE_LENGTH) >= WARMUP
    for i, g in enumerate(selected_groups):
        f, t, s = read_sequence(pf, g, with_scored=True)
        feats[i] = f
        targs[i] = t
        masks[i] = s & need

    return feats, targs, masks, selected_groups


# ==============================================================================
# 3. Loss Functions and Model EMA
# ==============================================================================

def weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Weighted MSE on clipped targets: weights = |clip(y, -2, 2)| * mask.
    Directly corresponds to the optimal linear predictor for the Global WP metric.
    """
    y = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).float()
    w = y.abs() * m
    diff_sq = (pred - y) ** 2
    return (w * diff_sq).sum() / w.sum().clamp_min(eps)


class ModelEMA:
    """Exponential Moving Average of model parameters."""
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.decay = decay

    def update(self, model: nn.Module, step: int):
        d = min(self.decay, (1 + step) / (10 + step))
        with torch.no_grad():
            for ema_p, p in zip(self.model.parameters(), model.parameters()):
                ema_p.mul_(d).add_(p.detach(), alpha=1.0 - d)


# ==============================================================================
# 4. Evaluation and Score Calibration
# ==============================================================================

@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    feats: np.ndarray,
    targs: np.ndarray,
    masks: np.ndarray,
    batch_size: int = 8,
    device: torch.device = torch.device("cpu"),
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Evaluates sequences using the official GlobalAccumulator and returns
    predictions and targets on scored rows.
    """
    was_training = model.training
    model.eval()
    n_seqs = len(feats)
    acc = GlobalAccumulator()

    all_preds_scored = []
    all_targs_scored = []

    for s in range(0, n_seqs, batch_size):
        e = min(s + batch_size, n_seqs)
        b = e - s

        x = torch.from_numpy(feats[s:e]).to(device).float()
        h0 = torch.zeros(1, b, model.hidden_dim, device=device)
        h1 = torch.zeros(1, b, model.hidden_dim, device=device)

        preds_t, _, _ = model(x, h0, h1)
        preds_np = preds_t.float().cpu().numpy()

        for i in range(b):
            acc.add(targs[s + i], preds_np[i], masks[s + i])
            m = masks[s + i]
            all_preds_scored.append(preds_np[i][m])
            all_targs_scored.append(targs[s + i][m])

    if was_training:
        model.train()

    res = acc.result()
    preds_scored = np.concatenate(all_preds_scored, axis=0)
    targs_scored = np.concatenate(all_targs_scored, axis=0)
    return res, preds_scored, targs_scored


def calibrate_head(
    model: ResConnectomeGRU,
    preds_scored: np.ndarray,
    targs_scored: np.ndarray,
    target_std: float = 0.65,
    tune_target_std: bool = True,
) -> Tuple[ResConnectomeGRU, Dict[str, float]]:
    """
    Calibrates the final linear projection layer in head:
        head[3] = Linear(head_dim, 2)
    
    Transforms:
        p_cal = (p - mu) / sigma * target_std = p * alpha + beta
    Folds (alpha, beta) directly into head[3].weight and head[3].bias.
    """
    mu_0, std_0 = float(preds_scored[:, 0].mean()), float(preds_scored[:, 0].std())
    mu_1, std_1 = float(preds_scored[:, 1].mean()), float(preds_scored[:, 1].std())

    best_tau = target_std
    best_wp = -1.0
    candidates = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80] if tune_target_std else [target_std]

    for tau in candidates:
        a0 = tau / max(std_0, 1e-6)
        a1 = tau / max(std_1, 1e-6)
        b0 = -mu_0 * a0
        b1 = -mu_1 * a1
        p_c0 = preds_scored[:, 0] * a0 + b0
        p_c1 = preds_scored[:, 1] * a1 + b1
        w0 = weighted_pearson(targs_scored[:, 0], p_c0)
        w1 = weighted_pearson(targs_scored[:, 1], p_c1)
        cur_wp = (w0 + w1) / 2.0
        if cur_wp > best_wp:
            best_wp = cur_wp
            best_tau = tau

    alpha_0 = best_tau / max(std_0, 1e-6)
    alpha_1 = best_tau / max(std_1, 1e-6)
    beta_0 = -mu_0 * alpha_0
    beta_1 = -mu_1 * alpha_1

    cal_model = copy.deepcopy(model)
    final_linear = cal_model.head[3] # nn.Linear(head_dim, 2)

    with torch.no_grad():
        W = final_linear.weight.data # (2, head_dim)
        b = final_linear.bias.data   # (2,)

        W[0] *= alpha_0
        W[1] *= alpha_1
        b[0] = b[0] * alpha_0 + beta_0
        b[1] = b[1] * alpha_1 + beta_1

    p_cal0 = preds_scored[:, 0] * alpha_0 + beta_0
    p_cal1 = preds_scored[:, 1] * alpha_1 + beta_1
    w0_cal = weighted_pearson(targs_scored[:, 0], p_cal0)
    w1_cal = weighted_pearson(targs_scored[:, 1], p_cal1)
    wp_cal = (w0_cal + w1_cal) / 2.0

    stats = {
        "mu_0": mu_0,
        "std_0": std_0,
        "mu_1": mu_1,
        "std_1": std_1,
        "best_tau": best_tau,
        "alpha_0": alpha_0,
        "alpha_1": alpha_1,
        "beta_0": beta_0,
        "beta_1": beta_1,
        "wp_calibrated": wp_cal,
        "t0_calibrated": w0_cal,
        "t1_calibrated": w1_cal,
    }
    return cal_model, stats


# ==============================================================================
# 5. Submission Packaging and Verification
# ==============================================================================

def create_solution_file(submission_dir: Path):
    """Writes solution.py for the competition callback."""
    solution_code = '''"""
Competition submission solution using Calibrated Residual GRU (ResConnectomeGRU).
Implements PredictionModel callback with 1-thread ONNX Runtime.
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

        return np.asarray(prediction[0, 0], dtype=np.float32)
'''
    (submission_dir / "solution.py").write_text(solution_code, encoding="utf-8")


def package_submission(
    cal_step_onnx_path: Path,
    submission_dir: Path,
    output_zip_path: Path,
):
    """Packs model.onnx and solution.py into a submission zip."""
    submission_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = submission_dir / "model.onnx"
    shutil.copyfile(str(cal_step_onnx_path), str(target_onnx))
    create_solution_file(submission_dir)

    with zipfile.ZipFile(str(output_zip_path), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(str(submission_dir / "solution.py"), arcname="solution.py")
        z.write(str(target_onnx), arcname="model.onnx")


def verify_onnx_parity_and_latency(
    model: ResConnectomeGRU,
    onnx_path: Path,
    n_steps: int = 500,
) -> Tuple[float, float]:
    """Checks PyTorch vs. ONNX parity and measures single-step CPU latency."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    dummy_x = np.random.randn(n_steps, 112).astype(np.float32)
    h0 = np.zeros((1, 1, model.hidden_dim), dtype=np.float32)
    h1 = np.zeros((1, 1, model.hidden_dim), dtype=np.float32)

    model_cpu = copy.deepcopy(model).cpu().eval()
    with torch.no_grad():
        pt_x = torch.from_numpy(dummy_x).unsqueeze(0)
        pt_h0 = torch.zeros(1, 1, model.hidden_dim)
        pt_h1 = torch.zeros(1, 1, model.hidden_dim)
        pt_out, _, _ = model_cpu(pt_x, pt_h0, pt_h1)
        ref = pt_out[0].numpy()

    onnx_out = np.empty_like(ref)
    t0 = time.perf_counter()
    for t in range(n_steps):
        p, h0, h1 = sess.run(
            None,
            {
                "features": dummy_x[t].reshape(1, 1, 112),
                "hidden_0": h0,
                "hidden_1": h1,
            },
        )
        onnx_out[t] = p[0, 0]
    total_time = time.perf_counter() - t0
    us_per_step = (total_time / n_steps) * 1e6

    max_diff = float(np.max(np.abs(onnx_out - ref)))
    return max_diff, us_per_step


# ==============================================================================
# 6. Main Training and Calibration Engine
# ==============================================================================

def train_resgru(
    train_path: str = "datasets/train.parquet",
    valid_path: str = "datasets/valid.parquet",
    include_valid: bool = False,
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    hidden_dim: int = 128,
    head_dim: int = 64,
    target_std: float = 0.65,
    n_val_seqs: int = 256,
    eval_every_steps: int = 1000,
    save_dir: str = "artifacts_resgru",
    submission_dir: str = "submission_resgru",
    submission_zip: str = "submission_resgru.zip",
    device_str: str = "cuda",
    smoke_test: bool = False,
    resume_from: Optional[str | Path] = None,
    start_epoch: Optional[int] = None,
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    sub_dir = Path(submission_dir)
    sub_zip = ROOT / submission_zip

    device = torch.device(device_str if torch.cuda.is_available() and device_str == "cuda" else "cpu")
    print("=" * 72)
    print(" ResConnectomeGRU: Pre-Norm Residual GRU with LayerNorm Training")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Hidden dim: {hidden_dim} | Head dim: {head_dim} | Dropout: {dropout}")
    print(f" Batch size: {batch_size} | TBPTT chunk: {chunk_len} | Epochs: {epochs}")
    print(f" LR: {lr:.1e} | Weight Decay: {weight_decay:.1e} | Target calibration std: {target_std}")
    print(f" Include valid sequences in train: {include_valid}")
    print("=" * 72)

    # 1. Cache held-out validation sequences
    print(f"\nCaching {n_val_seqs} held-out validation sequences from {valid_path}...")
    t_val_start = time.time()
    val_feats, val_targs, val_masks, held_out_groups = cache_val_sequences(
        valid_path, n_seqs=n_val_seqs, seed=42
    )
    print(f"Cached {len(val_feats)} validation sequences in {time.time() - t_val_start:.1f}s.")

    # 2. Build training sequence list
    paths = [train_path]
    train_pf = pq.ParquetFile(train_path)
    total_train_groups = 16 if smoke_test else train_pf.num_row_groups
    items: List[Tuple[int, int]] = [(0, g) for g in range(total_train_groups)]

    if include_valid and not smoke_test:
        paths.append(valid_path)
        valid_pf = pq.ParquetFile(valid_path)
        held_out_set = set(held_out_groups)
        valid_train_groups = [g for g in range(valid_pf.num_row_groups) if g not in held_out_set]
        items.extend([(1, g) for g in valid_train_groups])
        print(f"Added {len(valid_train_groups):,} non-held-out validation sequences to training pool.")

    dataset = StreamSequenceDataset(items, paths)
    print(f"Total training sequences: {len(dataset):,}")

    # 3. Model, Optimizer, Scheduler, EMA
    model = ResConnectomeGRU(
        input_dim=112,
        hidden_dim=hidden_dim,
        num_layers=2,
        head_dim=head_dim,
        dropout=dropout,
    ).to(device)
    print(f"ResConnectomeGRU parameters: {sum(p.numel() for p in model.parameters()):,}")

    param_groups = model.get_parameter_groups(weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    chunks_per_seq = SEQUENCE_LENGTH // chunk_len
    batches_per_epoch = len(dataset) // batch_size
    total_steps = epochs * batches_per_epoch * chunks_per_seq

    global_step = 0
    best_val_wp = -1.0
    best_cal_wp = -1.0
    start_epoch_num = 1

    if resume_from is not None:
        resume_path = Path(resume_from)
        if not resume_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {resume_path}")
        print(f"Loading resume checkpoint from: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt:
            model.load_state_dict(ckpt["model"], strict=False)
        elif isinstance(ckpt, dict) and "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"], strict=False)
        elif isinstance(ckpt, dict) and any("weight" in k for k in ckpt.keys()):
            model.load_state_dict(ckpt, strict=False)

        if isinstance(ckpt, dict) and "raw_wp" in ckpt:
            best_val_wp = float(ckpt["raw_wp"])
        if isinstance(ckpt, dict) and "cal_wp" in ckpt:
            best_cal_wp = float(ckpt["cal_wp"])

        if start_epoch is not None:
            start_epoch_num = int(start_epoch)
        elif isinstance(ckpt, dict) and "epoch" in ckpt:
            start_epoch_num = int(ckpt["epoch"]) + 1
        print(f"Successfully resumed! Starting from epoch {start_epoch_num}/{epochs} (Best Cal WP: {best_cal_wp:.6f})")

    ema = ModelEMA(model, decay=0.999)
    if resume_from is not None and isinstance(ckpt, dict) and "ema" in ckpt:
        ema.model.load_state_dict(ckpt["ema"], strict=False)

    if start_epoch_num > 1:
        global_step = (start_epoch_num - 1) * batches_per_epoch * chunks_per_seq

    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=1e-5, last_epoch=global_step - 1
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    print(f"\nTraining schedule:")
    print(f"  Batches / epoch: {batches_per_epoch} (batch_size={batch_size})")
    print(f"  TBPTT chunks / seq: {chunks_per_seq} (chunk_len={chunk_len})")
    print(f"  Total optimizer steps: {total_steps:,}")

    # Evaluate initial model only when starting fresh
    if resume_from is None:
        raw_res, _, _ = evaluate_model(model, val_feats, val_targs, val_masks, batch_size=8, device=device)
        print(f"Initial untrained score: WP = {raw_res['weighted_pearson']:.6f} (t0: {raw_res['t0']:.6f}, t1: {raw_res['t1']:.6f})")

    cal_net = None
    if resume_from is not None and isinstance(ckpt, dict) and "cal_model" in ckpt:
        cal_net = copy.deepcopy(model)
        cal_net.load_state_dict(ckpt["cal_model"], strict=False)

    need_mask = (torch.arange(SEQUENCE_LENGTH) >= WARMUP).to(device)

    for epoch in range(start_epoch_num, epochs + 1):
        sampler = EpochSampler(len(dataset), seed=42, epoch=epoch)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=True,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model.train()
        epoch_loss = 0.0
        n_loss_updates = 0
        t_epoch_start = time.time()

        for batch_i, (feats_b, targs_b) in enumerate(loader):
            feats_b = feats_b.to(device, non_blocking=True)
            targs_b = targs_b.to(device, non_blocking=True)
            B = feats_b.shape[0]

            h0 = torch.zeros(1, B, hidden_dim, device=device)
            h1 = torch.zeros(1, B, hidden_dim, device=device)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_chunk, next_h0, next_h1 = model(x_chunk, h0, h1)
                    loss = weighted_mse_loss(pred_chunk, y_chunk, m_chunk)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                if scale_before <= scale_after:
                    scheduler.step()

                h0 = next_h0.detach()
                h1 = next_h1.detach()

                global_step += 1
                ema.update(model, global_step)

                epoch_loss += loss.item()
                n_loss_updates += 1

                # Validation checkpoint
                if global_step % eval_every_steps == 0 or (smoke_test and global_step == total_steps):
                    eval_net = ema.model
                    val_res, p_sc, t_sc = evaluate_model(
                        eval_net, val_feats, val_targs, val_masks, batch_size=8, device=device
                    )
                    raw_wp = val_res["weighted_pearson"]

                    # Calibrate linear head
                    cal_net, cal_stats = calibrate_head(
                        eval_net, p_sc, t_sc, target_std=target_std, tune_target_std=True
                    )
                    cal_res, _, _ = evaluate_model(
                        cal_net, val_feats, val_targs, val_masks, batch_size=8, device=device
                    )
                    cal_wp = cal_res["weighted_pearson"]

                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"\n>>> [Step {global_step:,}] Loss: {epoch_loss / n_loss_updates:.5f} | LR: {cur_lr:.2e}\n"
                        f"    Raw Validation WP:        {raw_wp:.6f} (t0: {val_res['t0']:.6f}, t1: {val_res['t1']:.6f})\n"
                        f"    CALIBRATED Validation WP: {cal_wp:.6f} (t0: {cal_res['t0']:.6f}, t1: {cal_res['t1']:.6f})\n"
                        f"    Best calibration tau:     {cal_stats['best_tau']:.2f}",
                        flush=True,
                    )

                    if cal_wp > best_cal_wp:
                        best_cal_wp = cal_wp
                        best_val_wp = raw_wp

                        torch.save(
                            {
                                "model": model.state_dict(),
                                "ema": ema.model.state_dict(),
                                "cal_model": cal_net.state_dict(),
                                "step": global_step,
                                "epoch": epoch,
                                "raw_wp": raw_wp,
                                "cal_wp": cal_wp,
                                "cal_stats": cal_stats,
                            },
                            save_path / "resgru_best_checkpoint.pt",
                        )

                        step_onnx = save_path / "resgru_step.onnx"
                        seq_onnx = save_path / "resgru_seq.onnx"
                        export_resgru_onnx(cal_net, step_onnx, seq_onnx)
                        package_submission(step_onnx, sub_dir, sub_zip)
                        print(f"    *** New Best Calibrated ResGRU Saved & Packaged! (WP: {best_cal_wp:.6f}) ***\n")

            if (batch_i + 1) % 10 == 0 or (batch_i + 1) == batches_per_epoch:
                elapsed = time.time() - t_epoch_start
                seqs_done = (batch_i + 1) * batch_size
                rate = seqs_done / max(elapsed, 1e-3)
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch [{epoch}/{epochs}] Seq [{seqs_done:,}/{len(dataset):,}] "
                    f"Loss: {epoch_loss / n_loss_updates:.5f} | LR: {cur_lr:.2e} | Rate: {rate:.1f} seq/s",
                    flush=True,
                )

    # Verification of final best model
    step_onnx = save_path / "resgru_step.onnx"
    if step_onnx.exists() and cal_net is not None:
        diff, us = verify_onnx_parity_and_latency(cal_net, step_onnx)
        print(f"\nFinal ONNX Verification:")
        print(f"  PyTorch vs ONNX max diff: {diff:.2e}")
        print(f"  Single-step latency:       {us:.1f} us/step")

    print("\n" + "=" * 72)
    print(" ResConnectomeGRU Training & Calibration Complete!")
    print(f" Best Raw Validation WP:        {best_val_wp:.6f}")
    print(f" Best CALIBRATED Validation WP: {best_cal_wp:.6f}")
    print(f" Submission Zip Archive:        {sub_zip}")
    print("=" * 72)


# ==============================================================================
# 7. CLI Entrypoint
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ResConnectomeGRU with Residual Connections & LayerNorm")
    parser.add_argument("--train", type=str, default="datasets/train.parquet", help="Path to train parquet")
    parser.add_argument("--valid", type=str, default="datasets/valid.parquet", help="Path to valid parquet")
    parser.add_argument("--include-valid", action="store_true", help="Also train on valid seqs outside held-out subset")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size in sequences")
    parser.add_argument("--chunk", type=int, default=1000, help="TBPTT chunk length")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="Weight decay for 2D weights")
    parser.add_argument("--dropout", type=float, default=0.10, help="Dropout rate")
    parser.add_argument("--hidden", type=int, default=128, help="GRU hidden units")
    parser.add_argument("--head", type=int, default=64, help="Prediction head dimension")
    parser.add_argument("--target-std", type=float, default=0.65, help="Target calibration standard deviation")
    parser.add_argument("--val-seqs", type=int, default=256, help="Held-out validation sequences")
    parser.add_argument("--eval-every", type=int, default=1000, help="Steps between validation evaluations")
    parser.add_argument("--save-dir", type=str, default="artifacts_resgru", help="Output directory")
    parser.add_argument("--submission-dir", type=str, default="submission_resgru", help="Submission folder")
    parser.add_argument("--zip", type=str, default="submission_resgru.zip", help="Output zip filename")
    parser.add_argument("--device", type=str, default="cuda", help="Device (cuda or cpu)")
    parser.add_argument("--smoke", action="store_true", help="Run a quick smoke test on 16 sequences")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint (.pt) to resume from")
    parser.add_argument("--start-epoch", type=int, default=None, help="Epoch to start from (defaults to ckpt['epoch'] + 1)")

    args = parser.parse_args()

    train_resgru(
        train_path=args.train,
        valid_path=args.valid,
        include_valid=args.include_valid,
        epochs=1 if (args.smoke and args.resume is None) else args.epochs,
        batch_size=8 if args.smoke else args.batch_size,
        chunk_len=args.chunk,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        hidden_dim=args.hidden,
        head_dim=args.head,
        target_std=args.target_std,
        n_val_seqs=32 if args.smoke else args.val_seqs,
        eval_every_steps=100 if args.smoke else args.eval_every,
        save_dir=args.save_dir,
        submission_dir=args.submission_dir,
        submission_zip=args.zip,
        device_str=args.device,
        smoke_test=args.smoke,
        resume_from=args.resume,
        start_epoch=args.start_epoch,
    )
