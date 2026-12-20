"""
Training and ONNX Export for Partitioned ResConnectomeGRU (v2).

Key Architectural & Diagnostic Fixes:
1. Partitioned Group Projections:
   - Dedicated representational channels for Instrument 0 (52 -> 56),
     Instrument 1 (52 -> 56), and Auxiliary features (8 -> 16), totaling 128 channels.
   - Prevents Instrument 0 features from starving Instrument 1 capacity.
2. Dual Dedicated Prediction Heads:
   - head_t0 (128 -> head_dim -> 1) and head_t1 (128 -> head_dim -> 1).
   - Allows each asset to model its idiosyncratic microstructure independently.
3. Target-Balanced Weighted MSE Loss:
   - Evaluates weighted MSE separately for t0 and t1, balancing gradient updates 50/50.
4. Independent Target Calibration:
   - Discovers optimal scale factors tau_0 and tau_1 separately for each head.
5. Strict Competition Constraint Adherence:
   - 2-layer hidden state contract (hidden_0, hidden_1).
   - Single ONNX session execution with sub-80 microsecond latency (~32 min total test set).
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass
from pathlib import Path
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple
import zipfile

import functools
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Sampler

print = functools.partial(print, flush=True)

# Ensure project root is importable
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
# 1. Neural Network Architecture
# ==============================================================================

class PreNormGRUBlock(nn.Module):
    """Residual Pre-Norm GRU Block with cuDNN acceleration and skip connection."""
    def __init__(self, hidden_dim: int = 128, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if torch.is_grad_enabled():
            self.gru.flatten_parameters()
        x_norm = self.norm(x)
        out, h_next = self.gru(x_norm, h)
        return x + self.drop(out), h_next


class PartitionedResConnectomeGRU(nn.Module):
    """
    Partitioned Residual GRU with LayerNorm and Dual Output Heads.
    Maintains 2-layer hidden state contract while isolating instrument capacity.
    """
    def __init__(
        self,
        input_dim: int = 112,
        hidden_dim: int = 128,
        head_dim: int = 48,
        dropout: float = 0.10,
    ):
        super().__init__()
        assert hidden_dim == 128, "hidden_dim=128 matches 56 + 56 + 16 projection layout"
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.dropout = dropout

        # 1. Partitioned Group Projections
        # i0 features: indices 0..51 (52 cols) -> 56 dims
        # i1 features: indices 52..103 (52 cols) -> 56 dims
        # aux features: indices 104..111 (8 cols) -> 16 dims
        self.proj_i0 = nn.Linear(52, 56)
        self.proj_i1 = nn.Linear(52, 56)
        self.proj_aux = nn.Linear(8, 16)
        self.input_norm = nn.LayerNorm(hidden_dim)

        # 2. Residual Pre-Norm GRU Blocks (2 layers)
        self.blocks = nn.ModuleList([
            PreNormGRUBlock(hidden_dim, dropout=dropout),
            PreNormGRUBlock(hidden_dim, dropout=dropout),
        ])

        # 3. Output LayerNorm
        self.out_norm = nn.LayerNorm(hidden_dim)

        # 4. Dual Specialized Prediction Heads
        self.head_t0 = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 1),
        )
        self.head_t1 = nn.Sequential(
            nn.Linear(hidden_dim, head_dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(head_dim, 1),
        )

    def flatten_parameters(self):
        """Ensures GRU weights are contiguous in GPU memory for cuDNN."""
        for block in self.blocks:
            block.gru.flatten_parameters()

    def get_parameter_groups(self, weight_decay: float = 1e-2) -> List[Dict]:
        """Separates 2D weight tensors from biases and LayerNorm parameters."""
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
        if self.training:
            self.flatten_parameters()

        # Partitioned feature projections
        x0 = features[..., :52]
        x1 = features[..., 52:104]
        xa = features[..., 104:]
        h = torch.cat([self.proj_i0(x0), self.proj_i1(x1), self.proj_aux(xa)], dim=-1)
        h = self.input_norm(h)

        # Recurrent residual blocks
        h, next_h0 = self.blocks[0](h, hidden_0)
        h, next_h1 = self.blocks[1](h, hidden_1)

        # Dual prediction heads
        feat = self.out_norm(h)
        p0 = self.head_t0(feat)
        p1 = self.head_t1(feat)
        pred = torch.cat([p0, p1], dim=-1)
        return pred, next_h0, next_h1


def export_partitioned_onnx(
    model: PartitionedResConnectomeGRU,
    step_path: str | Path,
    seq_path: Optional[str | Path] = None,
):
    """Exports model to ONNX with zero dropout."""
    model_cpu = copy.deepcopy(model).cpu().eval()

    # Step ONNX (1x1x112 for competition predict callback)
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

    # Sequence ONNX for local evaluation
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
# 2. Dataset and Sequence Streaming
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Caches held-out validation sequences into contiguous memory."""
    pf = pq.ParquetFile(str(valid_parquet_path))
    total_groups = pf.num_row_groups
    n_take = min(n_seqs, total_groups)

    rng = np.random.RandomState(seed)
    chosen_groups = sorted(rng.choice(total_groups, size=n_take, replace=False).tolist())

    feats = np.empty((n_take, SEQUENCE_LENGTH, 112), dtype=np.float32)
    targs = np.empty((n_take, SEQUENCE_LENGTH, 2), dtype=np.float32)
    masks = np.empty((n_take, SEQUENCE_LENGTH), dtype=bool)

    for i, g in enumerate(chosen_groups):
        f, t, m = read_sequence(pf, g, with_scored=True)
        feats[i] = f
        targs[i] = t
        masks[i] = m

    return feats, targs, masks, chosen_groups


class StreamSequenceDataset(Dataset):
    """Memory-efficient streaming dataset from parquet row groups."""
    def __init__(self, items: List[Tuple[int, int]], parquet_paths: List[str | Path]):
        self.items = items
        self.parquet_paths = [str(p) for p in parquet_paths]
        self._pfs: Dict[int, pq.ParquetFile] = {}

    def _get_pf(self, path_idx: int) -> pq.ParquetFile:
        if path_idx not in self._pfs:
            self._pfs[path_idx] = pq.ParquetFile(self.parquet_paths[path_idx])
        return self._pfs[path_idx]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        path_idx, group_idx = self.items[idx]
        pf = self._get_pf(path_idx)
        feats, targs, _ = read_sequence(pf, group_idx, with_scored=False)
        return feats, targs


class EpochSampler(Sampler):
    """Deterministic per-epoch shuffling."""
    def __init__(self, data_size: int, seed: int = 42, epoch: int = 1):
        self.data_size = data_size
        self.seed = seed
        self.epoch = epoch

    def __iter__(self):
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch * 10007)
        indices = torch.randperm(self.data_size, generator=g).tolist()
        return iter(indices)

    def __len__(self) -> int:
        return self.data_size


# ==============================================================================
# 3. Balanced Loss and Model EMA
# ==============================================================================

def balanced_weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Weighted MSE balanced 50/50 across both targets:
    loss = 0.5 * loss(t0) + 0.5 * loss(t1)
    """
    y = target.clamp(-2.0, 2.0)
    m = mask.unsqueeze(-1).float()
    w = y.abs() * m
    diff_sq = (pred - y) ** 2

    w0 = w[..., 0].sum().clamp_min(eps)
    w1 = w[..., 1].sum().clamp_min(eps)
    loss0 = (w[..., 0] * diff_sq[..., 0]).sum() / w0
    loss1 = (w[..., 1] * diff_sq[..., 1]).sum() / w1
    return 0.5 * (loss0 + loss1)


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
# 4. Evaluation and Independent Head Calibration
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
    """Evaluates validation sequences using the official GlobalAccumulator."""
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


def calibrate_dual_heads(
    model: PartitionedResConnectomeGRU,
    preds_scored: np.ndarray,
    targs_scored: np.ndarray,
    tune_target_std: bool = True,
) -> Tuple[PartitionedResConnectomeGRU, Dict[str, float]]:
    """
    Calibrates head_t0[3] and head_t1[3] independently to find the optimal
    scaling tau_0 and tau_1 for maximum Weighted Pearson correlation.
    Folds the affine parameters directly into linear weights and biases.
    """
    mu_0, std_0 = float(preds_scored[:, 0].mean()), float(preds_scored[:, 0].std())
    mu_1, std_1 = float(preds_scored[:, 1].mean()), float(preds_scored[:, 1].std())

    candidates = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80] if tune_target_std else [0.65]

    # 1. Optimize tau_0 for target 0
    best_tau_0 = 0.65
    best_w0 = -1.0
    for tau in candidates:
        a0 = tau / max(std_0, 1e-6)
        b0 = -mu_0 * a0
        p_c0 = preds_scored[:, 0] * a0 + b0
        w0 = weighted_pearson(targs_scored[:, 0], p_c0)
        if w0 > best_w0:
            best_w0 = w0
            best_tau_0 = tau

    # 2. Optimize tau_1 for target 1
    best_tau_1 = 0.65
    best_w1 = -1.0
    for tau in candidates:
        a1 = tau / max(std_1, 1e-6)
        b1 = -mu_1 * a1
        p_c1 = preds_scored[:, 1] * a1 + b1
        w1 = weighted_pearson(targs_scored[:, 1], p_c1)
        if w1 > best_w1:
            best_w1 = w1
            best_tau_1 = tau

    alpha_0 = best_tau_0 / max(std_0, 1e-6)
    alpha_1 = best_tau_1 / max(std_1, 1e-6)
    beta_0 = -mu_0 * alpha_0
    beta_1 = -mu_1 * alpha_1

    cal_model = copy.deepcopy(model)

    with torch.no_grad():
        lin0 = cal_model.head_t0[3] # nn.Linear(head_dim, 1)
        lin0.weight.data *= alpha_0
        lin0.bias.data = lin0.bias.data * alpha_0 + beta_0

        lin1 = cal_model.head_t1[3] # nn.Linear(head_dim, 1)
        lin1.weight.data *= alpha_1
        lin1.bias.data = lin1.bias.data * alpha_1 + beta_1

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
        "best_tau_0": best_tau_0,
        "best_tau_1": best_tau_1,
        "alpha_0": alpha_0,
        "alpha_1": alpha_1,
        "beta_0": beta_0,
        "beta_1": beta_1,
        "w0_cal": w0_cal,
        "w1_cal": w1_cal,
        "wp_cal": wp_cal,
    }
    return cal_model, stats


# ==============================================================================
# 5. Submission Artifact Creation
# ==============================================================================

def create_solution_file(submission_dir: Path):
    """Generates competition-compliant solution.py."""
    solution_code = '''"""
Self-contained submission solution using PartitionedResConnectomeGRU ONNX model.
"""
from pathlib import Path
import numpy as np
import onnxruntime as ort

class PredictionModel:
    def __init__(self):
        model_path = Path(__file__).resolve().parent / "model.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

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
    """Packages model.onnx and solution.py into a submission zip."""
    submission_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = submission_dir / "model.onnx"
    shutil.copyfile(str(cal_step_onnx_path), str(target_onnx))
    create_solution_file(submission_dir)

    with zipfile.ZipFile(str(output_zip_path), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(str(submission_dir / "solution.py"), arcname="solution.py")
        z.write(str(target_onnx), arcname="model.onnx")


def verify_onnx_parity_and_latency(
    model: PartitionedResConnectomeGRU,
    onnx_path: Path,
    n_steps: int = 500,
) -> Tuple[float, float]:
    """Verifies PyTorch vs. ONNX parity and measures single-step CPU latency."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    session = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    model.eval()
    x = torch.randn(1, 1, 112)
    h0 = torch.zeros(1, 1, 128)
    h1 = torch.zeros(1, 1, 128)

    with torch.no_grad():
        py_pred, py_nh0, py_nh1 = model(x, h0, h1)

    ox_pred, ox_nh0, ox_nh1 = session.run(
        None,
        {
            "features": x.numpy(),
            "hidden_0": h0.numpy(),
            "hidden_1": h1.numpy(),
        },
    )

    max_diff = float(np.max(np.abs(py_pred.numpy() - ox_pred)))

    # Warmup
    for _ in range(50):
        session.run(None, {"features": x.numpy(), "hidden_0": h0.numpy(), "hidden_1": h1.numpy()})

    # Benchmark
    t0 = time.perf_counter()
    for _ in range(n_steps):
        session.run(None, {"features": x.numpy(), "hidden_0": h0.numpy(), "hidden_1": h1.numpy()})
    dt = (time.perf_counter() - t0) / n_steps * 1e6

    return max_diff, dt


# ==============================================================================
# 6. Main Training Orchestration
# ==============================================================================

def train_partitioned_resgru(
    train_path: str | Path = "datasets/train.parquet",
    valid_path: str | Path = "datasets/valid.parquet",
    artifacts_dir: str | Path = "artifacts_resgru_v2",
    submission_dir: str | Path = "submission_resgru_v2",
    zip_path: str | Path = "submission_resgru_v2.zip",
    epochs: int = 3,
    batch_size: int = 16,
    chunk_len: int = 1000,
    lr: float = 3e-4,
    weight_decay: float = 1e-2,
    dropout: float = 0.10,
    n_val_seqs: int = 256,
    include_valid: bool = True,
    smoke_test: bool = False,
):
    art_dir = Path(artifacts_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Alfa Connectome: Training Partitioned ResConnectomeGRU (v2)")
    print(f" Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    print(f" Artifacts directory: {art_dir.resolve()}")
    print(f" Train include valid: {include_valid}")
    print("=" * 70)

    # 1. Cache validation data
    print(f"\nCaching {n_val_seqs} held-out validation sequences...")
    t_val_start = time.time()
    val_feats, val_targs, val_masks, held_out_groups = load_cached_validation(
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
    model = PartitionedResConnectomeGRU(
        input_dim=112,
        hidden_dim=128,
        head_dim=48,
        dropout=dropout,
    ).to(device)
    print(f"PartitionedResConnectomeGRU parameters: {sum(p.numel() for p in model.parameters()):,}")

    param_groups = model.get_parameter_groups(weight_decay=weight_decay)
    optimizer = torch.optim.AdamW(param_groups, lr=lr)

    chunks_per_seq = SEQUENCE_LENGTH // chunk_len
    batches_per_epoch = len(dataset) // batch_size
    total_steps = epochs * batches_per_epoch * chunks_per_seq

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))
    ema = ModelEMA(model, decay=0.999)

    print(f"\nTraining schedule:")
    print(f"  Batches / epoch: {batches_per_epoch} (batch_size={batch_size})")
    print(f"  TBPTT chunks / seq: {chunks_per_seq} (chunk_len={chunk_len})")
    print(f"  Total optimizer steps: {total_steps:,}")

    # Initial evaluation
    raw_res, _, _ = evaluate_model(model, val_feats, val_targs, val_masks, batch_size=8, device=device)
    print(f"Initial untrained score: WP = {raw_res['weighted_pearson']:.6f} (t0: {raw_res['t0']:.6f}, t1: {raw_res['t1']:.6f})")

    global_step = 0
    best_val_wp = -1.0
    best_cal_wp = -1.0
    need_mask = (torch.arange(SEQUENCE_LENGTH) >= WARMUP).to(device)

    for epoch in range(1, epochs + 1):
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

            h0 = torch.zeros(1, B, 128, device=device)
            h1 = torch.zeros(1, B, 128, device=device)

            for chunk_idx in range(chunks_per_seq):
                s = chunk_idx * chunk_len
                e = s + chunk_len

                x_chunk = feats_b[:, s:e]
                y_chunk = targs_b[:, s:e]
                m_chunk = need_mask[s:e].unsqueeze(0).expand(B, -1)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pred_chunk, next_h0, next_h1 = model(x_chunk, h0, h1)
                    loss = balanced_weighted_mse_loss(pred_chunk, y_chunk, m_chunk)

                scaler.scale(loss).backward()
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

                epoch_loss += float(loss.item())
                n_loss_updates += 1

                h0 = next_h0.detach()
                h1 = next_h1.detach()

            if (batch_i + 1) % 50 == 0 or (batch_i + 1) == batches_per_epoch:
                avg_l = epoch_loss / max(n_loss_updates, 1)
                elapsed = time.time() - t_epoch_start
                rate = (batch_i + 1) / max(elapsed, 1e-3)
                print(
                    f"Epoch {epoch}/{epochs} | Batch {batch_i + 1}/{batches_per_epoch} "
                    f"({rate:.1f} batch/s) | Balanced WMSE: {avg_l:.5f} | LR: {scheduler.get_last_lr()[0]:.2e}"
                )

        # Post-epoch evaluation on EMA model
        print(f"\n--- Epoch {epoch} Evaluation on Held-Out Validation ({len(val_feats)} seqs) ---")
        val_res, preds_sc, targs_sc = evaluate_model(
            ema.model, val_feats, val_targs, val_masks, batch_size=8, device=device
        )
        print(f"Raw EMA WP: {val_res['weighted_pearson']:.6f} (t0: {val_res['t0']:.6f}, t1: {val_res['t1']:.6f})")

        # Independent Head Calibration
        cal_model, cal_stats = calibrate_dual_heads(ema.model, preds_sc, targs_sc)
        print(
            f"Calibrated WP: {cal_stats['wp_cal']:.6f} "
            f"(t0: {cal_stats['w0_cal']:.6f} [tau_0={cal_stats['best_tau_0']:.2f}], "
            f"t1: {cal_stats['w1_cal']:.6f} [tau_1={cal_stats['best_tau_1']:.2f}])"
        )

        # Checkpoint if best
        if cal_stats["wp_cal"] > best_cal_wp:
            best_cal_wp = cal_stats["wp_cal"]
            best_val_wp = val_res["weighted_pearson"]
            ckpt_path = art_dir / "resgru_v2_best_checkpoint.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model": ema.model.state_dict(),
                    "cal_model": cal_model.state_dict(),
                    "val_res": val_res,
                    "cal_stats": cal_stats,
                },
                ckpt_path,
            )
            print(f"Saved new best checkpoint -> {ckpt_path.name}")

            # Export ONNX
            export_partitioned_onnx(
                cal_model,
                art_dir / "resgru_v2_step.onnx",
                art_dir / "resgru_v2_seq.onnx",
            )
            print("Exported calibrated ONNX models.")

    # 4. Final Verification and Packaging
    print("\n" + "=" * 70)
    print(" Packaging & Validating Submission")
    print("=" * 70)

    best_ckpt = torch.load(art_dir / "resgru_v2_best_checkpoint.pt", map_location="cpu")
    best_cal_model = PartitionedResConnectomeGRU(dropout=0.0)
    best_cal_model.load_state_dict(best_ckpt["cal_model"])

    step_onnx = art_dir / "resgru_v2_step.onnx"
    max_diff, latency_us = verify_onnx_parity_and_latency(best_cal_model, step_onnx, n_steps=500)
    est_total_mins = latency_us * 25.6e6 / 1e6 / 60.0

    print(f"ONNX vs. PyTorch Maximum Discrepancy: {max_diff:.8f}")
    print(f"Single-step Inference Latency: {latency_us:.2f} microseconds / step")
    print(f"Estimated Test Set (25.6M steps) Runtime: {est_total_mins:.1f} minutes")
    assert est_total_mins < 55.0, f"Runtime {est_total_mins:.1f}m violates 60-minute limit!"

    package_submission(step_onnx, Path(submission_dir), Path(zip_path))
    print(f"Successfully packaged -> {Path(zip_path).resolve()}")
    print("=" * 70)
    print(f"Final Best Calibrated WP: {best_ckpt['cal_stats']['wp_cal']:.6f}")
    print(f"  t0: {best_ckpt['cal_stats']['w0_cal']:.6f} | t1: {best_ckpt['cal_stats']['w1_cal']:.6f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Train Partitioned ResConnectomeGRU (v2)")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk-len", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--n-val-seqs", type=int, default=256)
    parser.add_argument("--include-valid", action="store_true", default=True)
    parser.add_argument("--no-include-valid", dest="include_valid", action="store_false")
    parser.add_argument("--smoke-test", action="store_true", default=False)
    args = parser.parse_args()

    train_partitioned_resgru(
        epochs=args.epochs,
        batch_size=args.batch_size,
        chunk_len=args.chunk_len,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        n_val_seqs=args.n_val_seqs,
        include_valid=args.include_valid,
        smoke_test=args.smoke_test,
    )


if __name__ == "__main__":
    main()
