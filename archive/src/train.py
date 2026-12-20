"""
Anti-Overfitting Training Pipeline for ResConnectome.
Designed specifically to bridge the train-test generalization gap:
1. Large sequence pool streaming (e.g. 2,000+ sequences, 1-2 passes to prevent memorization)
2. Input feature jitter augmentation (Gaussian noise N(0, 0.01))
3. High regularization: Dropout = 0.20, Weight Decay = 1e-3
4. Exponential Moving Average (EMA) of weights (decay = 0.995)
5. Robust validation evaluation on 256 held-out sequences
"""

import sys
from pathlib import Path
import time
import argparse
import copy
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import ResConnectome, export_to_onnx
from src.loss import DifferentiableWeightedPearsonLoss
from src.dataset import ParquetSequenceDataset
from utils import GlobalAccumulator, SEQUENCE_LENGTH, WARMUP, FEATURE_COLUMNS, TARGET_COLUMNS, validate_sequence
import pyarrow.parquet as pq


class ModelEMA:
    """Maintains an exponential moving average of model weights for noise-free test predictions."""
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False
        self.decay = decay

    def update(self, model: nn.Module):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)


def evaluate_model(
    model: ResConnectome,
    valid_parquet_path: str,
    n_val_seqs: int = 128,
    batch_size: int = 8,
    device: torch.device = torch.device("cuda"),
) -> dict:
    model.eval()
    parquet = pq.ParquetFile(valid_parquet_path)
    n_groups = min(n_val_seqs, parquet.num_row_groups)
    accumulator = GlobalAccumulator()

    with torch.no_grad():
        for start in range(0, n_groups, batch_size):
            end = min(start + batch_size, n_groups)
            width = end - start
            feat_np = np.empty((width, SEQUENCE_LENGTH, 112), dtype=np.float32)
            targ_np = np.empty((width, SEQUENCE_LENGTH, 2), dtype=np.float32)
            mask_np = np.empty((width, SEQUENCE_LENGTH), dtype=bool)

            for i, group in enumerate(range(start, end)):
                table = parquet.read_row_group(group, use_threads=False)
                seq, need = validate_sequence(table)
                feat_np[i] = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
                targ_np[i] = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS])
                mask_np[i] = table["is_scored"].to_numpy().astype(bool) & need

            feat_t = torch.from_numpy(feat_np).to(device)
            h0 = torch.zeros(1, width, model.hidden_dim, device=device)
            h1 = torch.zeros(1, width, model.hidden_dim, device=device)

            with torch.amp.autocast("cuda"):
                pred_t, _, _ = model(feat_t, h0, h1)

            pred_np = pred_t.float().cpu().numpy()
            for i in range(width):
                accumulator.add(targ_np[i], pred_np[i], mask_np[i])

    res = accumulator.result()
    return res


def train(
    train_path: str = "datasets/train.parquet",
    valid_path: str = "datasets/valid.parquet",
    hidden_dim: int = 128,
    num_layers: int = 2,
    batch_size: int = 4,
    lr: float = 6e-4,
    weight_decay: float = 1e-3,
    dropout: float = 0.20,
    input_noise_std: float = 0.01,
    num_train_seqs: int = 1500,
    num_val_seqs: int = 128,
    epochs: int = 2,
    ema_decay: float = 0.995,
    save_dir: str = "artifacts_models",
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Anti-Overfitting configuration:")
    print(f"  - Training Sequences: {num_train_seqs} (large diverse pool)")
    print(f"  - Epochs: {epochs} (shallow passes to prevent sequence memorization)")
    print(f"  - Dropout: {dropout}")
    print(f"  - Weight Decay: {weight_decay}")
    print(f"  - Input Jitter Noise: {input_noise_std}")
    print(f"  - EMA Decay: {ema_decay}")
    print(f"  - Validation Horizon: {num_val_seqs} sequences")

    # Model with higher dropout
    model = ResConnectome(
        input_dim=112,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        head_dim=64,
        dropout=dropout,
        target_scale=0.65,
    ).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    ema = ModelEMA(model, decay=ema_decay) if ema_decay > 0 else None
    criterion = DifferentiableWeightedPearsonLoss(clip_val=2.0, huber_weight=0.03)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Sample uniformly/randomly across the 10,607 sequences
    total_available_seqs = pq.ParquetFile(train_path).num_row_groups
    sampled_indices = np.random.RandomState(42).choice(
        total_available_seqs,
        size=min(num_train_seqs, total_available_seqs),
        replace=False,
    ).tolist()

    dataset = ParquetSequenceDataset(train_path, indices=sampled_indices)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    print(f"Loaded {len(dataset)} unique training sequences ({len(loader)} batches of {batch_size}).")

    total_steps = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    best_val_wp = -1.0
    best_step_onnx = save_path / "resconnectome_step.onnx"
    best_seq_onnx = save_path / "resconnectome_seq.onnx"

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches = 0
        epoch_start = time.time()

        for batch_i, (feats, targets, masks) in enumerate(loader):
            feats = feats.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

            # Input jitter augmentation (prevents memorization of exact prices/volumes)
            if input_noise_std > 0:
                feats = feats + torch.randn_like(feats) * input_noise_std

            h0 = torch.zeros(1, batch_size, hidden_dim, device=device)
            h1 = torch.zeros(1, batch_size, hidden_dim, device=device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                preds, _, _ = model(feats, h0, h1)
                loss = criterion(preds, targets, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            if ema:
                ema.update(model)

            total_loss += loss.item()
            n_batches += 1

            if (batch_i + 1) % 25 == 0 or (batch_i + 1) == len(loader):
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"Epoch [{epoch}/{epochs}] Batch [{batch_i+1}/{len(loader)}] "
                    f"Loss: {total_loss / n_batches:.5f} (LR: {cur_lr:.2e}, {time.time() - epoch_start:.1f}s)",
                    flush=True,
                )

        # Validation using EMA model (or raw model if EMA disabled)
        eval_net = ema.ema_model if ema else model
        val_res = evaluate_model(eval_net, valid_path, n_val_seqs=num_val_seqs, device=device)
        val_wp = val_res["weighted_pearson"]
        print(
            f"--> Epoch {epoch} Validation ({num_val_seqs} seqs): WP = {val_wp:.6f} (t0: {val_res['t0']:.6f}, t1: {val_res['t1']:.6f})",
            flush=True,
        )

        if val_wp > best_val_wp:
            best_val_wp = val_wp
            torch.save(eval_net.state_dict(), save_path / "best_model.pt")
            # Export to ONNX (on CPU for clean export)
            model_cpu = ResConnectome(
                input_dim=112,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                head_dim=64,
                dropout=0.0,
                target_scale=0.65,
            )
            model_cpu.load_state_dict(eval_net.state_dict())
            export_to_onnx(model_cpu, str(best_step_onnx), str(best_seq_onnx))
            print(f"*** New best robust model saved! WP: {best_val_wp:.6f} ***")

    print(f"\nTraining completed! Best Robust Validation WP: {best_val_wp:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-train-seqs", type=int, default=1500)
    parser.add_argument("--num-val-seqs", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--input-noise", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.995)
    args = parser.parse_args()

    train(
        num_train_seqs=args.num_train_seqs,
        num_val_seqs=args.num_val_seqs,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        weight_decay=args.weight_decay,
        input_noise_std=args.input_noise,
        ema_decay=args.ema_decay,
    )
