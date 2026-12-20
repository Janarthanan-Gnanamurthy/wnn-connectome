"""
Full 10,607-Sequence Training Pipeline for ResConnectome.
Designed for Alfa Connectome 212M-row dataset:
- Streams through all 10,607 sequences from train.parquet
- Mixed precision training on CUDA (RTX 4060)
- Differentiable Weighted Pearson Loss
- Cosine Annealing Learning Rate Schedule
- Exponential Moving Average (EMA) of weights
- Anti-overfitting: input jitter (sigma=0.005), dropout=0.15, weight_decay=1e-3
- Periodic validation on valid.parquet using official GlobalAccumulator
- Automatic checkpointing and ONNX export for submission
- Supports resume via --resume
"""

import sys
from pathlib import Path
import time
import argparse
import copy
import zipfile
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.model import ResConnectome, export_to_onnx
from src.loss import DifferentiableWeightedPearsonLoss
from src.dataset import ParquetSequenceDataset
from utils import GlobalAccumulator, SEQUENCE_LENGTH, WARMUP, FEATURE_COLUMNS, TARGET_COLUMNS, validate_sequence


class ModelEMA:
    """Maintains an exponential moving average of model weights for smooth test predictions."""
    def __init__(self, model: nn.Module, decay: float = 0.998):
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad = False
        self.decay = decay

    def update(self, model: nn.Module):
        with torch.no_grad():
            for ema_param, param in zip(self.ema_model.parameters(), model.parameters()):
                ema_param.data.mul_(self.decay).add_(param.data, alpha=1.0 - self.decay)


def evaluate_model(
    model: nn.Module,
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


def package_submission(step_onnx_path: Path, output_zip_path: Path):
    """Packs the newly exported model and solution.py into a ready-to-upload zip."""
    submission_dir = ROOT / "submission_resconnectome"
    submission_dir.mkdir(parents=True, exist_ok=True)
    target_onnx = submission_dir / "model.onnx"

    import shutil
    shutil.copyfile(str(step_onnx_path), str(target_onnx))

    with zipfile.ZipFile(str(output_zip_path), "w", zipfile.ZIP_DEFLATED) as zipf:
        zipf.write(str(submission_dir / "solution.py"), arcname="solution.py")
        zipf.write(str(target_onnx), arcname="model.onnx")
    print(f"--> Updated submission package: {output_zip_path} ({output_zip_path.stat().st_size:,} bytes)")


def train_full(
    train_path: str = "datasets/train.parquet",
    valid_path: str = "datasets/valid.parquet",
    hidden_dim: int = 128,
    num_layers: int = 2,
    batch_size: int = 4,
    lr: float = 6e-4,
    weight_decay: float = 1e-3,
    dropout: float = 0.15,
    input_noise_std: float = 0.005,
    epochs: int = 2,
    val_check_interval: int = 500,
    n_val_seqs: int = 128,
    save_dir: str = "artifacts_models_full",
    resume: bool = False,
):
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_pq = pq.ParquetFile(train_path)
    total_seqs = train_pq.num_row_groups
    print(f"============================================================")
    print(f" Alfa Connectome: Full Dataset Training")
    print(f" Total Sequences: {total_seqs:,} ({total_seqs * 20_000:,} rows)")
    print(f" Device: {device} ({torch.cuda.get_device_name(0)})")
    print(f" Epochs: {epochs} | Batch Size: {batch_size} | LR: {lr:.1e}")
    print(f" Regularization: Dropout={dropout}, Decay={weight_decay}, Jitter={input_noise_std}")
    print(f"============================================================")

    # Dataset over ALL available sequences
    dataset = ParquetSequenceDataset(train_path, max_sequences=None)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    total_batches = len(loader)

    model = ResConnectome(
        input_dim=112,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        head_dim=64,
        dropout=dropout,
        target_scale=0.65,
    ).to(device)

    ema = ModelEMA(model, decay=0.998)
    criterion = DifferentiableWeightedPearsonLoss(clip_val=2.0, huber_weight=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    total_training_steps = epochs * total_batches
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_training_steps, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda")

    start_epoch = 1
    global_step = 0
    best_val_wp = -1.0
    latest_ckpt_path = save_path / "checkpoint_latest.pt"
    best_model_path = save_path / "best_model.pt"
    best_step_onnx = save_path / "resconnectome_full_step.onnx"
    best_seq_onnx = save_path / "resconnectome_full_seq.onnx"
    final_zip_path = ROOT / "submission_resconnectome.zip"

    if resume and latest_ckpt_path.exists():
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        ema.ema_model.load_state_dict(ckpt["ema"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"]
        global_step = ckpt["global_step"]
        best_val_wp = ckpt.get("best_val_wp", -1.0)
        print(f"--> Resumed training from Epoch {start_epoch}, Step {global_step} (Best WP: {best_val_wp:.6f})")

    for epoch in range(start_epoch, epochs + 1):
        model.train()
        total_loss = 0.0
        n_loss_batches = 0
        epoch_start_time = time.time()
        print(f"\n--- Starting Epoch {epoch}/{epochs} ({total_batches} batches of {batch_size}) ---")

        for batch_i, (feats, targets, masks) in enumerate(loader):
            feats = feats.to(device)
            targets = targets.to(device)
            masks = masks.to(device)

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
            ema.update(model)

            total_loss += loss.item()
            n_loss_batches += 1
            global_step += 1

            # Progress log every 50 batches
            if (batch_i + 1) % 50 == 0 or (batch_i + 1) == total_batches:
                elapsed = time.time() - epoch_start_time
                batches_done = batch_i + 1
                rate = batches_done / elapsed
                remaining_s = (total_batches - batches_done) / rate
                cur_lr = scheduler.get_last_lr()[0]
                seqs_processed = (batch_i + 1) * batch_size
                print(
                    f"Epoch [{epoch}/{epochs}] "
                    f"Seq [{seqs_processed:,}/{total_seqs:,}] "
                    f"Loss: {total_loss / n_loss_batches:.5f} "
                    f"| LR: {cur_lr:.2e} "
                    f"| Rate: {rate * batch_size:.1f} seq/s "
                    f"| ETA: {remaining_s / 60:.1f}m",
                    flush=True,
                )

            # Periodic Validation Checkpoint
            if (batch_i + 1) % val_check_interval == 0 or (batch_i + 1) == total_batches:
                val_start_time = time.time()
                val_res = evaluate_model(ema.ema_model, valid_path, n_val_seqs=n_val_seqs, device=device)
                val_wp = val_res["weighted_pearson"]
                val_time = time.time() - val_start_time
                print(
                    f"\n>>> [Validation Step {global_step}] ({val_time:.1f}s) "
                    f"Global WP: {val_wp:.6f} (t0: {val_res['t0']:.6f}, t1: {val_res['t1']:.6f})",
                    flush=True,
                )

                # Save latest checkpoint for resumption
                torch.save(
                    {
                        "model": model.state_dict(),
                        "ema": ema.ema_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "scaler": scaler.state_dict(),
                        "epoch": epoch,
                        "global_step": global_step,
                        "best_val_wp": best_val_wp,
                    },
                    latest_ckpt_path,
                )

                if val_wp > best_val_wp:
                    best_val_wp = val_wp
                    torch.save(ema.ema_model.state_dict(), best_model_path)

                    # Export best model to ONNX on CPU
                    model_cpu = ResConnectome(
                        input_dim=112,
                        hidden_dim=hidden_dim,
                        num_layers=num_layers,
                        head_dim=64,
                        dropout=0.0,
                        target_scale=0.65,
                    )
                    model_cpu.load_state_dict(ema.ema_model.state_dict())
                    export_to_onnx(model_cpu, str(best_step_onnx), str(best_seq_onnx))
                    package_submission(best_step_onnx, final_zip_path)
                    print(f"*** NEW BEST VALIDATION WP: {best_val_wp:.6f} - Submission Zip Updated! ***\n")

    print(f"\n============================================================")
    print(f" Training Complete! Best Global WP across all data: {best_val_wp:.6f}")
    print(f" Final submission zip ready at: {final_zip_path}")
    print(f"============================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--val-interval", type=int, default=500)
    parser.add_argument("--val-seqs", type=int, default=128)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    train_full(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        val_check_interval=args.val_interval,
        n_val_seqs=args.val_seqs,
        resume=args.resume,
    )
