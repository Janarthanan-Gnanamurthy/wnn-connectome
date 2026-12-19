"""
Comprehensive Empirical Diagnostics & Visualization for Alfa Connectome Models.

Analyzes the trained ResConnectomeGRU and Baseline models to uncover:
1. Time-series tracking: Micro-level prediction dynamics vs. actual market returns.
2. Temporal trajectory analysis: Model performance across the 20,000-step recurrent lifetime.
3. Warm-up behavior: Hidden state norm stabilization over steps 0 to 500.
4. Error & Regime breakdown: Performance across small vs. large return movements.
5. Feature importance & attribution: Gradient saliency across all 112 market features.
6. Lag / Lead analysis: Cross-correlation between predictions and targets.
"""

from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn

# Add root directory to sys.path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.train_resgru import ResConnectomeGRU
from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    GlobalAccumulator,
    validate_sequence,
    weighted_pearson,
)

# Set high-resolution matplotlib styling
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8
plt.rcParams["grid.color"] = "#e0e0e0"
plt.rcParams["grid.linestyle"] = "--"
plt.rcParams["grid.alpha"] = 0.6


def load_model(checkpoint_path: str | Path, device: torch.device) -> ResConnectomeGRU:
    """Loads trained calibrated ResConnectomeGRU model."""
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = ResConnectomeGRU(dropout=0.0)
    state = ckpt.get("cal_model", ckpt.get("model", ckpt))
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_sample_sequences(
    parquet_path: str | Path,
    n_seqs: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Loads sample validation sequences with all 112 features and targets."""
    pf = pq.ParquetFile(str(parquet_path))
    n_load = min(n_seqs, pf.num_row_groups)
    feats = np.empty((n_load, SEQUENCE_LENGTH, 112), dtype=np.float32)
    targs = np.empty((n_load, SEQUENCE_LENGTH, 2), dtype=np.float32)
    masks = np.empty((n_load, SEQUENCE_LENGTH), dtype=bool)

    need = np.arange(SEQUENCE_LENGTH) >= WARMUP
    for i in range(n_load):
        table = pf.read_row_group(i, use_threads=False)
        _, need_pred = validate_sequence(table)
        feats[i] = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS])
        targs[i] = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS])
        masks[i] = table["is_scored"].to_numpy().astype(bool) & need

    return feats, targs, masks


# ==============================================================================
# Diagnostic 1: Time Series & Microstructure Dynamics
# ==============================================================================

def plot_time_series_tracking(
    targets: np.ndarray,
    preds: np.ndarray,
    output_path: Path,
    seq_idx: int = 0,
):
    """Plots full 20,000 steps and a zoomed micro-window for both instruments."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor("#ffffff")

    # Target 0 - Full
    axes[0, 0].plot(targets[seq_idx, WARMUP:, 0], label="Target t0 (Actual)", color="#1f77b4", alpha=0.6, lw=0.8)
    axes[0, 0].plot(preds[seq_idx, WARMUP:, 0], label="Prediction p0", color="#ff7f0e", alpha=0.85, lw=0.9)
    axes[0, 0].set_title(f"Target 0 (Full Sequence: Steps {WARMUP} to {SEQUENCE_LENGTH:,})", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Clipped Return [-2, 2]")
    axes[0, 0].grid(True)
    axes[0, 0].legend(loc="upper right", framealpha=0.9)

    # Target 0 - Zoomed Micro Window
    zoom_start, zoom_end = 1200, 1600
    axes[0, 1].plot(np.arange(zoom_start, zoom_end), targets[seq_idx, zoom_start:zoom_end, 0], label="Actual t0", color="#1f77b4", marker="o", markersize=2.5, lw=1.2)
    axes[0, 1].plot(np.arange(zoom_start, zoom_end), preds[seq_idx, zoom_start:zoom_end, 0], label="Prediction p0", color="#ff7f0e", marker="x", markersize=2.5, lw=1.2)
    axes[0, 1].set_title(f"Target 0 Micro-Structure Tracking (Steps {zoom_start} to {zoom_end})", fontsize=11, fontweight="bold")
    axes[0, 1].grid(True)
    axes[0, 1].legend(loc="upper right", framealpha=0.9)

    # Target 1 - Full
    axes[1, 0].plot(targets[seq_idx, WARMUP:, 1], label="Target t1 (Actual)", color="#2ca02c", alpha=0.6, lw=0.8)
    axes[1, 0].plot(preds[seq_idx, WARMUP:, 1], label="Prediction p1", color="#d62728", alpha=0.85, lw=0.9)
    axes[1, 0].set_title(f"Target 1 (Full Sequence: Steps {WARMUP} to {SEQUENCE_LENGTH:,})", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Sequence Step")
    axes[1, 0].set_ylabel("Clipped Return [-2, 2]")
    axes[1, 0].grid(True)
    axes[1, 0].legend(loc="upper right", framealpha=0.9)

    # Target 1 - Zoomed Micro Window
    axes[1, 1].plot(np.arange(zoom_start, zoom_end), targets[seq_idx, zoom_start:zoom_end, 1], label="Actual t1", color="#2ca02c", marker="o", markersize=2.5, lw=1.2)
    axes[1, 1].plot(np.arange(zoom_start, zoom_end), preds[seq_idx, zoom_start:zoom_end, 1], label="Prediction p1", color="#d62728", marker="x", markersize=2.5, lw=1.2)
    axes[1, 1].set_title(f"Target 1 Micro-Structure Tracking (Steps {zoom_start} to {zoom_end})", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Sequence Step")
    axes[1, 1].grid(True)
    axes[1, 1].legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")


# ==============================================================================
# Diagnostic 2: Trajectory Lifetime Correlation (Decay / Drift Analysis)
# ==============================================================================

def plot_trajectory_correlation(
    targets: np.ndarray,
    preds: np.ndarray,
    masks: np.ndarray,
    output_path: Path,
):
    """Computes Weighted Pearson correlation in slices across the 20,000 steps."""
    chunk_size = 1000
    n_chunks = SEQUENCE_LENGTH // chunk_size
    step_centers = []
    wp_t0 = []
    wp_t1 = []
    wp_overall = []

    B = targets.shape[0]
    for c in range(n_chunks):
        s = c * chunk_size
        e = s + chunk_size
        step_centers.append((s + e) / 2)

        # Gather all scored points across all sequences in this temporal slice
        chunk_targets = []
        chunk_preds = []
        for i in range(B):
            m = masks[i, s:e]
            if m.any():
                chunk_targets.append(targets[i, s:e][m])
                chunk_preds.append(preds[i, s:e][m])

        if chunk_targets:
            c_t = np.concatenate(chunk_targets, axis=0)
            c_p = np.concatenate(chunk_preds, axis=0)
            w0 = weighted_pearson(c_t[:, 0], c_p[:, 0])
            w1 = weighted_pearson(c_t[:, 1], c_p[:, 1])
            wp_t0.append(w0)
            wp_t1.append(w1)
            wp_overall.append((w0 + w1) / 2.0)
        else:
            wp_t0.append(np.nan)
            wp_t1.append(np.nan)
            wp_overall.append(np.nan)

    plt.figure(figsize=(12, 6), dpi=150)
    plt.plot(step_centers, wp_overall, color="#6a0dad", lw=2.5, marker="s", label="Overall WP (Combined)")
    plt.plot(step_centers, wp_t0, color="#1f77b4", lw=1.5, marker="o", label="Target 0 (t0)")
    plt.plot(step_centers, wp_t1, color="#2ca02c", lw=1.5, marker="^", label="Target 1 (t1)")

    plt.axvline(x=WARMUP, color="red", linestyle=":", label="Warm-Up Boundary (Step 98)")
    plt.title("Model Correlation Consistency Across Sequence Lifetime (0 to 20,000 Steps)", fontsize=13, fontweight="bold")
    plt.xlabel("Step in Sequence", fontsize=11)
    plt.ylabel("Weighted Pearson Correlation", fontsize=11)
    plt.ylim(min(wp_overall) - 0.05, max(wp_overall) + 0.05)
    plt.grid(True)
    plt.legend(loc="lower right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    return step_centers, wp_overall


# ==============================================================================
# Diagnostic 3: Error, Residuals & Return Regime Stratification
# ==============================================================================

def plot_error_and_regimes(
    targets: np.ndarray,
    preds: np.ndarray,
    masks: np.ndarray,
    output_path: Path,
):
    """Analyzes residual distribution and performance breakdown across return regimes."""
    y_scored = np.concatenate([targets[i][masks[i]] for i in range(len(targets))], axis=0)
    p_scored = np.concatenate([preds[i][masks[i]] for i in range(len(preds))], axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)

    # 1. Target vs Prediction Scatter / 2D Density
    axes[0].scatter(y_scored[::10, 0], p_scored[::10, 0], alpha=0.15, s=6, color="#1f77b4", label="t0 samples")
    axes[0].scatter(y_scored[::10, 1], p_scored[::10, 1], alpha=0.15, s=6, color="#2ca02c", label="t1 samples")
    axes[0].plot([-2, 2], [-2, 2], color="black", linestyle="--", lw=1.5, label="Perfect 1:1 Line")
    axes[0].set_xlim(-2.2, 2.2)
    axes[0].set_ylim(-2.2, 2.2)
    axes[0].set_title("Target vs. Prediction Scatter", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Actual Return (Clipped)")
    axes[0].set_ylabel("Predicted Return")
    axes[0].grid(True)
    axes[0].legend(loc="upper left")

    # 2. Residual Histogram
    res_0 = p_scored[:, 0] - y_scored[:, 0]
    res_1 = p_scored[:, 1] - y_scored[:, 1]
    axes[1].hist(res_0, bins=80, range=(-2.5, 2.5), alpha=0.6, color="#1f77b4", density=True, label=f"t0 Res (std={res_0.std():.3f})")
    axes[1].hist(res_1, bins=80, range=(-2.5, 2.5), alpha=0.6, color="#2ca02c", density=True, label=f"t1 Res (std={res_1.std():.3f})")
    axes[1].set_title("Residual Error Distribution (Pred - Target)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Residual Error")
    axes[1].set_ylabel("Density")
    axes[1].grid(True)
    axes[1].legend(loc="upper right")

    # 3. Performance Stratified by Return Magnitude
    bins = [0.0, 0.3, 0.7, 1.2, 2.01]
    bin_labels = ["Small (|y|<0.3)", "Medium (0.3-0.7)", "Large (0.7-1.2)", "Extreme (>1.2)"]
    wp_by_bin_0 = []
    wp_by_bin_1 = []

    for b_idx in range(len(bins) - 1):
        low, high = bins[b_idx], bins[b_idx + 1]
        m0 = (np.abs(y_scored[:, 0]) >= low) & (np.abs(y_scored[:, 0]) < high)
        m1 = (np.abs(y_scored[:, 1]) >= low) & (np.abs(y_scored[:, 1]) < high)
        wp_by_bin_0.append(weighted_pearson(y_scored[m0, 0], p_scored[m0, 0]))
        wp_by_bin_1.append(weighted_pearson(y_scored[m1, 1], p_scored[m1, 1]))

    x_pos = np.arange(len(bin_labels))
    width = 0.35
    axes[2].bar(x_pos - width/2, wp_by_bin_0, width, label="t0 WP", color="#1f77b4")
    axes[2].bar(x_pos + width/2, wp_by_bin_1, width, label="t1 WP", color="#2ca02c")
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(bin_labels, rotation=15, ha="right")
    axes[2].set_title("Correlation by Return Volatility Regime", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("Weighted Pearson Correlation")
    axes[2].grid(True, axis="y")
    axes[2].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    return dict(zip(bin_labels, np.mean([wp_by_bin_0, wp_by_bin_1], axis=0)))


# ==============================================================================
# Diagnostic 4: Feature Importance via Saliency Attribution
# ==============================================================================

def compute_feature_attribution(
    model: ResConnectomeGRU,
    feats: np.ndarray,
    output_path: Path,
    device: torch.device,
) -> Dict[str, float]:
    """Computes gradient saliency across all 112 features and groups them."""
    # cuDNN requires train mode for RNN backward pass
    model.train()
    B = min(feats.shape[0], 8)
    sample_x = torch.from_numpy(feats[:B]).to(device).float().requires_grad_(True)
    h0 = torch.zeros(1, B, model.hidden_dim, device=device)
    h1 = torch.zeros(1, B, model.hidden_dim, device=device)

    preds, _, _ = model(sample_x, h0, h1)
    # Sum both target outputs
    loss = preds.sum()
    loss.backward()

    # Saliency magnitude: mean absolute gradient per feature
    grad_abs = sample_x.grad.abs().mean(dim=(0, 1)).cpu().numpy() # (112,)
    model.eval()

    # Categorize features
    groups = {
        "i0 Prices (p)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i0_p" in c],
        "i0 Volumes (v)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i0_v" in c],
        "i0 Delta-P (dp)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i0_dp" in c],
        "i0 Delta-V (dv)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i0_dv" in c],
        "i1 Prices (p)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i1_p" in c],
        "i1 Volumes (v)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i1_v" in c],
        "i1 Delta-P (dp)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i1_dp" in c],
        "i1 Delta-V (dv)": [i for i, c in enumerate(FEATURE_COLUMNS) if "i1_dv" in c],
        "Auxiliary / Macro (a)": [i for i, c in enumerate(FEATURE_COLUMNS) if c.startswith("a")],
    }

    group_scores = {name: float(grad_abs[idx].mean()) for name, idx in groups.items()}

    # Sort individual features
    top_indices = np.argsort(grad_abs)[::-1][:20]
    top_names = [FEATURE_COLUMNS[i] for i in top_indices]
    top_scores = grad_abs[top_indices]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), dpi=150)

    # 1. Group level
    g_names = list(group_scores.keys())
    g_vals = list(group_scores.values())
    sorted_g = sorted(zip(g_names, g_vals), key=lambda x: x[1])
    axes[0].barh([x[0] for x in sorted_g], [x[1] for x in sorted_g], color="#3b82f6")
    axes[0].set_title("Feature Importance by Market Data Category", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Mean Gradient Attribution (|grad|)")
    axes[0].grid(True, axis="x")

    # 2. Top 20 Individual features
    axes[1].barh(top_names[::-1], top_scores[::-1], color="#10b981")
    axes[1].set_title("Top 20 Individual Predictive Features", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Mean Gradient Attribution (|grad|)")
    axes[1].grid(True, axis="x")

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    return group_scores


# ==============================================================================
# Diagnostic 5: Lag / Lead Cross-Correlation (Smoothing Lag Detection)
# ==============================================================================

def plot_lag_cross_correlation(
    targets: np.ndarray,
    preds: np.ndarray,
    masks: np.ndarray,
    output_path: Path,
):
    """Computes cross-correlation between p(t) and y(t + lag) to verify leading vs lagging."""
    lags = list(range(-5, 6))
    t0_corr = []
    t1_corr = []

    B = targets.shape[0]
    for lag in lags:
        p_list = []
        y_list = []
        for i in range(B):
            if lag >= 0:
                p_sub = preds[i, WARMUP : SEQUENCE_LENGTH - lag]
                y_sub = targets[i, WARMUP + lag : SEQUENCE_LENGTH]
                m_sub = masks[i, WARMUP + lag : SEQUENCE_LENGTH]
            else:
                p_sub = preds[i, WARMUP - lag : SEQUENCE_LENGTH]
                y_sub = targets[i, WARMUP : SEQUENCE_LENGTH + lag]
                m_sub = masks[i, WARMUP : SEQUENCE_LENGTH + lag]

            if m_sub.any():
                p_list.append(p_sub[m_sub])
                y_list.append(y_sub[m_sub])

        p_all = np.concatenate(p_list, axis=0)
        y_all = np.concatenate(y_list, axis=0)

        r0 = np.corrcoef(p_all[:, 0], y_all[:, 0])[0, 1]
        r1 = np.corrcoef(p_all[:, 1], y_all[:, 1])[0, 1]
        t0_corr.append(r0)
        t1_corr.append(r1)

    plt.figure(figsize=(10, 5), dpi=150)
    plt.plot(lags, t0_corr, marker="o", color="#1f77b4", lw=2, label="Target 0 Cross-Correlation")
    plt.plot(lags, t1_corr, marker="s", color="#2ca02c", lw=2, label="Target 1 Cross-Correlation")
    plt.axvline(x=0, color="red", linestyle="--", lw=1.5, label="Lag = 0 (Real-Time Predictive Target)")
    plt.title("Lead / Lag Cross-Correlation Analysis: p(t) vs. y(t + lag)", fontsize=12, fontweight="bold")
    plt.xlabel("Lag Steps (Positive = Target in Future, Negative = Target in Past)", fontsize=10)
    plt.ylabel("Pearson Correlation", fontsize=10)
    plt.grid(True)
    plt.legend(loc="upper right", framealpha=0.9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {output_path}")

    peak_lag_0 = lags[int(np.argmax(t0_corr))]
    peak_lag_1 = lags[int(np.argmax(t1_corr))]
    return {"peak_lag_t0": peak_lag_0, "peak_lag_t1": peak_lag_1}


# ==============================================================================
# Main Orchestration
# ==============================================================================

def run_diagnostics(
    checkpoint_path: str = "artifacts_resgru/resgru_best_checkpoint.pt",
    valid_parquet: str = "datasets/valid.parquet",
    output_dir: str = "docs/diagnostics",
    n_seqs: int = 32,
):
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print(" Running Deep Model Exploration & Empirical Diagnostics")
    print(f" Checkpoint: {checkpoint_path}")
    print(f" Validation Parquet: {valid_parquet}")
    print(f" Output Directory: {out_dir.resolve()}")
    print("=" * 70)

    # 1. Load model and data
    model = load_model(checkpoint_path, device)
    print(f"Loaded model ({sum(p.numel() for p in model.parameters()):,} parameters) on {device}.")

    print(f"Loading {n_seqs} validation sequences...")
    feats, targets, masks = load_sample_sequences(valid_parquet, n_seqs=n_seqs)

    # 2. Run inference to get full predictions
    print("Generating model predictions across all steps...")
    preds = np.empty_like(targets)
    with torch.no_grad():
        for i in range(len(feats)):
            x = torch.from_numpy(feats[i : i + 1]).to(device).float()
            h0 = torch.zeros(1, 1, model.hidden_dim, device=device)
            h1 = torch.zeros(1, 1, model.hidden_dim, device=device)
            p, _, _ = model(x, h0, h1)
            preds[i] = p[0].cpu().numpy()

    # 3. Overall Performance
    acc = GlobalAccumulator()
    for i in range(len(feats)):
        acc.add(targets[i], preds[i], masks[i])
    res = acc.result()
    print("\n--- Diagnostic Dataset Baseline ---")
    print(f"Global WP: {res['weighted_pearson']:.6f} (t0: {res['t0']:.6f}, t1: {res['t1']:.6f})")

    # 4. Generate all visual diagnostic assets
    print("\nGenerating Diagnostic Charts:")
    plot_time_series_tracking(targets, preds, out_dir / "time_series_tracking.png", seq_idx=0)
    step_centers, wp_trajectory = plot_trajectory_correlation(targets, preds, masks, out_dir / "trajectory_correlation.png")
    regime_scores = plot_error_and_regimes(targets, preds, masks, out_dir / "error_and_regimes.png")
    group_attribution = compute_feature_attribution(model, feats, out_dir / "feature_importance.png", device)
    lag_results = plot_lag_cross_correlation(targets, preds, masks, out_dir / "lag_analysis.png")

    print("\n" + "=" * 70)
    print(" Diagnostic Summary Insights:")
    print("=" * 70)
    print(f"1. Lead/Lag Verification: Peak lag for t0 is {lag_results['peak_lag_t0']} and t1 is {lag_results['peak_lag_t1']}.")
    print(f"2. Volatility Regimes Performance (WP):")
    for k, v in regime_scores.items():
        print(f"   - {k:22s}: {v:.5f}")
    print(f"3. Top 3 Feature Groups by Saliency:")
    sorted_groups = sorted(group_attribution.items(), key=lambda x: x[1], reverse=True)
    for k, v in sorted_groups[:3]:
        print(f"   - {k:22s}: {v:.5f}")
    print(f"4. Trajectory Stability:")
    print(f"   - Early steps (1,000-2,000 WP): {wp_trajectory[1]:.5f}")
    print(f"   - Late steps (18,000-19,000 WP): {wp_trajectory[-2]:.5f}")
    print("=" * 70)
    print(f"All diagnostic charts generated in: {out_dir.resolve()}")


if __name__ == "__main__":
    run_diagnostics()
