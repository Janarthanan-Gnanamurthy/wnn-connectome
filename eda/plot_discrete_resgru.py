"""
Plotting and Diagnostics Suite for the Discrete-State Residual ResGRU (submission_discrete_resgru.zip).

Compares:
- Ground Truth targets (t0, t1)
- Base ResGRU predictions (artifacts_resgru/resgru_seq.onnx)
- New Discrete ResGRU model directly from submission_discrete_resgru.zip (artifacts_discrete_resgru/model.onnx)

Produces:
- plots/14_discrete_resgru_predictions.png: Macro time-series, zoomed microstructure, and discrete state distribution.
- plots/15_discrete_resgru_diagnostics.png: Multi-sequence benchmark, jump shock tracking, cross-coupling, and residuals.
"""

from pathlib import Path
import sys
import shutil
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import seaborn as sns
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils import (
    FEATURE_COLUMNS,
    TARGET_COLUMNS,
    SEQUENCE_LENGTH,
    WARMUP,
    weighted_pearson,
)

# Publication styling
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams.update({
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.labelweight": "medium",
    "axes.edgecolor": "#cccccc",
    "axes.linewidth": 0.9,
    "grid.color": "#e5e5e5",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d0d0d0",
    "figure.titlesize": 14,
    "figure.titleweight": "bold",
})

# Distinct aesthetic palette for Discrete ResGRU
COLOR_T0 = "#1f77b4"        # Ground truth t0 (Blue)
COLOR_T1 = "#d95f02"        # Ground truth t1 (Coral Orange)
COLOR_BASE_P0 = "#78909c"   # Base ResGRU p0 (Slate Gray)
COLOR_BASE_P1 = "#a1887f"   # Base ResGRU p1 (Muted Brown)
COLOR_DISC_P0 = "#2e7d32"   # Discrete ResGRU p0 (Emerald Forest Green)
COLOR_DISC_P1 = "#6a1b9a"   # Discrete ResGRU p1 (Royal Purple)
COLOR_CLIP = "#d62728"      # Metric clip boundary (Red)


def load_discrete_session(zip_path: Path, artifacts_dir: Path) -> ort.InferenceSession:
    """Loads model.onnx directly from submission zip or artifacts folder."""
    if zip_path.exists():
        print(f"Loading discrete model from zip archive: {zip_path.name}")
        with zipfile.ZipFile(zip_path) as z:
            model_bytes = z.read("model.onnx")
        return ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    
    fallback_onnx = artifacts_dir / "model.onnx"
    if fallback_onnx.exists():
        print(f"Loading discrete model from fallback file: {fallback_onnx}")
        return ort.InferenceSession(str(fallback_onnx), providers=["CPUExecutionProvider"])
    
    raise FileNotFoundError(f"Could not find model.onnx in {zip_path} or {fallback_onnx}")


def run_step_model_sequence(sess: ort.InferenceSession, feats: np.ndarray) -> np.ndarray:
    """Runs single-step inference sequentially maintaining 2-layer hidden state."""
    T = feats.shape[0]
    preds = np.empty((T, 2), dtype=np.float32)
    h0 = np.zeros((1, 1, 128), dtype=np.float32)
    h1 = np.zeros((1, 1, 128), dtype=np.float32)

    for t in range(T):
        xt = feats[t:t+1, :].reshape(1, 1, 112)
        pt, h0, h1 = sess.run(None, {
            "features": xt,
            "hidden_0": h0,
            "hidden_1": h1,
        })
        preds[t] = pt[0, 0]
    return preds


def run_base_model_sequence(sess: ort.InferenceSession, feats: np.ndarray) -> np.ndarray:
    """Runs base ResGRU sequence model."""
    preds, _, _ = sess.run(None, {
        "features": feats[None, ...],
        "hidden_0": np.zeros((1, 1, 128), dtype=np.float32),
        "hidden_1": np.zeros((1, 1, 128), dtype=np.float32),
    })
    return preds[0]


def plot_discrete_predictions(
    data_path: Path,
    sess_base: ort.InferenceSession,
    sess_disc: ort.InferenceSession,
    output_dir: Path,
    seq_idx: int = 0,
):
    print(f"Generating 14_discrete_resgru_predictions.png for Sequence {seq_idx}...")
    pf = pq.ParquetFile(str(data_path))
    tbl = pf.read_row_group(seq_idx)
    feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

    p_base = run_base_model_sequence(sess_base, feats)
    p_disc = run_step_model_sequence(sess_disc, feats)

    steps = np.arange(SEQUENCE_LENGTH)
    t0_s = targets[WARMUP:, 0]
    t1_s = targets[WARMUP:, 1]
    pb0_s = p_base[WARMUP:, 0]
    pb1_s = p_base[WARMUP:, 1]
    pd0_s = p_disc[WARMUP:, 0]
    pd1_s = p_disc[WARMUP:, 1]

    wp_b0 = weighted_pearson(t0_s, pb0_s)
    wp_b1 = weighted_pearson(t1_s, pb1_s)
    wp_d0 = weighted_pearson(t0_s, pd0_s)
    wp_d1 = weighted_pearson(t1_s, pd1_s)

    fig = plt.figure(figsize=(18, 12), dpi=160)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.2, 1.0])

    # 1. Macro Target 0 Tracking
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(steps, targets[:, 0], color=COLOR_T0, lw=1.2, alpha=0.85, label="Actual Target t0")
    ax1.plot(steps, p_base[:, 0], color=COLOR_BASE_P0, lw=1.0, linestyle="--", alpha=0.75, label=f"Base ResGRU (WP={wp_b0:.4f})")
    ax1.plot(steps, p_disc[:, 0], color=COLOR_DISC_P0, lw=1.3, label=f"Discrete ResGRU .zip Model (WP={wp_d0:.4f})")
    ax1.axvspan(0, WARMUP, color="#fff2cc", alpha=0.5, label="Warmup Window (Unscored)")
    ax1.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax1.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax1.set_title(f"Macro Trajectory: Target t0 Across Full 20,000 Steps (Seq {seq_idx})")
    ax1.set_ylabel("Target Return t0")
    ax1.set_xlim(0, 20000)
    ax1.set_ylim(-2.6, 2.6)
    ax1.legend(loc="upper right", ncol=4, framealpha=0.92)

    # 2. Zoomed Microstructure: Target 0 (Steps 2,000 to 2,600)
    ax2 = fig.add_subplot(gs[1, 0])
    z_slice = slice(2000, 2600)
    z_steps = steps[z_slice]
    ax2.step(z_steps, targets[z_slice, 0], color=COLOR_T0, lw=1.8, where="post", label="Actual t0 (Discrete Jumps)")
    ax2.plot(z_steps, p_base[z_slice, 0], color=COLOR_BASE_P0, lw=1.2, linestyle="--", label="Base ResGRU (Smoothed)")
    ax2.plot(z_steps, p_disc[z_slice, 0], color=COLOR_DISC_P0, lw=1.8, label="Discrete ResGRU (.zip Model)")
    ax2.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.set_title("Zoom Microstructure: Target t0 (Discrete States & Level Shifts)")
    ax2.set_xlabel("Sequence Step")
    ax2.set_ylabel("Score / Target")
    ax2.legend(loc="upper right", framealpha=0.92)

    # 3. Zoomed Microstructure: Target 1 (Steps 2,000 to 2,600)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.step(z_steps, targets[z_slice, 1], color=COLOR_T1, lw=1.8, where="post", label="Actual t1 (Discrete Jumps)")
    ax3.plot(z_steps, p_base[z_slice, 1], color=COLOR_BASE_P1, lw=1.2, linestyle="--", label="Base ResGRU (Smoothed)")
    ax3.plot(z_steps, p_disc[z_slice, 1], color=COLOR_DISC_P1, lw=1.8, label="Discrete ResGRU (.zip Model)")
    ax3.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.set_title("Zoom Microstructure: Target t1 (Inverse Discrete State Response)")
    ax3.set_xlabel("Sequence Step")
    ax3.set_ylabel("Score / Target")
    ax3.legend(loc="upper right", framealpha=0.92)

    # 4. Distribution & Peak Saturation: Target 0
    ax4 = fig.add_subplot(gs[2, 0])
    sns.kdeplot(t0_s, ax=ax4, color=COLOR_T0, lw=2.0, label=f"Actual t0 (std={np.std(t0_s):.2f})")
    sns.kdeplot(pb0_s, ax=ax4, color=COLOR_BASE_P0, lw=1.4, linestyle="--", label=f"Base ResGRU (std={np.std(pb0_s):.2f})")
    sns.kdeplot(pd0_s, ax=ax4, color=COLOR_DISC_P0, lw=2.0, label=f"Discrete ResGRU (.zip std={np.std(pd0_s):.2f})")
    ax4.axvline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax4.axvline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax4.set_title("Distribution & Peak Capture: Target t0")
    ax4.set_xlabel("Prediction Value")
    ax4.set_ylabel("Density")
    ax4.set_xlim(-2.5, 2.5)
    ax4.legend(loc="upper right", framealpha=0.92)

    # 5. Distribution & Peak Saturation: Target 1
    ax5 = fig.add_subplot(gs[2, 1])
    sns.kdeplot(t1_s, ax=ax5, color=COLOR_T1, lw=2.0, label=f"Actual t1 (std={np.std(t1_s):.2f})")
    sns.kdeplot(pb1_s, ax=ax5, color=COLOR_BASE_P1, lw=1.4, linestyle="--", label=f"Base ResGRU (std={np.std(pb1_s):.2f})")
    sns.kdeplot(pd1_s, ax=ax5, color=COLOR_DISC_P1, lw=2.0, label=f"Discrete ResGRU (.zip std={np.std(pd1_s):.2f})")
    ax5.axvline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.axvline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.set_title("Distribution & Peak Capture: Target t1")
    ax5.set_xlabel("Prediction Value")
    ax5.set_ylabel("Density")
    ax5.set_xlim(-2.5, 2.5)
    ax5.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    save_path = output_dir / "14_discrete_resgru_predictions.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name}")


def plot_discrete_diagnostics(
    data_path: Path,
    sess_base: ort.InferenceSession,
    sess_disc: ort.InferenceSession,
    output_dir: Path,
    test_seqs: list = [0, 1, 2, 3, 4],
):
    print(f"Generating 15_discrete_resgru_diagnostics.png across {len(test_seqs)} sequences...")
    pf = pq.ParquetFile(str(data_path))

    all_t0, all_t1 = [], []
    all_pb0, all_pb1 = [], []
    all_pd0, all_pd1 = [], []
    bench_data = []

    for s_idx in test_seqs:
        tbl = pf.read_row_group(s_idx)
        feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

        pb = run_base_model_sequence(sess_base, feats)
        pd = run_step_model_sequence(sess_disc, feats)

        t0_s = targets[WARMUP:, 0]
        t1_s = targets[WARMUP:, 1]
        pb0_s = pb[WARMUP:, 0]
        pb1_s = pb[WARMUP:, 1]
        pd0_s = pd[WARMUP:, 0]
        pd1_s = pd[WARMUP:, 1]

        wp_b0 = weighted_pearson(t0_s, pb0_s)
        wp_b1 = weighted_pearson(t1_s, pb1_s)
        wp_d0 = weighted_pearson(t0_s, pd0_s)
        wp_d1 = weighted_pearson(t1_s, pd1_s)

        bench_data.append({
            "seq": s_idx,
            "base_mean": 0.5 * (wp_b0 + wp_b1),
            "disc_mean": 0.5 * (wp_d0 + wp_d1),
            "base_t0": wp_b0,
            "disc_t0": wp_d0,
            "base_t1": wp_b1,
            "disc_t1": wp_d1,
        })

        all_t0.append(t0_s)
        all_t1.append(t1_s)
        all_pb0.append(pb0_s)
        all_pb1.append(pb1_s)
        all_pd0.append(pd0_s)
        all_pd1.append(pd1_s)

    all_t0 = np.concatenate(all_t0)
    all_t1 = np.concatenate(all_t1)
    all_pb0 = np.concatenate(all_pb0)
    all_pb1 = np.concatenate(all_pb1)
    all_pd0 = np.concatenate(all_pd0)
    all_pd1 = np.concatenate(all_pd1)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=160)

    # 1. Multi-Sequence Benchmark Comparison
    ax1 = axes[0, 0]
    x = np.arange(len(bench_data))
    w = 0.35
    b_scores = [d["base_mean"] for d in bench_data]
    d_scores = [d["disc_mean"] for d in bench_data]
    ax1.bar(x - w/2, b_scores, width=w, color=COLOR_BASE_P0, label="Base ResGRU", alpha=0.85)
    ax1.bar(x + w/2, d_scores, width=w, color=COLOR_DISC_P0, label="Discrete ResGRU (.zip)", alpha=0.85)
    for i in range(len(bench_data)):
        diff = d_scores[i] - b_scores[i]
        c = "#2e7d32" if diff >= 0 else "#c62828"
        ax1.text(x[i], max(b_scores[i], d_scores[i]) + 0.015, f"{diff:+.3f}", ha="center", fontsize=9, fontweight="bold", color=c)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seq {d['seq']}" for d in bench_data])
    ax1.set_title(f"Validation Benchmark: Base ResGRU vs Discrete ResGRU (.zip)\n(Mean Base: {np.mean(b_scores):.4f} | Mean Discrete: {np.mean(d_scores):.4f} | Avg Gain: {np.mean(d_scores)-np.mean(b_scores):+.4f})")
    ax1.set_ylabel("Weighted Pearson (Mean t0 & t1)")
    ax1.set_ylim(0, 0.95)
    ax1.legend(loc="upper right", framealpha=0.92)

    # 2. Velocity Jump Shock Tracking (Delta p0 vs Delta t0)
    ax2 = axes[0, 1]
    dy0 = np.diff(all_t0)
    dpd0 = np.diff(all_pd0)
    dpb0 = np.diff(all_pb0)

    jump_mask = np.abs(dy0) > 0.10
    r_jump_disc = np.corrcoef(dpd0[jump_mask], dy0[jump_mask])[0, 1]
    r_jump_base = np.corrcoef(dpb0[jump_mask], dy0[jump_mask])[0, 1]

    sub_j = np.random.choice(np.where(jump_mask)[0], size=min(10000, np.sum(jump_mask)), replace=False)
    ax2.hexbin(dy0[sub_j], dpd0[sub_j], gridsize=45, cmap="YlGnBu", mincnt=1, bins="log", extent=(-2.0, 2.0, -2.0, 2.0))
    ax2.plot([-2, 2], [-2, 2], color="#333333", linestyle="--", lw=1.2, label="Identity (Δp = Δt)")
    ax2.set_title(f"Jump Velocity Tracking: Δp0 vs Δt0 During Market Shocks\nDiscrete Velocity Corr: r={r_jump_disc:.3f} ({r_jump_disc - r_jump_base:+.3f} vs Base r={r_jump_base:.3f})")
    ax2.set_xlabel("Actual Target Shock (Δt0)")
    ax2.set_ylabel("Predicted Velocity (Δp0)")
    ax2.legend(loc="upper left", framealpha=0.92)

    # 3. Model Learned Cross-Coupling (p0 vs p1)
    ax3 = axes[1, 0]
    sub_all = np.random.choice(len(all_pd0), size=min(30000, len(all_pd0)), replace=False)
    ax3.hexbin(all_pd0[sub_all], all_pd1[sub_all], gridsize=50, cmap="Purples", mincnt=1, bins="log", extent=(-2.5, 2.5, -2.5, 2.5))
    r_disc_coupling = np.corrcoef(all_pd0, all_pd1)[0, 1]
    r_actual_coupling = np.corrcoef(all_t0, all_t1)[0, 1]
    ax3.set_title(f"Discrete Model Learned Cross-Coupling: p0 vs p1\nActual Target r = {r_actual_coupling:.3f} | Predicted r = {r_disc_coupling:.3f}")
    ax3.set_xlabel("Predicted Score p0")
    ax3.set_ylabel("Predicted Score p1")

    # 4. Residual Error Comparison (Actual - Predicted)
    ax4 = axes[1, 1]
    res_base = all_t0 - all_pb0
    res_disc = all_t0 - all_pd0
    sns.kdeplot(res_base, ax=ax4, color=COLOR_BASE_P0, lw=1.6, linestyle="--", label=f"Base ResGRU Error (std={np.std(res_base):.3f})")
    sns.kdeplot(res_disc, ax=ax4, color=COLOR_DISC_P0, lw=2.0, label=f"Discrete Error (std={np.std(res_disc):.3f})")
    ax4.axvline(0, color="#888888", linestyle="--", lw=0.8)
    ax4.set_title("Residual Prediction Error Distributions (Target t0)")
    ax4.set_xlabel("Error (Actual t0 - Predicted p0)")
    ax4.set_ylabel("Density")
    ax4.set_xlim(-3.5, 3.5)
    ax4.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    save_path = output_dir / "15_discrete_resgru_diagnostics.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name}")


def main():
    project_root = Path(__file__).resolve().parents[1]
    valid_data = project_root / "datasets" / "valid.parquet"
    train_data = project_root / "datasets" / "train.parquet"
    data_path = valid_data if valid_data.exists() else train_data

    zip_path = project_root / "submission_discrete_resgru.zip"
    art_dir = project_root / "artifacts_discrete_resgru"
    base_onnx = project_root / "artifacts_resgru" / "resgru_seq.onnx"

    plots_dir = project_root / "eda" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(" Plotting Predictions: Discrete-State ResGRU (.zip) vs Base ResGRU")
    print(f" Data:     {data_path}")
    print(f" Zip Path: {zip_path}")
    print(f" Output:   {plots_dir}")
    print("=" * 70)

    sess_disc = load_discrete_session(zip_path, art_dir)
    sess_base = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])

    plot_discrete_predictions(data_path, sess_base, sess_disc, plots_dir, seq_idx=0)
    plot_discrete_diagnostics(data_path, sess_base, sess_disc, plots_dir, test_seqs=[0, 1, 2, 3, 4])

    # Copy to IDE artifact directory
    brain_eda_dir = Path(r"C:\Users\janag\.gemini\antigravity-ide\brain\71ef6b89-278c-47e6-94b3-e0400c17356c\eda_plots")
    brain_eda_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(plots_dir / "14_discrete_resgru_predictions.png", brain_eda_dir / "14_discrete_resgru_predictions.png")
    shutil.copy(plots_dir / "15_discrete_resgru_diagnostics.png", brain_eda_dir / "15_discrete_resgru_diagnostics.png")
    print(f"Successfully copied plots 14 & 15 to brain eda_plots directory: {brain_eda_dir}")


if __name__ == "__main__":
    main()
