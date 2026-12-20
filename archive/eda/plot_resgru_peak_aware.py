"""
Plotting and Diagnostics Suite for the Peak-Aware ResConnectomeAuxiliaryGRU (submission_resgru_peak_aware.zip).

Compares:
- Ground Truth targets (t0, t1)
- Base ResGRU predictions (artifacts_resgru/resgru_seq.onnx)
- ResGRU Auxiliary predictions (submission_resgru_auxiliary.zip / artifacts_resgru_auxiliary/model.onnx)
- New ResGRU Peak Aware model directly from submission_resgru_peak_aware.zip (artifacts_resgru_peak_aware/model.onnx)

Produces:
- plots/20_resgru_peak_aware_predictions.png: Macro time-series, zoomed microstructure, and peak density distribution.
- plots/21_resgru_peak_aware_diagnostics.png: Multi-sequence benchmark (Base vs Aux vs Peak Aware), cross-coupling, jump shock tracking, and residual error.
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

# Distinct aesthetic palette for ResGRU Peak Aware
COLOR_T0 = "#1f77b4"        # Ground truth t0 (Blue)
COLOR_T1 = "#d95f02"        # Ground truth t1 (Coral Orange)
COLOR_BASE_P0 = "#78909c"   # Base ResGRU p0 (Slate Gray)
COLOR_BASE_P1 = "#a1887f"   # Base ResGRU p1 (Muted Brown)
COLOR_AUX_P0 = "#2e7d32"    # ResGRU Aux p0 (Forest Green)
COLOR_PA_P0 = "#c2185b"     # ResGRU Peak Aware p0 (Deep Rose Crimson)
COLOR_PA_P1 = "#0097a7"     # ResGRU Peak Aware p1 (Deep Ocean Cyan)
COLOR_CLIP = "#d62728"      # Metric clip boundary (Red)


def load_model_from_zip(zip_path: Path, artifacts_dir: Path) -> ort.InferenceSession:
    """Loads model.onnx directly from submission zip or artifacts folder."""
    if zip_path.exists():
        print(f"Loading model from zip archive: {zip_path.name}")
        with zipfile.ZipFile(zip_path) as z:
            model_bytes = z.read("model.onnx")
        return ort.InferenceSession(model_bytes, providers=["CPUExecutionProvider"])
    
    fallback_onnx = artifacts_dir / "model.onnx"
    if fallback_onnx.exists():
        print(f"Loading model from fallback file: {fallback_onnx}")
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


def plot_peak_aware_predictions(
    data_path: Path,
    sess_base: ort.InferenceSession,
    sess_pa: ort.InferenceSession,
    output_dir: Path,
    seq_idx: int = 0,
):
    print(f"Generating 20_resgru_peak_aware_predictions.png for Sequence {seq_idx}...")
    pf = pq.ParquetFile(str(data_path))
    tbl = pf.read_row_group(seq_idx)
    feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

    p_base = run_base_model_sequence(sess_base, feats)
    p_pa = run_step_model_sequence(sess_pa, feats)

    steps = np.arange(SEQUENCE_LENGTH)
    t0_s = targets[WARMUP:, 0]
    t1_s = targets[WARMUP:, 1]
    pb0_s = p_base[WARMUP:, 0]
    pb1_s = p_base[WARMUP:, 1]
    ppa0_s = p_pa[WARMUP:, 0]
    ppa1_s = p_pa[WARMUP:, 1]

    wp_b0 = weighted_pearson(t0_s, pb0_s)
    wp_b1 = weighted_pearson(t1_s, pb1_s)
    wp_pa0 = weighted_pearson(t0_s, ppa0_s)
    wp_pa1 = weighted_pearson(t1_s, ppa1_s)

    fig = plt.figure(figsize=(18, 12), dpi=160)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.2, 1.2, 1.0])

    # 1. Macro Target 0 Tracking
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(steps, targets[:, 0], color=COLOR_T0, lw=1.2, alpha=0.85, label="Actual Target t0")
    ax1.plot(steps, p_base[:, 0], color=COLOR_BASE_P0, lw=1.0, linestyle="--", alpha=0.75, label=f"Base ResGRU (WP={wp_b0:.4f})")
    ax1.plot(steps, p_pa[:, 0], color=COLOR_PA_P0, lw=1.3, label=f"ResGRU Peak Aware .zip Model (WP={wp_pa0:.4f})")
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
    ax2.plot(z_steps, p_pa[z_slice, 0], color=COLOR_PA_P0, lw=1.8, label="ResGRU Peak Aware (.zip Model)")
    ax2.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.set_title("Zoom Microstructure: Target t0 (Peak-Gated Residual Correction)")
    ax2.set_xlabel("Sequence Step")
    ax2.set_ylabel("Score / Target")
    ax2.legend(loc="upper right", framealpha=0.92)

    # 3. Zoomed Microstructure: Target 1 (Steps 2,000 to 2,600)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.step(z_steps, targets[z_slice, 1], color=COLOR_T1, lw=1.8, where="post", label="Actual t1 (Discrete Jumps)")
    ax3.plot(z_steps, p_base[z_slice, 1], color=COLOR_BASE_P1, lw=1.2, linestyle="--", label="Base ResGRU (Smoothed)")
    ax3.plot(z_steps, p_pa[z_slice, 1], color=COLOR_PA_P1, lw=1.8, label="ResGRU Peak Aware (.zip Model)")
    ax3.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.set_title("Zoom Microstructure: Target t1 (Peak-Gated Inverse Correction)")
    ax3.set_xlabel("Sequence Step")
    ax3.set_ylabel("Score / Target")
    ax3.legend(loc="upper right", framealpha=0.92)

    # 4. Distribution & Peak Saturation: Target 0
    ax4 = fig.add_subplot(gs[2, 0])
    sns.kdeplot(t0_s, ax=ax4, color=COLOR_T0, lw=2.0, label=f"Actual t0 (std={np.std(t0_s):.2f})")
    sns.kdeplot(pb0_s, ax=ax4, color=COLOR_BASE_P0, lw=1.4, linestyle="--", label=f"Base ResGRU (std={np.std(pb0_s):.2f})")
    sns.kdeplot(ppa0_s, ax=ax4, color=COLOR_PA_P0, lw=2.0, label=f"Peak Aware (.zip std={np.std(ppa0_s):.2f})")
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
    sns.kdeplot(ppa1_s, ax=ax5, color=COLOR_PA_P1, lw=2.0, label=f"Peak Aware (.zip std={np.std(ppa1_s):.2f})")
    ax5.axvline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.axvline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.set_title("Distribution & Peak Capture: Target t1")
    ax5.set_xlabel("Prediction Value")
    ax5.set_ylabel("Density")
    ax5.set_xlim(-2.5, 2.5)
    ax5.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    save_path = output_dir / "20_resgru_peak_aware_predictions.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name}")


def plot_peak_aware_diagnostics(
    data_path: Path,
    sess_base: ort.InferenceSession,
    sess_aux: ort.InferenceSession,
    sess_pa: ort.InferenceSession,
    output_dir: Path,
    test_seqs: list = [0, 1, 2, 3, 4],
):
    print(f"Generating 21_resgru_peak_aware_diagnostics.png across {len(test_seqs)} sequences...")
    pf = pq.ParquetFile(str(data_path))

    all_t0, all_t1 = [], []
    all_pb0, all_pb1 = [], []
    all_pa0, all_pa1 = [], []
    all_ppa0, all_ppa1 = [], []
    bench_data = []

    for s_idx in test_seqs:
        tbl = pf.read_row_group(s_idx)
        feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

        pb = run_base_model_sequence(sess_base, feats)
        p_aux = run_step_model_sequence(sess_aux, feats)
        ppa = run_step_model_sequence(sess_pa, feats)

        t0_s = targets[WARMUP:, 0]
        t1_s = targets[WARMUP:, 1]
        pb0_s = pb[WARMUP:, 0]
        pb1_s = pb[WARMUP:, 1]
        pa0_s = p_aux[WARMUP:, 0]
        pa1_s = p_aux[WARMUP:, 1]
        ppa0_s = ppa[WARMUP:, 0]
        ppa1_s = ppa[WARMUP:, 1]

        wp_b0 = weighted_pearson(t0_s, pb0_s)
        wp_b1 = weighted_pearson(t1_s, pb1_s)
        wp_aux0 = weighted_pearson(t0_s, pa0_s)
        wp_aux1 = weighted_pearson(t1_s, pa1_s)
        wp_pa0 = weighted_pearson(t0_s, ppa0_s)
        wp_pa1 = weighted_pearson(t1_s, ppa1_s)

        bench_data.append({
            "seq": s_idx,
            "base_mean": 0.5 * (wp_b0 + wp_b1),
            "aux_mean": 0.5 * (wp_aux0 + wp_aux1),
            "pa_mean": 0.5 * (wp_pa0 + wp_pa1),
            "base_t0": wp_b0,
            "aux_t0": wp_aux0,
            "pa_t0": wp_pa0,
            "base_t1": wp_b1,
            "aux_t1": wp_aux1,
            "pa_t1": wp_pa1,
        })

        all_t0.append(t0_s)
        all_t1.append(t1_s)
        all_pb0.append(pb0_s)
        all_pb1.append(pb1_s)
        all_pa0.append(pa0_s)
        all_pa1.append(pa1_s)
        all_ppa0.append(ppa0_s)
        all_ppa1.append(ppa1_s)

    all_t0 = np.concatenate(all_t0)
    all_t1 = np.concatenate(all_t1)
    all_pb0 = np.concatenate(all_pb0)
    all_pb1 = np.concatenate(all_pb1)
    all_pa0 = np.concatenate(all_pa0)
    all_pa1 = np.concatenate(all_pa1)
    all_ppa0 = np.concatenate(all_ppa0)
    all_ppa1 = np.concatenate(all_ppa1)

    fig, axes = plt.subplots(2, 2, figsize=(17, 11), dpi=160)

    # 1. Multi-Sequence Benchmark Comparison: Base vs Aux vs Peak Aware
    ax1 = axes[0, 0]
    x = np.arange(len(bench_data))
    w = 0.26
    b_scores = [d["base_mean"] for d in bench_data]
    a_scores = [d["aux_mean"] for d in bench_data]
    pa_scores = [d["pa_mean"] for d in bench_data]
    ax1.bar(x - w, b_scores, width=w, color=COLOR_BASE_P0, label="Base ResGRU", alpha=0.85)
    ax1.bar(x, a_scores, width=w, color=COLOR_AUX_P0, label="ResGRU Auxiliary (.zip)", alpha=0.85)
    ax1.bar(x + w, pa_scores, width=w, color=COLOR_PA_P0, label="ResGRU Peak Aware (.zip)", alpha=0.90)
    for i in range(len(bench_data)):
        diff_vs_base = pa_scores[i] - b_scores[i]
        c = "#c2185b" if diff_vs_base >= 0 else "#c62828"
        ax1.text(x[i] + w, pa_scores[i] + 0.012, f"{diff_vs_base:+.3f}", ha="center", fontsize=8.5, fontweight="bold", color=c)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seq {d['seq']}" for d in bench_data])
    m_base = np.mean(b_scores)
    m_aux = np.mean(a_scores)
    m_pa = np.mean(pa_scores)
    ax1.set_title(f"Validation Benchmark: Base vs Aux vs ResGRU Peak Aware (.zip)\n(Base: {m_base:.4f} | Aux: {m_aux:.4f} | Peak Aware: {m_pa:.4f} | Gain vs Base: {m_pa - m_base:+.4f})")
    ax1.set_ylabel("Weighted Pearson (Mean t0 & t1)")
    ax1.set_ylim(0, 0.75)
    ax1.legend(loc="upper right", framealpha=0.92)

    # 2. Joint Cross-Coupling: Peak Aware Model learned co-movement (p0 vs p1)
    ax2 = axes[0, 1]
    sub_all = np.random.choice(len(all_ppa0), size=min(30000, len(all_ppa0)), replace=False)
    ax2.hexbin(all_ppa0[sub_all], all_ppa1[sub_all], gridsize=50, cmap="PuRd", mincnt=1, bins="log", extent=(-2.5, 2.5, -2.5, 2.5))
    r_pa_coupling = np.corrcoef(all_ppa0, all_ppa1)[0, 1]
    r_actual_coupling = np.corrcoef(all_t0, all_t1)[0, 1]
    r_base_coupling = np.corrcoef(all_pb0, all_pb1)[0, 1]
    ax2.set_title(f"Peak-Aware Learned Cross-Coupling (p0 vs p1)\nActual r = {r_actual_coupling:.3f} | Peak Aware r = {r_pa_coupling:.3f} (Base r = {r_base_coupling:.3f})")
    ax2.set_xlabel("Predicted Score p0 (Rose Crimson)")
    ax2.set_ylabel("Predicted Score p1 (Ocean Cyan)")

    # 3. Velocity Jump Shock Tracking (Delta p0 vs Delta t0)
    ax3 = axes[1, 0]
    dy0 = np.diff(all_t0)
    dppa0 = np.diff(all_ppa0)
    dpb0 = np.diff(all_pb0)

    jump_mask = np.abs(dy0) > 0.10
    r_jump_pa = np.corrcoef(dppa0[jump_mask], dy0[jump_mask])[0, 1]
    r_jump_base = np.corrcoef(dpb0[jump_mask], dy0[jump_mask])[0, 1]

    sub_j = np.random.choice(np.where(jump_mask)[0], size=min(10000, np.sum(jump_mask)), replace=False)
    ax3.hexbin(dy0[sub_j], dppa0[sub_j], gridsize=45, cmap="coolwarm", mincnt=1, bins="log", extent=(-2.0, 2.0, -2.0, 2.0))
    ax3.plot([-2, 2], [-2, 2], color="#333333", linestyle="--", lw=1.2, label="Identity (Δp = Δt)")
    ax3.set_title(f"Jump Velocity Tracking: Δp0 vs Δt0 During Market Shocks\nPeak-Aware Velocity Corr: r={r_jump_pa:.3f} ({r_jump_pa - r_jump_base:+.3f} vs Base r={r_jump_base:.3f})")
    ax3.set_xlabel("Actual Target Shock (Δt0)")
    ax3.set_ylabel("Predicted Velocity (Δp0)")
    ax3.legend(loc="upper left", framealpha=0.92)

    # 4. Residual Error Comparison (Actual - Predicted)
    ax4 = axes[1, 1]
    res_base = all_t0 - all_pb0
    res_aux = all_t0 - all_pa0
    res_pa = all_t0 - all_ppa0
    sns.kdeplot(res_base, ax=ax4, color=COLOR_BASE_P0, lw=1.5, linestyle="--", label=f"Base Error (std={np.std(res_base):.3f})")
    sns.kdeplot(res_aux, ax=ax4, color=COLOR_AUX_P0, lw=1.5, linestyle=":", label=f"Aux Error (std={np.std(res_aux):.3f})")
    sns.kdeplot(res_pa, ax=ax4, color=COLOR_PA_P0, lw=2.0, label=f"Peak Aware Error (std={np.std(res_pa):.3f})")
    ax4.axvline(0, color="#888888", linestyle="--", lw=0.8)
    ax4.set_title("Residual Error Distributions (Actual t0 - Predicted p0)")
    ax4.set_xlabel("Residual Error")
    ax4.set_ylabel("Density")
    ax4.set_xlim(-3.0, 3.0)
    ax4.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    save_path = output_dir / "21_resgru_peak_aware_diagnostics.png"
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name}")


def main():
    project_root = Path(__file__).resolve().parents[1]
    valid_data = project_root / "datasets" / "valid.parquet"
    train_data = project_root / "datasets" / "train.parquet"
    data_path = valid_data if valid_data.exists() else train_data

    zip_pa = project_root / "submission_resgru_peak_aware.zip"
    art_pa = project_root / "artifacts_resgru_peak_aware"

    zip_aux = project_root / "submission_resgru_auxiliary.zip"
    art_aux = project_root / "artifacts_resgru_auxiliary"

    base_onnx = project_root / "artifacts_resgru" / "resgru_seq.onnx"

    plots_dir = project_root / "eda" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(" Plotting Predictions: ResGRU Peak Aware (.zip) vs Base & Aux ResGRU")
    print(f" Data:               {data_path}")
    print(f" Peak Aware Zip:     {zip_pa}")
    print(f" Auxiliary Zip:      {zip_aux}")
    print(f" Output:             {plots_dir}")
    print("=" * 75)

    sess_pa = load_model_from_zip(zip_pa, art_pa)
    sess_aux = load_model_from_zip(zip_aux, art_aux)
    sess_base = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])

    plot_peak_aware_predictions(data_path, sess_base, sess_pa, plots_dir, seq_idx=0)
    plot_peak_aware_diagnostics(data_path, sess_base, sess_aux, sess_pa, plots_dir, test_seqs=[0, 1, 2, 3, 4])

    # Copy to IDE artifact directory
    brain_eda_dir = Path(r"C:\Users\janag\.gemini\antigravity-ide\brain\71ef6b89-278c-47e6-94b3-e0400c17356c\eda_plots")
    brain_eda_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(plots_dir / "20_resgru_peak_aware_predictions.png", brain_eda_dir / "20_resgru_peak_aware_predictions.png")
    shutil.copy(plots_dir / "21_resgru_peak_aware_diagnostics.png", brain_eda_dir / "21_resgru_peak_aware_diagnostics.png")
    print(f"Successfully copied plots 20 & 21 to brain eda_plots directory: {brain_eda_dir}")


if __name__ == "__main__":
    main()
