"""
Plotting and Diagnostics Suite for the New ResConnectomeAuxiliaryGRU (submission_resgru_auxiliary.zip).

Compares:
- Ground Truth targets (t0, t1)
- Base ResGRU predictions (artifacts_resgru/resgru_seq.onnx)
- New ResGRU Auxiliary model directly from submission_resgru_auxiliary.zip (or artifacts_resgru_auxiliary/model.onnx)

Key Features:
- Seamlessly loads model.onnx directly from the submission_resgru_auxiliary.zip archive.
- Automatically handles 336-dim [x_t, dx_t, x_t - EMA(x_t)] streaming feature expansion and state propagation.
- Visualizes auxiliary multi-task jump probability output (jump_prob) alongside real-time market shocks.
- Produces:
    1. plots/12_resgru_auxiliary_predictions.png: Macro time-series, zoomed microstructure, auxiliary jump probability tracking, and peak distributions.
    2. plots/13_resgru_auxiliary_diagnostics.png: Multi-sequence validation benchmark, jump velocity shock tracking, anti-symmetric cross-coupling, residual error, jump probability discrimination, and regime-stratified error breakdown.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys
import time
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

# Professional publication aesthetics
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

# Curated harmonious color palette
COLOR_T0 = "#1f77b4"        # Ground truth t0 (Classic Blue)
COLOR_T1 = "#d95f02"        # Ground truth t1 (Coral Orange)
COLOR_BASE_P0 = "#78909c"   # Base ResGRU p0 (Slate Gray)
COLOR_BASE_P1 = "#a1887f"   # Base ResGRU p1 (Muted Brown)
COLOR_AUX_P0 = "#00838f"    # Auxiliary ResGRU p0 (Deep Cyan / Teal)
COLOR_AUX_P1 = "#ad1457"    # Auxiliary ResGRU p1 (Deep Pink / Magenta)
COLOR_JUMP_T0 = "#ff8f00"   # Auxiliary Jump Probability t0 (Amber)
COLOR_JUMP_T1 = "#6a1b9a"   # Auxiliary Jump Probability t1 (Deep Violet)
COLOR_CLIP = "#d62728"      # Metric clip boundary (Crimson Red)


def load_auxiliary_session(zip_path: Path, artifacts_dir: Path) -> tuple[ort.InferenceSession, str]:
    """Loads model.onnx directly from submission zip or artifacts folder."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if zip_path.exists():
        print(f"Loading auxiliary model from zip archive: {zip_path.name}")
        with zipfile.ZipFile(zip_path) as z:
            model_bytes = z.read("model.onnx")
        sess = ort.InferenceSession(model_bytes, sess_options=options, providers=["CPUExecutionProvider"])
        return sess, f"Zip Archive ({zip_path.name})"

    fallback_onnx = artifacts_dir / "model.onnx"
    if fallback_onnx.exists():
        print(f"Loading auxiliary model from fallback file: {fallback_onnx.name}")
        sess = ort.InferenceSession(str(fallback_onnx), sess_options=options, providers=["CPUExecutionProvider"])
        return sess, f"Artifact ONNX ({fallback_onnx.name})"

    raise FileNotFoundError(f"Could not find model.onnx in {zip_path} or {fallback_onnx}")


def run_auxiliary_sequence(
    sess: ort.InferenceSession,
    feats: np.ndarray,
    ema_alpha: float = 0.10,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Runs sequential inference matching the competition solution protocol.
    Handles stream feature expansion [x_t, dx_t, x_t - ema_t] and collects jump_prob.
    """
    T = feats.shape[0]
    preds = np.empty((T, 2), dtype=np.float32)
    jump_probs = np.zeros((T, 2), dtype=np.float32)
    delta_preds = np.zeros((T, 2), dtype=np.float32)

    input_names = [inp.name for inp in sess.get_inputs()]
    output_names = [out.name for out in sess.get_outputs()]
    has_jump = "jump_prob" in output_names
    has_delta = "delta_pred" in output_names

    idx_pred = output_names.index("prediction") if "prediction" in output_names else 0
    idx_jump = output_names.index("jump_prob") if "jump_prob" in output_names else None
    idx_delta = output_names.index("delta_pred") if "delta_pred" in output_names else None
    idx_h0 = output_names.index("next_hidden_0") if "next_hidden_0" in output_names else None
    idx_h1 = output_names.index("next_hidden_1") if "next_hidden_1" in output_names else None

    # Determine hidden state dimensions and rank from model metadata
    h0_inps = [inp for inp in sess.get_inputs() if inp.name == "hidden_0"]
    dim_h0 = h0_inps[0].shape[-1] if (h0_inps and isinstance(h0_inps[0].shape[-1], int)) else 128
    is_2d_hidden = (len(h0_inps[0].shape) == 2) if h0_inps else False

    h1_inps = [inp for inp in sess.get_inputs() if inp.name == "hidden_1"]
    dim_h1 = h1_inps[0].shape[-1] if (h1_inps and isinstance(h1_inps[0].shape[-1], int)) else 128

    if is_2d_hidden:
        h0 = np.zeros((1, dim_h0), dtype=np.float32)
        h1 = np.zeros((1, dim_h1), dtype=np.float32)
    else:
        h0 = np.zeros((1, 1, dim_h0), dtype=np.float32)
        h1 = np.zeros((1, 1, dim_h1), dtype=np.float32)

    # 1. 336-dim streaming features [x_t, dx_t, x_t - ema_t]
    if "stream_features" in input_names:
        sf_inp = [inp for inp in sess.get_inputs() if inp.name == "stream_features"][0]
        is_2d_stream = (len(sf_inp.shape) == 2)

        if is_2d_stream:
            stream_buf = np.zeros((1, 336), dtype=np.float32)
        else:
            stream_buf = np.zeros((1, 1, 336), dtype=np.float32)

        prev_x = feats[0].copy()
        ema_x = feats[0].copy()

        for t in range(T):
            xt = feats[t]
            if t > 0:
                ema_x += ema_alpha * (xt - ema_x)

            if is_2d_stream:
                stream_buf[0, :112] = xt
                stream_buf[0, 112:224] = xt - prev_x
                stream_buf[0, 224:] = xt - ema_x
            else:
                stream_buf[0, 0, :112] = xt
                stream_buf[0, 0, 112:224] = xt - prev_x
                stream_buf[0, 0, 224:] = xt - ema_x
            prev_x[:] = xt

            feed = {
                "stream_features": stream_buf,
                "hidden_0": h0,
                "hidden_1": h1,
            }
            res = sess.run(None, feed)
            if is_2d_stream:
                preds[t] = res[idx_pred][0]
                if idx_jump is not None:
                    jump_probs[t] = res[idx_jump][0]
                if idx_delta is not None:
                    delta_preds[t] = res[idx_delta][0]
            else:
                preds[t] = res[idx_pred][0, 0]
                if idx_jump is not None:
                    jump_probs[t] = res[idx_jump][0, 0]
                if idx_delta is not None:
                    delta_preds[t] = res[idx_delta][0, 0]

            if idx_h0 is not None:
                h0 = res[idx_h0]
            elif idx_delta is not None:
                h0 = res[3]
            elif idx_jump is not None:
                h0 = res[2]
            else:
                h0 = res[1]

            if idx_h1 is not None:
                h1 = res[idx_h1]
            elif idx_delta is not None:
                h1 = res[4]
            elif idx_jump is not None:
                h1 = res[3]
            else:
                h1 = res[2]

        return preds, (jump_probs if has_jump else None), (delta_preds if has_delta else None)

    # 2. Sequential feature state model (e.g. differential latch)
    elif "feat_state" in input_names:
        feat_buf = np.zeros((1, 1, 112), dtype=np.float32)
        feat_state = np.zeros((1, 2, 112), dtype=np.float32)
        prev_y = np.zeros((1, 1, 2), dtype=np.float32)

        for t in range(T):
            feat_buf[0, 0] = feats[t]
            feed = {
                "features": feat_buf,
                "feat_state": feat_state,
                "hidden_0": h0,
                "hidden_1": h1,
                "prev_y": prev_y,
            }
            res = sess.run(None, feed)
            preds[t] = res[0][0, 0]
            feat_state = res[1]
            h0 = res[2]
            h1 = res[3]
            prev_y = res[4]

        return preds, None, None

    # 3. 112-dim single step features
    elif "features" in input_names and sess.get_inputs()[0].shape == [1, 1, 112]:
        for t in range(T):
            xt = feats[t:t+1, :].reshape(1, 1, 112)
            feed = {
                "features": xt,
                "hidden_0": h0,
                "hidden_1": h1,
            }
            res = sess.run(None, feed)
            preds[t] = res[0][0, 0]
            if has_jump:
                jump_probs[t] = res[1][0, 0]
                h0 = res[2]
                h1 = res[3]
            else:
                h0 = res[1]
                h1 = res[2]

        return preds, (jump_probs if has_jump else None), None

    # 4. Full sequence batch model
    else:
        feed = {
            sess.get_inputs()[0].name: feats[None, ...],
            "hidden_0": h0,
            "hidden_1": h1,
        }
        res = sess.run(None, feed)
        preds = res[0][0]
        jump_p = res[1][0] if has_jump else None
        return preds, jump_p, None


def run_base_model_sequence(sess: ort.InferenceSession, feats: np.ndarray) -> np.ndarray:
    """Runs the baseline ResGRU sequence model."""
    h0 = np.zeros((1, 1, 128), dtype=np.float32)
    h1 = np.zeros((1, 1, 128), dtype=np.float32)
    input_name = sess.get_inputs()[0].name

    preds, _, _ = sess.run(None, {
        input_name: feats[None, ...],
        "hidden_0": h0,
        "hidden_1": h1,
    })
    return preds[0]


def plot_auxiliary_predictions(
    data_path: Path,
    sess_base: ort.InferenceSession | None,
    sess_aux: ort.InferenceSession,
    model_source_str: str,
    output_dir: Path,
    seq_idx: int = 0,
    model_display_name: str = "ResGRU Auxiliary (.zip)",
):
    """
    Figure 12 / 22: Macro Time-Series, Zoom Microstructure, Auxiliary Jump/Delta Detection, and Density.
    """
    print(f"Generating predictions plot for Sequence {seq_idx} ({model_display_name})...")
    pf = pq.ParquetFile(str(data_path))
    tbl = pf.read_row_group(seq_idx)
    feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
    targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

    # Inferences
    t0_start = time.time()
    p_aux, jmp_aux, delta_aux = run_auxiliary_sequence(sess_aux, feats)
    t_aux = time.time() - t0_start

    p_base = None
    if sess_base is not None:
        p_base = run_base_model_sequence(sess_base, feats)

    steps = np.arange(SEQUENCE_LENGTH)
    t0_s = targets[WARMUP:, 0]
    t1_s = targets[WARMUP:, 1]
    pa0_s = p_aux[WARMUP:, 0]
    pa1_s = p_aux[WARMUP:, 1]

    wp_a0 = weighted_pearson(t0_s, pa0_s)
    wp_a1 = weighted_pearson(t1_s, pa1_s)
    mean_a = 0.5 * (wp_a0 + wp_a1)

    wp_b0, wp_b1, mean_b = 0.0, 0.0, 0.0
    if p_base is not None:
        pb0_s = p_base[WARMUP:, 0]
        pb1_s = p_base[WARMUP:, 1]
        wp_b0 = weighted_pearson(t0_s, pb0_s)
        wp_b1 = weighted_pearson(t1_s, pb1_s)
        mean_b = 0.5 * (wp_b0 + wp_b1)

    # Figure Layout: 4 rows (Macro, Zoom t0, Auxiliary Jump Prob, Zoom t1 & Densities)
    fig = plt.figure(figsize=(18, 14), dpi=160)
    gs = fig.add_gridspec(4, 2, height_ratios=[1.1, 1.0, 0.7, 1.0])

    # 1. Macro Trajectory: Target t0 Across Full 20,000 Steps
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(steps, targets[:, 0], color=COLOR_T0, lw=1.2, alpha=0.85, label="Actual Target t0")
    if p_base is not None:
        ax1.plot(steps, p_base[:, 0], color=COLOR_BASE_P0, lw=1.0, linestyle="--", alpha=0.75, label=f"Base ResGRU (WP={wp_b0:.4f})")
    ax1.plot(steps, p_aux[:, 0], color=COLOR_AUX_P0, lw=1.3, label=f"{model_display_name} (WP={wp_a0:.4f})")
    ax1.axvspan(0, WARMUP, color="#fff2cc", alpha=0.6, label="Warmup Window (First 99 Steps - Unscored)")
    ax1.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0, label="Competition Clip (±2.0)")
    ax1.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax1.set_title(f"Macro Trajectory: Target t0 Over Full 20,000 Steps (Seq {seq_idx}) | {model_display_name} Mean WP: {mean_a:.4f} (Base: {mean_b:.4f})")
    ax1.set_ylabel("Target Return t0")
    ax1.set_xlim(0, 20000)
    ax1.set_ylim(-2.6, 2.6)
    ax1.legend(loc="upper right", ncol=5, framealpha=0.92)

    # 2. Zoomed Microstructure: Target 0 (Steps 2,000 to 2,600)
    ax2 = fig.add_subplot(gs[1, 0])
    z_slice = slice(2000, 2600)
    z_steps = steps[z_slice]
    ax2.step(z_steps, targets[z_slice, 0], color=COLOR_T0, lw=1.8, where="post", label="Actual t0 (Step Holds & Jumps)")
    if p_base is not None:
        ax2.plot(z_steps, p_base[z_slice, 0], color=COLOR_BASE_P0, lw=1.2, linestyle="--", label="Base ResGRU (Smoothed)")
    ax2.plot(z_steps, p_aux[z_slice, 0], color=COLOR_AUX_P0, lw=1.8, label=f"{model_display_name}")
    ax2.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax2.set_title("Zoom Microstructure: Target t0 (Step Hold & Jump Shock Tracking)")
    ax2.set_xlabel("Sequence Step")
    ax2.set_ylabel("Target Return")
    ax2.legend(loc="upper right", framealpha=0.92)

    # 3. Zoomed Microstructure: Target 1 (Steps 2,000 to 2,600)
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.step(z_steps, targets[z_slice, 1], color=COLOR_T1, lw=1.8, where="post", label="Actual t1 (Step Holds & Jumps)")
    if p_base is not None:
        ax3.plot(z_steps, p_base[z_slice, 1], color=COLOR_BASE_P1, lw=1.2, linestyle="--", label="Base ResGRU (Smoothed)")
    ax3.plot(z_steps, p_aux[z_slice, 1], color=COLOR_AUX_P1, lw=1.8, label=f"{model_display_name}")
    ax3.axhline(2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.axhline(-2.0, color=COLOR_CLIP, linestyle=":", lw=0.8)
    ax3.set_title("Zoom Microstructure: Target t1 (Anti-Symmetric Inverse Tracking)")
    ax3.set_xlabel("Sequence Step")
    ax3.set_ylabel("Target Return")
    ax3.legend(loc="upper right", framealpha=0.92)

    # 4. Synchronized Real-Time Auxiliary Multi-Task Jump & Delta Probability Heads
    ax_jump = fig.add_subplot(gs[2, :])
    if jmp_aux is not None:
        ax_jump.plot(z_steps, jmp_aux[z_slice, 0], color=COLOR_JUMP_T0, lw=1.6, label="Auxiliary Jump Prob Head: p_jump(t0)")
        ax_jump.plot(z_steps, jmp_aux[z_slice, 1], color=COLOR_JUMP_T1, lw=1.6, linestyle="-.", label="Auxiliary Jump Prob Head: p_jump(t1)")
        # Highlight actual jumps
        actual_jump_0 = np.abs(np.diff(targets[slice(1999, 2600), 0])) > 0.05
        jump_indices = z_steps[actual_jump_0]
        for ji in jump_indices:
            ax_jump.axvline(ji, color="#d32f2f", alpha=0.35, linestyle=":", lw=1.0)
        ax_jump.set_ylim(-0.05, 1.05)
        ax_jump.set_ylabel("P(Market Jump)")
        
        if delta_aux is not None:
            ax_d = ax_jump.twinx()
            ax_d.plot(z_steps, delta_aux[z_slice, 0], color="#00897b", lw=1.3, linestyle=":", label="Delta Head: Δ_pred(t0)")
            ax_d.set_ylabel("Predicted Return Delta (Δt0)", color="#00897b")
            ax_d.tick_params(axis='y', labelcolor="#00897b")
            ax_d.grid(False)

        ax_jump.set_title("Real-Time Multi-Task Jump & Delta Head Outputs (Synchronized with Ground Truth Market Shocks)")
        ax_jump.legend(loc="upper right", framealpha=0.92)
    else:
        ax_jump.text(0.5, 0.5, "Single Head Model (No Auxiliary Jump Probability Output)", ha="center", va="center")
        ax_jump.set_yticks([])
    ax_jump.set_xlim(z_steps[0], z_steps[-1])
    ax_jump.set_xlabel("Sequence Step")

    # 5. Amplitude Distribution & Peak Saturation: Target 0
    ax5 = fig.add_subplot(gs[3, 0])
    sns.kdeplot(t0_s, ax=ax5, color=COLOR_T0, lw=2.0, label=f"Actual t0 (std={np.std(t0_s):.2f})")
    if p_base is not None:
        sns.kdeplot(pb0_s, ax=ax5, color=COLOR_BASE_P0, lw=1.4, linestyle="--", label=f"Base ResGRU (std={np.std(pb0_s):.2f})")
    sns.kdeplot(pa0_s, ax=ax5, color=COLOR_AUX_P0, lw=2.0, label=f"{model_display_name} (std={np.std(pa0_s):.2f})")
    ax5.axvline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.axvline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax5.set_title("Amplitude Distribution & Peak Saturation: Target t0")
    ax5.set_xlabel("Prediction Value")
    ax5.set_ylabel("Density")
    ax5.set_xlim(-2.5, 2.5)
    ax5.legend(loc="upper right", framealpha=0.92)

    # 6. Amplitude Distribution & Peak Saturation: Target 1
    ax6 = fig.add_subplot(gs[3, 1])
    sns.kdeplot(t1_s, ax=ax6, color=COLOR_T1, lw=2.0, label=f"Actual t1 (std={np.std(t1_s):.2f})")
    if p_base is not None:
        sns.kdeplot(pb1_s, ax=ax6, color=COLOR_BASE_P1, lw=1.4, linestyle="--", label=f"Base ResGRU (std={np.std(pb1_s):.2f})")
    sns.kdeplot(pa1_s, ax=ax6, color=COLOR_AUX_P1, lw=2.0, label=f"{model_display_name} (std={np.std(pa1_s):.2f})")
    ax6.axvline(2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax6.axvline(-2.0, color=COLOR_CLIP, linestyle=":", lw=1.0)
    ax6.set_title("Amplitude Distribution & Peak Saturation: Target t1")
    ax6.set_xlabel("Prediction Value")
    ax6.set_ylabel("Density")
    ax6.set_xlim(-2.5, 2.5)
    ax6.legend(loc="upper right", framealpha=0.92)

    plt.tight_layout()
    primary_name = "22_mdn_resgru_direct_blend_predictions.png" if "mdn" in model_display_name.lower() else "12_resgru_auxiliary_predictions.png"
    save_path = output_dir / primary_name
    plt.savefig(save_path, bbox_inches="tight")
    plt.savefig(output_dir / "12_resgru_auxiliary_predictions.png", bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name} (Inference time: {t_aux:.2f}s)")


def plot_auxiliary_diagnostics(
    data_path: Path,
    sess_base: ort.InferenceSession | None,
    sess_aux: ort.InferenceSession,
    model_source_str: str,
    output_dir: Path,
    test_seqs: list[int] = [0, 1, 2, 3, 4],
    model_display_name: str = "ResGRU Auxiliary (.zip)",
):
    """
    Figure 13 / 23: Multi-Sequence Benchmark, Jump Velocity Tracking, Cross-Coupling, Residuals,
    Auxiliary Jump Discrimination, and Magnitude Stratification.
    """
    print(f"Generating diagnostics plot across {len(test_seqs)} sequences ({model_display_name})...")
    pf = pq.ParquetFile(str(data_path))

    all_t0, all_t1 = [], []
    all_pa0, all_pa1 = [], []
    all_pb0, all_pb1 = [], []
    all_jmp0, all_jmp1 = [], []
    bench_data = []

    for s_idx in test_seqs:
        tbl = pf.read_row_group(s_idx)
        feats = np.column_stack([tbl[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targets = np.column_stack([tbl[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)

        pa, jmp, d_pred = run_auxiliary_sequence(sess_aux, feats)
        pb = run_base_model_sequence(sess_base, feats) if sess_base is not None else None

        t0_s = targets[WARMUP:, 0]
        t1_s = targets[WARMUP:, 1]
        pa0_s = pa[WARMUP:, 0]
        pa1_s = pa[WARMUP:, 1]

        wp_a0 = weighted_pearson(t0_s, pa0_s)
        wp_a1 = weighted_pearson(t1_s, pa1_s)
        aux_mean = 0.5 * (wp_a0 + wp_a1)

        wp_b0, wp_b1, base_mean = 0.0, 0.0, 0.0
        if pb is not None:
            pb0_s = pb[WARMUP:, 0]
            pb1_s = pb[WARMUP:, 1]
            wp_b0 = weighted_pearson(t0_s, pb0_s)
            wp_b1 = weighted_pearson(t1_s, pb1_s)
            base_mean = 0.5 * (wp_b0 + wp_b1)
            all_pb0.append(pb0_s)
            all_pb1.append(pb1_s)

        bench_data.append({
            "seq": s_idx,
            "base_mean": base_mean,
            "aux_mean": aux_mean,
            "base_t0": wp_b0,
            "aux_t0": wp_a0,
            "base_t1": wp_b1,
            "aux_t1": wp_a1,
        })

        all_t0.append(t0_s)
        all_t1.append(t1_s)
        all_pa0.append(pa0_s)
        all_pa1.append(pa1_s)
        if jmp is not None:
            all_jmp0.append(jmp[WARMUP:, 0])
            all_jmp1.append(jmp[WARMUP:, 1])

    all_t0 = np.concatenate(all_t0)
    all_t1 = np.concatenate(all_t1)
    all_pa0 = np.concatenate(all_pa0)
    all_pa1 = np.concatenate(all_pa1)
    if all_pb0:
        all_pb0 = np.concatenate(all_pb0)
        all_pb1 = np.concatenate(all_pb1)
    has_jmp = len(all_jmp0) > 0
    if has_jmp:
        all_jmp0 = np.concatenate(all_jmp0)
        all_jmp1 = np.concatenate(all_jmp1)

    fig, axes = plt.subplots(3, 2, figsize=(16, 15), dpi=160)

    # 1. Multi-Sequence Benchmark Comparison
    ax1 = axes[0, 0]
    x = np.arange(len(bench_data))
    w = 0.35
    b_scores = [d["base_mean"] for d in bench_data]
    a_scores = [d["aux_mean"] for d in bench_data]
    ax1.bar(x - w/2, b_scores, width=w, color=COLOR_BASE_P0, label="Base ResGRU", alpha=0.85)
    ax1.bar(x + w/2, a_scores, width=w, color=COLOR_AUX_P0, label=f"{model_display_name}", alpha=0.85)
    for i in range(len(bench_data)):
        diff = a_scores[i] - b_scores[i]
        c = "#2e7d32" if diff >= 0 else "#c62828"
        ax1.text(x[i], max(b_scores[i], a_scores[i]) + 0.015, f"{diff:+.3f}", ha="center", fontsize=9, fontweight="bold", color=c)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Seq {d['seq']}" for d in bench_data])
    mean_b = np.mean(b_scores)
    mean_a = np.mean(a_scores)
    ax1.set_title(f"Validation Benchmark: Base ResGRU vs {model_display_name}\n(Mean Base: {mean_b:.4f} | Mean Aux: {mean_a:.4f} | Gain: {mean_a - mean_b:+.4f})")
    ax1.set_ylabel("Weighted Pearson (Mean t0 & t1)")
    ax1.set_ylim(0, max(max(a_scores), max(b_scores)) + 0.12)
    ax1.legend(loc="upper right", framealpha=0.92)

    # 2. Velocity Jump Shock Tracking (Delta p0 vs Delta t0)
    ax2 = axes[0, 1]
    dy0 = np.diff(all_t0)
    dpa0 = np.diff(all_pa0)
    jump_mask = np.abs(dy0) > 0.05

    r_jump_aux = np.corrcoef(dpa0[jump_mask], dy0[jump_mask])[0, 1]
    r_jump_base = np.nan
    if len(all_pb0) > 0:
        dpb0 = np.diff(all_pb0)
        r_jump_base = np.corrcoef(dpb0[jump_mask], dy0[jump_mask])[0, 1]

    sub_j = np.random.choice(np.where(jump_mask)[0], size=min(12000, np.sum(jump_mask)), replace=False)
    ax2.hexbin(dy0[sub_j], dpa0[sub_j], gridsize=45, cmap="YlGnBu", mincnt=1, bins="log", extent=(-2.0, 2.0, -2.0, 2.0))
    ax2.plot([-2, 2], [-2, 2], color="#333333", linestyle="--", lw=1.2, label="Identity (Δp = Δt)")
    base_str = f" ({r_jump_aux - r_jump_base:+.3f} vs Base r={r_jump_base:.3f})" if not np.isnan(r_jump_base) else ""
    ax2.set_title(f"Jump Velocity Tracking: Δp0 vs Δt0 During Market Shocks\nAux Velocity Corr: r={r_jump_aux:.3f}{base_str}")
    ax2.set_xlabel("Actual Target Shock (Δt0)")
    ax2.set_ylabel("Predicted Velocity (Δp0)")
    ax2.legend(loc="upper left", framealpha=0.92)

    # 3. Model Learned Cross-Coupling (p0 vs p1)
    ax3 = axes[1, 0]
    sub_all = np.random.choice(len(all_pa0), size=min(30000, len(all_pa0)), replace=False)
    ax3.hexbin(all_pa0[sub_all], all_pa1[sub_all], gridsize=50, cmap="Purples", mincnt=1, bins="log", extent=(-2.5, 2.5, -2.5, 2.5))
    r_aux_coupling = np.corrcoef(all_pa0, all_pa1)[0, 1]
    r_actual_coupling = np.corrcoef(all_t0, all_t1)[0, 1]
    ax3.set_title(f"Auxiliary Model Learned Cross-Coupling: p0 vs p1\nActual Target r = {r_actual_coupling:.3f} | Predicted r = {r_aux_coupling:.3f}")
    ax3.set_xlabel("Predicted Score p0")
    ax3.set_ylabel("Predicted Score p1")

    # 4. Residual Prediction Error Comparison (Actual - Predicted)
    ax4 = axes[1, 1]
    res_aux = all_t0 - all_pa0
    if len(all_pb0) > 0:
        res_base = all_t0 - all_pb0
        sns.kdeplot(res_base, ax=ax4, color=COLOR_BASE_P0, lw=1.6, linestyle="--", label=f"Base ResGRU Error (std={np.std(res_base):.3f})")
    sns.kdeplot(res_aux, ax=ax4, color=COLOR_AUX_P0, lw=2.0, label=f"{model_display_name} Error (std={np.std(res_aux):.3f})")
    ax4.axvline(0, color="#888888", linestyle="--", lw=0.8)
    ax4.set_title("Residual Prediction Error Distributions (Target t0)")
    ax4.set_xlabel("Error (Actual t0 - Predicted p0)")
    ax4.set_ylabel("Density")
    ax4.set_xlim(-3.0, 3.0)
    ax4.legend(loc="upper right", framealpha=0.92)

    # 5. Auxiliary Jump Head Discrimination Across Market Regimes
    ax5 = axes[2, 0]
    if has_jmp:
        dy0_abs = np.abs(np.diff(np.pad(all_t0, (1, 0), mode="edge")))
        quiet_mask = dy0_abs < 0.01
        mod_mask = (dy0_abs >= 0.05) & (dy0_abs < 0.30)
        shock_mask = dy0_abs >= 0.30

        p_quiet = all_jmp0[quiet_mask] if np.any(quiet_mask) else np.array([0.0])
        p_mod = all_jmp0[mod_mask] if np.any(mod_mask) else np.array([0.0])
        p_shock = all_jmp0[shock_mask] if np.any(shock_mask) else np.array([0.0])

        regimes = ["Flat Hold\n(|Δt| < 0.01)", "Standard Jump\n(0.05 ≤ |Δt| < 0.30)", "Extreme Shock\n(|Δt| ≥ 0.30)"]
        means = [float(np.mean(p_quiet)), float(np.mean(p_mod)), float(np.mean(p_shock))]
        medians = [float(np.median(p_quiet)), float(np.median(p_mod)), float(np.median(p_shock))]
        colors = ["#43a047", "#fb8c00", "#e53935"]

        bars = ax5.bar(regimes, means, color=colors, alpha=0.85, width=0.45)
        for b, m, med in zip(bars, means, medians):
            ax5.text(b.get_x() + b.get_width() / 2, m + 0.02, f"Mean: {m:.3f}\nMed: {med:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax5.set_ylim(0, 1.15)
        ax5.set_ylabel("Mean P(Market Jump Head)")
        ax5.set_title("Auxiliary Head Discrimination: P(Jump) Across Market Regimes")
    else:
        ax5.text(0.5, 0.5, "No Auxiliary Jump Head in ONNX model", ha="center", va="center")
        ax5.set_yticks([])

    # 6. Stratified MAE by Target Magnitude (Peak Error Analysis)
    ax6 = axes[2, 1]
    mag_bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5)]
    bin_labels = ["[0.0, 0.5)", "[0.5, 1.0)", "[1.0, 1.5)", "[1.5, 2.5] (Peaks)"]
    mae_base, mae_aux = [], []

    for low, high in mag_bins:
        mask = (np.abs(all_t0) >= low) & (np.abs(all_t0) < high)
        if np.sum(mask) > 0:
            mae_aux.append(np.mean(np.abs(res_aux[mask])))
            if len(all_pb0) > 0:
                mae_base.append(np.mean(np.abs(res_base[mask])))
            else:
                mae_base.append(0.0)
        else:
            mae_aux.append(0.0)
            mae_base.append(0.0)

    xb = np.arange(len(bin_labels))
    wb = 0.35
    if len(all_pb0) > 0:
        ax6.bar(xb - wb/2, mae_base, width=wb, color=COLOR_BASE_P0, label="Base ResGRU MAE", alpha=0.85)
    ax6.bar(xb + wb/2, mae_aux, width=wb, color=COLOR_AUX_P0, label=f"{model_display_name} MAE", alpha=0.85)
    for i in range(len(bin_labels)):
        if len(all_pb0) > 0 and mae_base[i] > 0:
            diff_mae = mae_aux[i] - mae_base[i]
            c = "#2e7d32" if diff_mae <= 0 else "#c62828"
            ax6.text(xb[i], max(mae_base[i], mae_aux[i]) + 0.02, f"{diff_mae:+.3f}", ha="center", fontsize=9, fontweight="bold", color=c)
    ax6.set_xticks(xb)
    ax6.set_xticklabels(bin_labels)
    ax6.set_title("Stratified Prediction Error (MAE) Across Target Amplitude |t0|")
    ax6.set_ylabel("Mean Absolute Error (MAE)")
    ax6.set_xlabel("Absolute Target Magnitude (|t0|)")
    ax6.legend(loc="upper left", framealpha=0.92)

    plt.tight_layout()
    primary_name = "23_mdn_resgru_direct_blend_diagnostics.png" if "mdn" in model_display_name.lower() else "13_resgru_auxiliary_diagnostics.png"
    save_path = output_dir / primary_name
    plt.savefig(save_path, bbox_inches="tight")
    plt.savefig(output_dir / "13_resgru_auxiliary_diagnostics.png", bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path.name}")


def main():
    if (ROOT / "mdn_resgru_direct_blend_t0focus.zip").exists():
        default_zip = ROOT / "mdn_resgru_direct_blend_t0focus.zip"
    elif (ROOT / "submission_mdn_direct_blend_t0focus.zip").exists():
        default_zip = ROOT / "submission_mdn_direct_blend_t0focus.zip"
    elif (ROOT / "submission_resgru_auxiliary (2).zip").exists():
        default_zip = ROOT / "submission_resgru_auxiliary (2).zip"
    else:
        default_zip = ROOT / "submission_resgru_auxiliary.zip"

    parser = argparse.ArgumentParser(description="Plotting and Diagnostics for ResConnectomeAuxiliaryGRU (.zip)")
    parser.add_argument("--zip-path", type=str, default=str(default_zip))
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--base-onnx", type=str, default=str(ROOT / "artifacts_resgru" / "resgru_seq.onnx"))
    parser.add_argument("--output-dir", type=str, default=str(ROOT / "eda" / "plots"))
    parser.add_argument("--seq-idx", type=int, default=0)
    parser.add_argument("--num-seqs", type=int, default=5)
    parser.add_argument("--brain-dir", type=str, default=None)
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.exists():
        if (ROOT / zip_path.name).exists():
            zip_path = ROOT / zip_path.name
        elif (Path(r"C:\Users\janag\Downloads") / zip_path.name).exists():
            zip_path = Path(r"C:\Users\janag\Downloads") / zip_path.name
        elif (ROOT / f"submission_{zip_path.name}").exists():
            zip_path = ROOT / f"submission_{zip_path.name}"
        elif (ROOT / "mdn_resgru_direct_blend_t0focus.zip").exists():
            zip_path = ROOT / "mdn_resgru_direct_blend_t0focus.zip"

    artifacts_dir = ROOT / "artifacts_resgru_auxiliary"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine display name
    name_l = zip_path.name.lower()
    if "mdn" in name_l and "t0focus" in name_l:
        model_display_name = "MDN Direct Blend (T0-Focus)"
    elif "mdn" in name_l:
        model_display_name = "MDN Direct Blend"
    elif "(2)" in name_l:
        model_display_name = "ResGRU Auxiliary (2)"
    else:
        model_display_name = "ResGRU Auxiliary"

    # Resolve dataset
    if args.data_path is not None:
        data_path = Path(args.data_path)
    else:
        valid_p = ROOT / "datasets" / "valid.parquet"
        train_p = ROOT / "datasets" / "train.parquet"
        data_path = valid_p if valid_p.exists() else train_p

    base_onnx = Path(args.base_onnx)
    sess_base = None
    if base_onnx.exists():
        try:
            sess_base = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
            print(f"Loaded Base ResGRU model: {base_onnx.name}")
        except Exception as e:
            print(f"Warning: Failed to load Base ResGRU model: {e}")

    sess_aux, model_source_str = load_auxiliary_session(zip_path, artifacts_dir)

    print("=" * 75)
    print(f" {model_display_name} Comprehensive Diagnostic Suite")
    print(f" Model Source: {model_source_str}")
    print(f" Dataset:      {data_path}")
    print(f" Output Dir:   {output_dir}")
    print("=" * 75)

    # 1. Predictions plot (Figure 12 / 22)
    plot_auxiliary_predictions(
        data_path=data_path,
        sess_base=sess_base,
        sess_aux=sess_aux,
        model_source_str=model_source_str,
        output_dir=output_dir,
        seq_idx=args.seq_idx,
        model_display_name=model_display_name,
    )

    # 2. Diagnostics plot (Figure 13 / 23)
    test_seqs = list(range(args.num_seqs))
    plot_auxiliary_diagnostics(
        data_path=data_path,
        sess_base=sess_base,
        sess_aux=sess_aux,
        model_source_str=model_source_str,
        output_dir=output_dir,
        test_seqs=test_seqs,
        model_display_name=model_display_name,
    )

    # Copy to IDE conversation artifact directory if available
    brain_dir = Path(args.brain_dir) if args.brain_dir else Path(r"C:\Users\janag\.gemini\antigravity-ide\brain\1f36fe51-c191-400e-b54f-65b59a96dc27")
    try:
        brain_dir.mkdir(parents=True, exist_ok=True)
        (brain_dir / "eda_plots").mkdir(parents=True, exist_ok=True)
        all_plots = [
            "12_resgru_auxiliary_predictions.png",
            "13_resgru_auxiliary_diagnostics.png",
            "22_mdn_resgru_direct_blend_predictions.png",
            "23_mdn_resgru_direct_blend_diagnostics.png",
        ]
        for f in all_plots:
            src_f = output_dir / f
            if src_f.exists():
                shutil.copy(src_f, brain_dir / f)
                shutil.copy(src_f, brain_dir / "eda_plots" / f)
        print(f"Successfully mirrored plots to brain directory: {brain_dir}")
    except Exception as e:
        print(f"Notice: Brain directory copy bypassed: {e}")

    print("=" * 75)
    print(" Diagnostic plotting suite complete!")
    print("=" * 75)


if __name__ == "__main__":
    main()
