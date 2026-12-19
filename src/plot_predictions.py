#!/usr/bin/env python3
"""Create a multi-panel forecast diagnostic dashboard for the Connectome task.

The layout is designed to resemble a research/competition diagnostic report:
  1. Full-sequence macro trajectory (target t0).
  2. Zoomed target-vs-prediction microstructure for t0 and t1.
  3. Jump probability vs actual target shocks.
  4. Amplitude distribution / peak coverage for t0 and t1.

The primary --submission should be an Experiment C ZIP/folder produced by the
trainer. An optional --baseline can be another compatible ONNX submission.
Compatible packages are supported when they use the same stateful ONNX inputs
(stream_features, hidden_0, hidden_1) and either:
  - Experiment C constants: CAL_ALPHA, CAL_BETA, TRANSITION_MIX; or
  - legacy jump-filter constants: BASE_RATES, JUMP_GAINS; or
  - neither, in which case its ONNX prediction output is plotted unfiltered.

Example (Windows CMD):
  python src/plot_predictions.py --submission submission_transition_resgru.zip \
      --baseline submission_resgru_auxiliary.zip --valid datasets/valid.parquet \
      --seq-index 0 --zoom-start 2000 --zoom-end 2600 --out-dir prediction_plots

Example (PowerShell/Linux):
  python src/plot_predictions.py --submission submission_transition_resgru.zip \
      --baseline submission_resgru_auxiliary.zip --valid datasets/valid.parquet \
      --seq-index 0 --zoom-start 2000 --zoom-end 2600 --out-dir prediction_plots
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, Optional, Tuple, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq


# Colors are kept consistent between panels.
C_ACTUAL = "#1682d4"
C_BASE = "#a88f83"
C_DIRECT = "#8aa3b8"
C_MODEL = "#078b96"
C_MODEL_ALT = "#d81b60"
C_JUMP = "#ff7900"
C_SHOCK = "#aeb8c2"
C_WARMUP = "#f4c46b"
C_LIMIT = "#ed4545"


def import_repo_utils(project_root: Optional[str]):
    """Find and import the repository's utils.py without assuming script location."""
    candidates = []
    if project_root:
        candidates.append(Path(project_root).expanduser().resolve())
    cwd = Path.cwd().resolve()
    candidates.extend([cwd, *cwd.parents])
    script_dir = Path(__file__).resolve().parent
    candidates.extend([script_dir, *script_dir.parents])
    seen = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "utils.py").is_file():
            sys.path.insert(0, str(candidate))
            import utils  # type: ignore
            return utils
    raise FileNotFoundError(
        "Could not find repository utils.py. Run from the project root or pass "
        "--project-root PATH_TO_REPOSITORY."
    )


def _extract_array(source: str, name: str, required: bool = False) -> Optional[np.ndarray]:
    pattern = rf"(?m)^\s*{re.escape(name)}\s*=\s*np\.array\(\[([^\]]+)\]"
    match = re.search(pattern, source)
    if not match:
        if required:
            raise ValueError(f"Could not find {name} in packaged solution.py")
        return None
    values = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", match.group(1))
    if not values:
        if required:
            raise ValueError(f"Could not parse {name} in packaged solution.py")
        return None
    return np.asarray([float(v) for v in values], dtype=np.float32)


def _extract_scalar(source: str, name: str, default: Optional[float] = None) -> Optional[float]:
    match = re.search(
        rf"(?m)^\s*{re.escape(name)}\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)",
        source,
    )
    if not match:
        return default
    return float(match.group(1))


def _load_package(path_str: str) -> Tuple[ort.InferenceSession, str, str]:
    """Return ONNX session, generated solution source, and package label."""
    path = Path(path_str).expanduser().resolve()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if path.is_dir():
        model_path = path / "model.onnx"
        solution_path = path / "solution.py"
        if not model_path.is_file() or not solution_path.is_file():
            raise FileNotFoundError(f"Expected model.onnx and solution.py inside {path}")
        session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        source = solution_path.read_text(encoding="utf-8")
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Submission package not found: {path}")
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "model.onnx" not in names or "solution.py" not in names:
                raise ValueError(f"{path.name} must contain model.onnx and solution.py")
            model_bytes = zf.read("model.onnx")
            source = zf.read("solution.py").decode("utf-8")
        session = ort.InferenceSession(
            model_bytes, sess_options=options, providers=["CPUExecutionProvider"]
        )
    return session, source, path.stem


def load_sequence(valid_path: str, seq_index: int, feature_columns, target_columns):
    pf = pq.ParquetFile(valid_path)
    if seq_index < 0 or seq_index >= pf.num_row_groups:
        raise IndexError(
            f"--seq-index {seq_index} is out of range; {pf.num_row_groups} row groups "
            f"exist (valid indices 0..{pf.num_row_groups - 1})."
        )
    columns = list(feature_columns) + list(target_columns) + ["is_scored"]
    table = pf.read_row_group(seq_index, columns=columns, use_threads=False)
    features = np.column_stack(
        [table[c].to_numpy(zero_copy_only=False) for c in feature_columns]
    ).astype(np.float32, copy=False)
    targets = np.column_stack(
        [table[c].to_numpy(zero_copy_only=False) for c in target_columns]
    ).astype(np.float32, copy=False)
    is_scored = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool)
    return features, targets, is_scored


def _find_output(output_by_name: Dict[str, np.ndarray], candidates, required=True):
    for candidate in candidates:
        if candidate in output_by_name:
            return output_by_name[candidate]
    if required:
        raise ValueError(
            f"Could not find any ONNX output among {candidates}. Available outputs: "
            f"{list(output_by_name)}"
        )
    return None


def infer_package(session: ort.InferenceSession, source: str, features: np.ndarray) -> Dict[str, np.ndarray]:
    """Run a stateful ONNX package with Experiment C or legacy jump filtering."""
    n_steps, n_features = features.shape
    if n_features != 112:
        raise ValueError(f"Expected 112 input features, found {n_features}")
    if not np.isfinite(features).all():
        raise ValueError("Feature matrix contains NaN or infinite values")

    inputs_meta = {item.name: item for item in session.get_inputs()}
    if not all(name in inputs_meta for name in ("stream_features", "hidden_0", "hidden_1")):
        raise ValueError(
            "This plotting script expects ONNX inputs named stream_features, hidden_0, "
            "and hidden_1. The supplied package uses a different input interface."
        )

    ema_alpha = float(_extract_scalar(source, "EMA_ALPHA", 0.10))
    cal_alpha = _extract_array(source, "CAL_ALPHA")
    cal_beta = _extract_array(source, "CAL_BETA")
    transition_mix = _extract_array(source, "TRANSITION_MIX")
    base_rates = _extract_array(source, "BASE_RATES")
    jump_gains = _extract_array(source, "JUMP_GAINS")

    # Get recurrent width from ONNX metadata when available; 128 is the model default.
    def hidden_width(name: str) -> int:
        shape = inputs_meta[name].shape
        for dim in reversed(shape):
            if isinstance(dim, int) and dim > 1:
                return dim
        return 128

    h0 = np.zeros((1, 1, hidden_width("hidden_0")), dtype=np.float32)
    h1 = np.zeros((1, 1, hidden_width("hidden_1")), dtype=np.float32)
    stream = np.zeros((1, 1, n_features * 3), dtype=np.float32)
    prev_x = features[0].copy()
    ema_x = features[0].copy()
    prev_direct = np.zeros(2, dtype=np.float32)
    filt_y = np.zeros(2, dtype=np.float32)

    direct_all = np.empty((n_steps, 2), dtype=np.float32)
    final_all = np.empty((n_steps, 2), dtype=np.float32)
    jump_all = np.zeros((n_steps, 2), dtype=np.float32)
    delta_all = np.zeros((n_steps, 2), dtype=np.float32)
    transition_all = np.empty((n_steps, 2), dtype=np.float32)

    output_names = [x.name for x in session.get_outputs()]
    for t in range(n_steps):
        state = features[t]
        if t == 0:
            dx = np.zeros_like(state)
            deviation = np.zeros_like(state)
        else:
            ema_x += ema_alpha * (state - ema_x)
            dx = state - prev_x
            deviation = state - ema_x
        stream[0, 0, :n_features] = state
        stream[0, 0, n_features:2 * n_features] = dx
        stream[0, 0, 2 * n_features:] = deviation
        prev_x[:] = state

        out_values = session.run(
            None,
            {"stream_features": stream, "hidden_0": h0, "hidden_1": h1},
        )
        out = dict(zip(output_names, out_values))
        h0 = _find_output(out, ["next_hidden_0", "hidden_0_out", "new_hidden_0"])
        h1 = _find_output(out, ["next_hidden_1", "hidden_1_out", "new_hidden_1"])

        prediction = _find_output(out, ["direct_prediction", "prediction", "pred", "y_pred"])[0, 0]
        jump = _find_output(out, ["jump_prob", "jump_probability", "p_jump"], required=False)
        if jump is not None:
            jump = np.asarray(jump[0, 0], dtype=np.float32)
        else:
            jump = np.zeros(2, dtype=np.float32)
        delta = _find_output(out, ["delta_prediction", "delta", "delta_pred"], required=False)
        if delta is not None:
            delta = np.asarray(delta[0, 0], dtype=np.float32)
        else:
            delta = np.zeros(2, dtype=np.float32)

        if transition_mix is not None:
            if t == 0:
                transition = np.asarray(prediction, dtype=np.float32).copy()
                blend = np.asarray(prediction, dtype=np.float32).copy()
            else:
                transition = prev_direct + jump * delta
                blend = (1.0 - transition_mix) * prediction + transition_mix * transition
            raw_final = blend
            if cal_alpha is not None and cal_beta is not None:
                final = np.clip(raw_final * cal_alpha + cal_beta, -2.0, 2.0)
            else:
                final = np.clip(raw_final, -2.0, 2.0)
            prev_direct[:] = prediction
        elif base_rates is not None and jump_gains is not None and jump is not None:
            # Legacy auxiliary submission: ONNX prediction is already calibrated;
            # BASE_RATES + JUMP_GAINS drive a stateful exponential filter.
            prediction = np.asarray(prediction, dtype=np.float32)
            if t == 0:
                filt_y[:] = prediction
            else:
                gain = np.clip(base_rates + jump_gains * jump, 0.05, 1.0)
                filt_y[:] = (1.0 - gain) * filt_y + gain * prediction
            transition = prediction.copy()
            final = filt_y.copy()
        else:
            # Generic stateful prediction package without special post-processing.
            transition = np.asarray(prediction, dtype=np.float32).copy()
            final = np.asarray(prediction, dtype=np.float32).copy()

        direct_all[t] = prediction
        final_all[t] = final
        jump_all[t] = jump
        delta_all[t] = delta
        transition_all[t] = transition

    return {
        "direct": direct_all,
        "final": final_all,
        "jump_prob": jump_all,
        "delta_pred": delta_all,
        "transition": transition_all,
    }


def safe_wp(weighted_pearson, y: np.ndarray, p: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    valid = mask & np.isfinite(y) & np.isfinite(p)
    if valid.sum() < 2:
        return float("nan")
    return float(weighted_pearson(y[valid], p[valid]))


def kde_or_density(ax, values: np.ndarray, label: str, color: str, x_grid: np.ndarray, linewidth=1.7):
    """Draw a KDE when SciPy is installed; fall back to a density histogram."""
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 3:
        return
    std = float(np.std(vals))
    label_with_std = f"{label} (std={std:.2f})"
    try:
        from scipy.stats import gaussian_kde
        if vals.size > 25000:
            rng = np.random.default_rng(42)
            vals_kde = rng.choice(vals, size=25000, replace=False)
        else:
            vals_kde = vals
        if np.std(vals_kde) > 1e-8:
            kde = gaussian_kde(vals_kde)
            ax.plot(x_grid, kde(x_grid), label=label_with_std, color=color, linewidth=linewidth)
            return
    except Exception:
        pass
    ax.hist(vals, bins=80, density=True, histtype="step", label=label_with_std,
            color=color, linewidth=linewidth)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a competition-style prediction diagnostic dashboard.")
    parser.add_argument("--submission", required=True,
                        help="Experiment C submission ZIP or extracted package directory")
    parser.add_argument("--baseline", default=None,
                        help="Optional compatible ONNX submission ZIP/directory to compare against")
    parser.add_argument("--valid", default="datasets/valid.parquet",
                        help="Validation Parquet file (default: datasets/valid.parquet)")
    parser.add_argument("--seq-index", type=int, default=0,
                        help="Zero-based validation Parquet row-group index")
    parser.add_argument("--zoom-start", type=int, default=2000,
                        help="First step in the two target zoom panels (default: 2000)")
    parser.add_argument("--zoom-end", type=int, default=2600,
                        help="Exclusive end step for zoom panels and jump panel (default: 2600)")
    parser.add_argument("--tau", type=float, default=0.05,
                        help="Ground-truth jump threshold |y[t]-y[t-1]| > tau")
    parser.add_argument("--jump-threshold", type=float, default=0.5,
                        help="Jump-probability threshold for predicted jump markers")
    parser.add_argument("--jump-target", type=int, choices=[0, 1], default=0,
                        help="Which target's jump detector to show in the shock panel")
    parser.add_argument("--out-dir", default="prediction_plots",
                        help="Output directory for PNG and CSV files")
    parser.add_argument("--project-root", default=None,
                        help="Repository root containing utils.py")
    args = parser.parse_args()

    utils = import_repo_utils(args.project_root)
    feature_columns = list(utils.FEATURE_COLUMNS)
    target_columns = list(utils.TARGET_COLUMNS)
    warmup = int(utils.WARMUP)
    weighted_pearson = utils.weighted_pearson

    features, targets, is_scored = load_sequence(
        args.valid, args.seq_index, feature_columns, target_columns
    )
    n_steps = len(features)
    if n_steps == 0:
        raise ValueError("Selected validation sequence is empty")

    model_session, model_source, model_label = _load_package(args.submission)
    model = infer_package(model_session, model_source, features)

    baseline = None
    baseline_label = None
    if args.baseline:
        base_session, base_source, baseline_label = _load_package(args.baseline)
        baseline = infer_package(base_session, base_source, features)

    steps = np.arange(n_steps)
    scored = is_scored & (steps >= warmup)
    true_delta = np.zeros_like(targets, dtype=np.float32)
    true_delta[1:] = targets[1:] - targets[:-1]
    true_jump = np.abs(true_delta) > float(args.tau)
    true_jump[0, :] = False

    target_names = [str(x) for x in target_columns]
    score_model = [safe_wp(weighted_pearson, targets[:, j], model["final"][:, j], scored) for j in range(2)]
    score_direct = [safe_wp(weighted_pearson, targets[:, j], model["direct"][:, j], scored) for j in range(2)]
    score_base = None
    if baseline is not None:
        score_base = [safe_wp(weighted_pearson, targets[:, j], baseline["final"][:, j], scored) for j in range(2)]

    # The full-sequence trajectory is always shown, independent of the zoom window.
    z0 = max(0, min(int(args.zoom_start), n_steps - 1))
    z1 = max(z0 + 1, min(int(args.zoom_end), n_steps))
    zoom = slice(z0, z1)
    zoom_steps = steps[zoom]
    jump_j = int(args.jump_target)

    fig = plt.figure(figsize=(19, 13.6), constrained_layout=True)
    grid = fig.add_gridspec(4, 2, height_ratios=[1.10, 1.08, 0.95, 0.95])
    ax_macro = fig.add_subplot(grid[0, :])
    ax_zoom0 = fig.add_subplot(grid[1, 0])
    ax_zoom1 = fig.add_subplot(grid[1, 1], sharex=ax_zoom0)
    ax_jump = fig.add_subplot(grid[2, :])
    ax_dist0 = fig.add_subplot(grid[3, 0])
    ax_dist1 = fig.add_subplot(grid[3, 1])

    mean_model_wp = float(np.nanmean(score_model))
    if score_base is None:
        gain_text = ""
    else:
        mean_base_wp = float(np.nanmean(score_base))
        gain_text = f" | ΔWP={mean_model_wp - mean_base_wp:+.4f}"

    fig.suptitle(
        f"Prediction Diagnostics: Target {target_names[0]} | Full {n_steps:,} Steps "
        f"(Seq {args.seq_index}){gain_text}",
        fontsize=15, fontweight="bold"
    )

    # 1. Macro trajectory, target 0 across the entire sequence.
    ax_macro.plot(steps, targets[:, 0], label=f"Actual {target_names[0]}",
                  color=C_ACTUAL, linewidth=0.85, alpha=0.85)
    if baseline is not None:
        ax_macro.plot(steps, baseline["final"][:, 0], label=f"Baseline model (WP={score_base[0]:.4f})",
                      color=C_BASE, linewidth=0.75, alpha=0.9, linestyle="--")
    if not np.allclose(model["direct"][:, 0], model["final"][:, 0], equal_nan=True):
        ax_macro.plot(steps, model["direct"][:, 0], label=f"{model_label} direct (WP={score_direct[0]:.4f})",
                      color=C_DIRECT, linewidth=0.65, alpha=0.65, linestyle="--")
    ax_macro.plot(steps, model["final"][:, 0], label=f"Model final (WP={score_model[0]:.4f})",
                  color=C_MODEL, linewidth=0.85, alpha=0.9)
    if warmup > 0:
        ax_macro.axvspan(0, min(warmup, n_steps), color=C_WARMUP, alpha=0.20,
                         label=f"Warmup ({warmup:,} steps, unscored)")
    ax_macro.axhline(2.0, color=C_LIMIT, linestyle=":", linewidth=0.9)
    ax_macro.axhline(-2.0, color=C_LIMIT, linestyle=":", linewidth=0.9)
    ax_macro.set_title(
        f"Macro Trajectory: {target_names[0]} Across Full {n_steps:,} Steps | "
        f"Final WP={score_model[0]:.4f}{gain_text}", fontsize=11, fontweight="bold"
    )
    ax_macro.set_ylabel("Target return")
    ax_macro.set_xlim(0, max(1, n_steps - 1))
    ax_macro.grid(True, alpha=0.22, linestyle="--")
    ax_macro.legend(loc="upper right", ncols=4, fontsize=8, framealpha=0.9)

    # 2. Zoom microstructure for both targets.
    for j, ax in enumerate((ax_zoom0, ax_zoom1)):
        actual = targets[zoom, j]
        ax.step(zoom_steps, actual, where="post", label=f"Actual {target_names[j]} (step jumps)",
                color=C_ACTUAL if j == 0 else C_JUMP, linewidth=1.25)
        if baseline is not None:
            ax.plot(zoom_steps, baseline["final"][zoom, j], label=f"Baseline (WP={score_base[j]:.4f})",
                    color=C_BASE, linewidth=1.0, linestyle="--", alpha=0.95)
        ax.plot(zoom_steps, model["direct"][zoom, j], label=f"Direct head (WP={score_direct[j]:.4f})",
                color=C_DIRECT, linewidth=0.9, linestyle="--", alpha=0.9)
        ax.plot(zoom_steps, model["final"][zoom, j], label=f"Final model (WP={score_model[j]:.4f})",
                color=C_MODEL if j == 0 else C_MODEL_ALT, linewidth=1.15)
        if warmup > z0:
            ax.axvspan(z0, min(z1, warmup), color=C_WARMUP, alpha=0.20)
        ax.axhline(2.0, color=C_LIMIT, linestyle=":", linewidth=0.8)
        ax.axhline(-2.0, color=C_LIMIT, linestyle=":", linewidth=0.8)
        ax.set_title(f"Zoom Microstructure: {target_names[j]} | Actual vs Predictions", fontsize=10.5, fontweight="bold")
        ax.set_ylabel("Score / target")
        ax.set_xlabel("Sequence step")
        ax.grid(True, alpha=0.22, linestyle="--")
        ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
        ax.margins(x=0)

    # 3. Actual shocks on the left axis and the jump-head probability on the right.
    actual_shock = np.abs(true_delta[zoom, jump_j])
    probs = model["jump_prob"][zoom, jump_j]
    ax_jump.fill_between(zoom_steps, 0, actual_shock, step="post", color=C_SHOCK, alpha=0.52,
                         label=f"True |Δ{target_names[jump_j]}|")
    ax_jump.plot(zoom_steps, actual_shock, color="#687784", linewidth=0.75, alpha=0.75,
                 drawstyle="steps-post")
    ax_jump.axhline(args.tau, color=C_LIMIT, linestyle=":", linewidth=1.0,
                    label=f"Jump threshold |Δ|>{args.tau:g}")
    ax_jump.set_ylabel("Absolute target shock |Δ|")
    ax_jump.set_xlabel("Sequence step")
    ax_jump.set_title(
        f"Jump Detection: Predicted Probability vs Actual Target Shocks ({target_names[jump_j]})",
        fontsize=10.5, fontweight="bold"
    )
    ax_jump.grid(True, alpha=0.22, linestyle="--")
    ax_jump.set_xlim(z0, z1 - 1)
    ax_jump_right = ax_jump.twinx()
    ax_jump_right.plot(zoom_steps, probs, color=C_JUMP, linewidth=1.0,
                       label=f"Predicted P(jump {target_names[jump_j]})")
    ax_jump_right.axhline(args.jump_threshold, color=C_JUMP, linestyle="--", linewidth=0.8, alpha=0.65,
                          label=f"Probability threshold {args.jump_threshold:g}")
    ax_jump_right.set_ylim(-0.03, 1.05)
    ax_jump_right.set_ylabel("Jump probability", color=C_JUMP)
    ax_jump_right.tick_params(axis="y", labelcolor=C_JUMP)
    left_h, left_l = ax_jump.get_legend_handles_labels()
    right_h, right_l = ax_jump_right.get_legend_handles_labels()
    ax_jump.legend(left_h + right_h, left_l + right_l, loc="upper right", ncols=4, fontsize=8, framealpha=0.9)
    if warmup > z0:
        ax_jump.axvspan(z0, min(z1, warmup), color=C_WARMUP, alpha=0.14)

    # 4. Amplitude distributions with score-window filtering and +/-2 peak limits.
    x_grid = np.linspace(-2.5, 2.5, 350)
    for j, ax in enumerate((ax_dist0, ax_dist1)):
        kde_or_density(ax, targets[scored, j], f"Actual {target_names[j]}",
                       C_ACTUAL if j == 0 else C_JUMP, x_grid)
        if baseline is not None:
            kde_or_density(ax, baseline["final"][scored, j], f"Baseline", C_BASE, x_grid, linewidth=1.55)
        kde_or_density(ax, model["final"][scored, j], "Model final", C_MODEL if j == 0 else C_MODEL_ALT,
                       x_grid, linewidth=1.8)
        ax.axvline(-2.0, color=C_LIMIT, linestyle=":", linewidth=0.8)
        ax.axvline(2.0, color=C_LIMIT, linestyle=":", linewidth=0.8)
        ax.set_xlim(-2.5, 2.5)
        ax.set_title(
            f"Amplitude Distribution & Peak Coverage: {target_names[j]} "
            f"(Actual std={np.std(targets[scored, j]):.2f})",
            fontsize=10.2, fontweight="bold"
        )
        ax.set_xlabel("Prediction value")
        ax.set_ylabel("Density")
        ax.grid(True, alpha=0.22, linestyle="--")
        ax.legend(loc="upper right", fontsize=7.8, framealpha=0.92)

    png_path = Path(args.out_dir).expanduser().resolve() / f"seq_{args.seq_index:04d}_dashboard.png"
    csv_path = png_path.with_name(f"seq_{args.seq_index:04d}_diagnostics.csv")
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=180, facecolor="white")
    plt.close(fig)

    # The CSV makes per-step errors and jump events easy to inspect independently.
    columns: Dict[str, np.ndarray] = {
        "step": steps,
        "is_scored": is_scored.astype(np.uint8),
        "scored_after_warmup": scored.astype(np.uint8),
    }
    for j, name in enumerate(target_names):
        columns[f"target_{name}"] = targets[:, j]
        columns[f"model_direct_{name}"] = model["direct"][:, j]
        columns[f"model_final_{name}"] = model["final"][:, j]
        columns[f"jump_probability_{name}"] = model["jump_prob"][:, j]
        columns[f"actual_delta_{name}"] = true_delta[:, j]
        columns[f"actual_abs_delta_{name}"] = np.abs(true_delta[:, j])
        columns[f"actual_jump_{name}"] = true_jump[:, j].astype(np.uint8)
        columns[f"predicted_delta_{name}"] = model["delta_pred"][:, j]
        columns[f"transition_candidate_{name}"] = model["transition"][:, j]
        if baseline is not None:
            columns[f"baseline_final_{name}"] = baseline["final"][:, j]
            columns[f"baseline_jump_probability_{name}"] = baseline["jump_prob"][:, j]

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns.keys())
        writer.writerows(zip(*columns.values()))

    print("=" * 78)
    print(f"Sequence row group: {args.seq_index} | steps: {n_steps:,} | scored: {int(scored.sum()):,}")
    print(f"Zoom window: [{z0}, {z1}) | target jump threshold tau={args.tau:g}")
    print(f"Primary model: {model_label}")
    for j, name in enumerate(target_names):
        print(f"  {name}: direct WP={score_direct[j]:.5f} | final WP={score_model[j]:.5f}")
        valid_jumps = scored[1:] & scored[:-1]
        jump_eval = true_jump[1:, j][valid_jumps]
        prob_eval = model["jump_prob"][1:, j][valid_jumps]
        pred_event = prob_eval >= args.jump_threshold
        tp = int(np.sum(pred_event & jump_eval))
        fp = int(np.sum(pred_event & ~jump_eval))
        fn = int(np.sum(~pred_event & jump_eval))
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(f"     jump P/R/F1={precision:.3f}/{recall:.3f}/{f1:.3f}; actual jumps={int(jump_eval.sum())}")
    if baseline is not None:
        print(f"Baseline model: {baseline_label}")
        for j, name in enumerate(target_names):
            print(f"  {name}: baseline final WP={score_base[j]:.5f} | gain={score_model[j]-score_base[j]:+.5f}")
    print(f"Saved dashboard: {png_path}")
    print(f"Saved per-timestep CSV: {csv_path}")
    print("=" * 78)


if __name__ == "__main__":
    main()
