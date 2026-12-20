#!/usr/bin/env python3
r"""Validation-wide diagnostics for a packaged Hold-or-Jump ResGRU submission.

Computes:
  1) Jump precision/recall/F1/average precision (PR-AUC-style AP) per target.
  2) Delta-head errors and direction accuracy on actual jump events.
  3) Weighted Pearson (WP) for direct-only, deployed soft-gate, and hard-gate
     forecasts over all scored rows, true-jump rows, and quiet rows.

The ONNX model is executed one step at a time with recurrent state carried across
all steps, matching the competition submission interface. The script streams one
Parquet sequence at a time to keep RAM bounded.

Example (PowerShell):
  python src\diagnose_hold_jump.py --submission submission_hold_jump_resgru.zip \
      --valid datasets\valid.parquet --n-seqs 256 --out-dir diagnostics_hold_jump

A 256-sequence run can take several minutes because the model is recurrent and
must be called sequentially for every timestep. Start with --n-seqs 8 to smoke-test.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
import time
import zipfile
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq


def import_repo_utils(project_root: Optional[str]):
    """Find repo utils.py without assuming where this script was placed."""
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
        "Could not find repository utils.py. Run this script from your repository "
        "root or pass --project-root PATH_TO_REPOSITORY."
    )


def parse_scalar(source: str, name: str, default: Optional[float] = None) -> Optional[float]:
    pat = rf"(?m)^\s*{re.escape(name)}\s*=\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    match = re.search(pat, source)
    return float(match.group(1)) if match else default


def parse_array(source: str, name: str, default: Optional[Sequence[float]] = None,
                required: bool = False) -> np.ndarray:
    pat = rf"(?m)^\s*{re.escape(name)}\s*=\s*np\.array\(\[([^\]]+)\]"
    match = re.search(pat, source)
    if not match:
        if required:
            raise ValueError(f"Could not find {name} in packaged solution.py")
        if default is None:
            return np.asarray([], dtype=np.float32)
        return np.asarray(default, dtype=np.float32)
    nums = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", match.group(1))
    if not nums:
        raise ValueError(f"Could not parse {name} in packaged solution.py")
    return np.asarray([float(x) for x in nums], dtype=np.float32)


def load_submission(package_path: str):
    """Load ONNX Runtime session and generated solution constants from ZIP/folder."""
    path = Path(package_path).expanduser().resolve()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if path.is_dir():
        model_path = path / "model.onnx"
        solution_path = path / "solution.py"
        if not model_path.is_file() or not solution_path.is_file():
            raise FileNotFoundError(f"Expected model.onnx and solution.py in {path}")
        session = ort.InferenceSession(str(model_path), sess_options=options,
                                       providers=["CPUExecutionProvider"])
        source = solution_path.read_text(encoding="utf-8")
    else:
        if not path.is_file():
            raise FileNotFoundError(f"Submission not found: {path}")
        with zipfile.ZipFile(path, "r") as zf:
            names = set(zf.namelist())
            if "model.onnx" not in names or "solution.py" not in names:
                raise ValueError("Submission ZIP must contain model.onnx and solution.py")
            model_bytes = zf.read("model.onnx")
            source = zf.read("solution.py").decode("utf-8")
        session = ort.InferenceSession(model_bytes, sess_options=options,
                                       providers=["CPUExecutionProvider"])

    settings = {
        "ema_alpha": float(parse_scalar(source, "EMA_ALPHA", 0.10)),
        "cal_alpha": parse_array(source, "CAL_ALPHA", default=[1.0, 1.0]),
        "cal_beta": parse_array(source, "CAL_BETA", default=[0.0, 0.0]),
        "delta_gain": parse_array(source, "DELTA_GAIN", required=True),
        "jump_threshold": parse_array(source, "JUMP_THRESHOLD", required=True),
        "transition_mix": parse_array(source, "TRANSITION_MIX", required=True),
    }
    for key in ("cal_alpha", "cal_beta", "delta_gain", "jump_threshold", "transition_mix"):
        if settings[key].size != 2:
            raise ValueError(f"Expected exactly two values for {key}; got {settings[key]}")
    if np.any(settings["jump_threshold"] < 0) or np.any(settings["jump_threshold"] >= 1):
        raise ValueError("JUMP_THRESHOLD values must be in [0, 1).")
    return session, settings, path.stem


def get_output(out_map: Dict[str, np.ndarray], choices: Sequence[str], required=True):
    for name in choices:
        if name in out_map:
            return out_map[name]
    if required:
        raise ValueError(f"Missing ONNX output {choices}; available={list(out_map)}")
    return None


def infer_raw_sequence(session: ort.InferenceSession, features: np.ndarray,
                       ema_alpha: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return raw direct outputs, jump probabilities and signed deltas for one sequence."""
    T, D = features.shape
    input_meta = {item.name: item for item in session.get_inputs()}
    needed = ("stream_features", "hidden_0", "hidden_1")
    if not all(name in input_meta for name in needed):
        raise ValueError(f"Unsupported ONNX inputs; expected {needed}, found {list(input_meta)}")

    def hidden_width(name: str) -> int:
        shape = input_meta[name].shape
        for dim in reversed(shape):
            if isinstance(dim, int) and dim > 1:
                return dim
        return 128

    h0 = np.zeros((1, 1, hidden_width("hidden_0")), dtype=np.float32)
    h1 = np.zeros((1, 1, hidden_width("hidden_1")), dtype=np.float32)
    stream = np.zeros((1, 1, D * 3), dtype=np.float32)
    prev_x = features[0].copy()
    ema_x = features[0].copy()

    direct = np.empty((T, 2), dtype=np.float32)
    probs = np.empty((T, 2), dtype=np.float32)
    deltas = np.empty((T, 2), dtype=np.float32)
    output_names = [item.name for item in session.get_outputs()]

    for t in range(T):
        x = features[t]
        if t == 0:
            dx = np.zeros_like(x)
            dev = np.zeros_like(x)
        else:
            ema_x += ema_alpha * (x - ema_x)
            dx = x - prev_x
            dev = x - ema_x
        stream[0, 0, :D] = x
        stream[0, 0, D:2 * D] = dx
        stream[0, 0, 2 * D:] = dev
        prev_x[:] = x

        values = session.run(None, {
            "stream_features": stream,
            "hidden_0": h0,
            "hidden_1": h1,
        })
        out = dict(zip(output_names, values))
        h0 = get_output(out, ("next_hidden_0", "hidden_0_out", "new_hidden_0"))
        h1 = get_output(out, ("next_hidden_1", "hidden_1_out", "new_hidden_1"))
        direct[t] = get_output(out, ("direct_prediction", "prediction", "pred", "y_pred"))[0, 0]
        jump = get_output(out, ("jump_prob", "jump_probability", "p_jump"), required=False)
        delta = get_output(out, ("delta_prediction", "delta", "delta_pred"), required=False)
        if jump is None or delta is None:
            raise ValueError(
                "This package does not expose both jump probabilities and delta predictions. "
                "Use a Hold-or-Jump Experiment D submission."
            )
        probs[t] = jump[0, 0]
        deltas[t] = delta[0, 0]
    return direct, probs, deltas


def make_forecast_variants(direct: np.ndarray, probs: np.ndarray, deltas: np.ndarray,
                           settings: Dict[str, np.ndarray], hard_threshold: float):
    """Build predictions using the same deployment calibration and three gate variants."""
    a = settings["cal_alpha"]
    b = settings["cal_beta"]
    gain = settings["delta_gain"]
    configured_threshold = settings["jump_threshold"]
    eta = settings["transition_mix"]

    direct_only = np.clip(direct * a + b, -2.0, 2.0)

    soft_gate = np.clip(
        (probs - configured_threshold.reshape(1, 2)) /
        np.maximum(1.0 - configured_threshold.reshape(1, 2), 1e-6), 0.0, 1.0
    )
    hard_gate = (probs >= float(hard_threshold)).astype(np.float32)

    outputs = {"direct_only": direct_only}
    for name, gate in (("soft_gate", soft_gate), ("hard_gate", hard_gate)):
        transition = np.empty_like(direct)
        transition[0] = direct[0]
        if len(direct) > 1:
            transition[1:] = direct[:-1] + gate[1:] * gain * deltas[1:]
        raw = (1.0 - eta) * direct + eta * transition
        raw[0] = direct[0]
        outputs[name] = np.clip(raw * a + b, -2.0, 2.0)
    return outputs, soft_gate, hard_gate


def safe_wp(weighted_pearson, targets: np.ndarray, preds: np.ndarray, mask: np.ndarray) -> float:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(targets) & np.isfinite(preds)
    if int(valid.sum()) < 2:
        return float("nan")
    return float(weighted_pearson(targets[valid], preds[valid]))


def jump_classification_metrics(labels: np.ndarray, probabilities: np.ndarray,
                                 threshold: float) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=bool).ravel()
    probabilities = np.asarray(probabilities, dtype=np.float64).ravel()
    finite = np.isfinite(probabilities)
    labels = labels[finite]
    probabilities = probabilities[finite]
    pred = probabilities >= threshold
    tp = int(np.sum(pred & labels))
    fp = int(np.sum(pred & ~labels))
    fn = int(np.sum(~pred & labels))
    positives = int(labels.sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0

    # Average precision (step-wise area under the precision-recall curve).
    # Equal-probability cases are grouped to avoid order-dependent tie handling.
    ap = float("nan")
    if positives > 0:
        order = np.argsort(-probabilities, kind="mergesort")
        y_sorted = labels[order].astype(np.int64)
        s_sorted = probabilities[order]
        cum_tp = np.cumsum(y_sorted)
        ranks = np.arange(1, len(y_sorted) + 1, dtype=np.float64)
        precision_at_rank = cum_tp / ranks
        end_of_tie = np.r_[s_sorted[1:] != s_sorted[:-1], True]
        recall_increments = np.diff(np.r_[0.0, cum_tp[end_of_tie] / positives])
        ap = float(np.sum(precision_at_rank[end_of_tie] * recall_increments))

    brier = float(np.mean((probabilities - labels.astype(np.float64)) ** 2)) if len(labels) else float("nan")
    mean_pos = float(np.mean(probabilities[labels])) if positives else float("nan")
    mean_neg = float(np.mean(probabilities[~labels])) if np.any(~labels) else float("nan")
    return {
        "n": int(len(labels)), "positives": positives,
        "prevalence": positives / len(labels) if len(labels) else float("nan"),
        "threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
        "average_precision_pr_auc": ap, "brier": brier,
        "mean_probability_on_jumps": mean_pos, "mean_probability_on_quiet": mean_neg,
    }


def write_csv(path: Path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, digits=4):
    try:
        if not np.isfinite(value):
            return "n/a"
    except TypeError:
        pass
    return f"{value:.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description="Validation-wide diagnostics for Hold-or-Jump ResGRU.")
    parser.add_argument("--submission", required=True,
                        help="Hold-or-Jump submission ZIP or extracted package directory")
    parser.add_argument("--valid", default="datasets/valid.parquet",
                        help="Validation Parquet path")
    parser.add_argument("--n-seqs", type=int, default=256,
                        help="Number of validation row groups; default 256, matching trainer sampling")
    parser.add_argument("--seed", type=int, default=42,
                        help="Sequence sample seed; default 42 matches the trainer")
    parser.add_argument("--tau", type=float, default=0.05,
                        help="True jump if abs(target[t]-target[t-1]) > tau")
    parser.add_argument("--jump-prob-threshold", type=float, default=0.5,
                        help="Probability cutoff for classification precision/recall/F1")
    parser.add_argument("--hard-threshold", type=float, default=0.5,
                        help="Binary gate threshold used by the hard-gate forecast ablation")
    parser.add_argument("--out-dir", default="diagnostics_hold_jump",
                        help="Directory for CSV reports and a JSON summary")
    parser.add_argument("--project-root", default=None,
                        help="Repository directory containing utils.py")
    args = parser.parse_args()

    if args.n_seqs < 1:
        parser.error("--n-seqs must be at least 1")
    if not 0.0 <= args.jump_prob_threshold <= 1.0:
        parser.error("--jump-prob-threshold must be in [0, 1]")
    if not 0.0 <= args.hard_threshold <= 1.0:
        parser.error("--hard-threshold must be in [0, 1]")

    utils = import_repo_utils(args.project_root)
    feature_columns = list(utils.FEATURE_COLUMNS)
    target_columns = list(utils.TARGET_COLUMNS)
    warmup = int(utils.WARMUP)
    weighted_pearson = utils.weighted_pearson

    parquet_path = Path(args.valid).expanduser().resolve()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Validation Parquet not found: {parquet_path}")
    pf = pq.ParquetFile(str(parquet_path))
    n_available = pf.num_row_groups
    selected = list(range(n_available))
    if n_available > args.n_seqs:
        rng = random.Random(args.seed)
        selected = sorted(rng.sample(range(n_available), args.n_seqs))
    n_seq = len(selected)
    if n_seq == 0:
        raise ValueError("No validation row groups found")

    session, settings, package_name = load_submission(args.submission)
    input_names = {x.name for x in session.get_inputs()}
    if not {"stream_features", "hidden_0", "hidden_1"}.issubset(input_names):
        raise ValueError(f"Unexpected ONNX inputs: {sorted(input_names)}")

    print("=" * 78)
    print("HOLD-OR-JUMP VALIDATION DIAGNOSTICS")
    print(f"Package: {package_name}")
    print(f"Validation: {parquet_path}")
    print(f"Sequences: {n_seq}/{n_available} | sample seed: {args.seed} | tau: {args.tau:.4f}")
    print(f"Jump classifier threshold: {args.jump_prob_threshold:.2f} | hard gate threshold: {args.hard_threshold:.2f}")
    print("Packaged deployment constants:")
    for key in ("cal_alpha", "cal_beta", "delta_gain", "jump_threshold", "transition_mix"):
        print(f"  {key}: {np.array2string(settings[key], precision=4)}")
    print("=" * 78)
    start_time = time.time()

    # Keep only compact arrays; load one feature sequence at a time.
    sequence_lengths = []
    target_parts, direct_parts, prob_parts, delta_parts, score_parts = [], [], [], [], []
    prediction_parts = {k: [] for k in ("direct_only", "soft_gate", "hard_gate")}
    for idx, group_id in enumerate(selected, start=1):
        columns = feature_columns + target_columns + ["is_scored"]
        table = pf.read_row_group(group_id, columns=columns, use_threads=False)
        features = np.column_stack([table[c].to_numpy(zero_copy_only=False) for c in feature_columns]).astype(np.float32, copy=False)
        targets = np.column_stack([table[c].to_numpy(zero_copy_only=False) for c in target_columns]).astype(np.float32, copy=False)
        is_scored = table["is_scored"].to_numpy(zero_copy_only=False).astype(bool)
        del table
        if len(features) != len(targets) or len(features) != len(is_scored):
            raise RuntimeError(f"Row-group {group_id} has inconsistent column lengths")
        if len(features) == 0:
            continue

        direct, probs, deltas = infer_raw_sequence(session, features, settings["ema_alpha"])
        variants, _, _ = make_forecast_variants(direct, probs, deltas, settings, args.hard_threshold)
        scored = is_scored & (np.arange(len(targets)) >= warmup)

        target_parts.append(targets.copy())
        direct_parts.append(direct)
        prob_parts.append(probs)
        delta_parts.append(deltas)
        score_parts.append(scored)
        for key in prediction_parts:
            prediction_parts[key].append(variants[key])
        sequence_lengths.append(len(targets))

        if idx == 1 or idx % 8 == 0 or idx == n_seq:
            elapsed = time.time() - start_time
            done_steps = int(sum(sequence_lengths))
            rate = done_steps / max(elapsed, 1e-6)
            remaining = (sum(sequence_lengths) / idx) * (n_seq - idx) / max(rate, 1e-6)
            print(f"Processed {idx:>3}/{n_seq} sequences | {done_steps:,} steps | "
                  f"{rate:,.0f} steps/s | ETA {remaining / 60:.1f} min")

    if not target_parts:
        raise RuntimeError("No validation sequences were successfully processed")

    targets = np.stack(target_parts, axis=0)
    direct = np.stack(direct_parts, axis=0)
    probs = np.stack(prob_parts, axis=0)
    deltas = np.stack(delta_parts, axis=0)
    scored = np.stack(score_parts, axis=0)
    predictions = {k: np.stack(v, axis=0) for k, v in prediction_parts.items()}
    n, T, _ = targets.shape
    step_ids = np.arange(T)[None, :]
    # Only evaluate event labels where both t and t-1 are valid scored observations.
    adjacent_valid = np.zeros_like(scored, dtype=bool)
    adjacent_valid[:, 1:] = scored[:, 1:] & scored[:, :-1]
    true_delta = np.zeros_like(targets, dtype=np.float32)
    true_delta[:, 1:, :] = targets[:, 1:, :] - targets[:, :-1, :]
    true_jump = np.abs(true_delta) > args.tau

    forecast_rows = []
    jump_rows = []
    delta_rows = []
    modes = ("direct_only", "soft_gate", "hard_gate")
    for target_idx, target_name in enumerate(target_columns):
        all_mask = scored
        jump_mask = adjacent_valid & true_jump[:, :, target_idx]
        quiet_mask = adjacent_valid & ~true_jump[:, :, target_idx]
        for mode in modes:
            pred = predictions[mode][:, :, target_idx]
            forecast_rows.append({
                "target": target_name, "mode": mode,
                "n_all_scored": int(all_mask.sum()),
                "wp_all_scored": safe_wp(weighted_pearson, targets[:, :, target_idx], pred, all_mask),
                "n_true_jump_steps": int(jump_mask.sum()),
                "wp_true_jump_steps": safe_wp(weighted_pearson, targets[:, :, target_idx], pred, jump_mask),
                "n_quiet_steps": int(quiet_mask.sum()),
                "wp_quiet_steps": safe_wp(weighted_pearson, targets[:, :, target_idx], pred, quiet_mask),
            })

        valid_jump_mask = adjacent_valid
        labels = true_jump[:, :, target_idx][valid_jump_mask]
        p = probs[:, :, target_idx][valid_jump_mask]
        cls = jump_classification_metrics(labels, p, args.jump_prob_threshold)
        cls_row = {"target": target_name, **cls}
        jump_rows.append(cls_row)

        actual_d = true_delta[:, :, target_idx][jump_mask]
        raw_d = deltas[:, :, target_idx][jump_mask]
        gain = float(settings["delta_gain"][target_idx])
        adjusted_d = raw_d * gain
        configured_threshold = float(settings["jump_threshold"][target_idx])
        configured_gate = np.clip(
            (probs[:, :, target_idx] - configured_threshold) /
            max(1.0 - configured_threshold, 1e-6), 0.0, 1.0
        )
        soft_gated_d = (configured_gate * gain * deltas[:, :, target_idx])[jump_mask]
        def err_stats(y_true, y_pred):
            if len(y_true) == 0:
                return float("nan"), float("nan")
            err = np.asarray(y_pred, dtype=np.float64) - np.asarray(y_true, dtype=np.float64)
            return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err * err)))
        raw_mae, raw_rmse = err_stats(actual_d, raw_d)
        adj_mae, adj_rmse = err_stats(actual_d, adjusted_d)
        gated_mae, gated_rmse = err_stats(actual_d, soft_gated_d)
        direction = float(np.mean(np.sign(adjusted_d) == np.sign(actual_d))) if len(actual_d) else float("nan")
        delta_rows.append({
            "target": target_name,
            "true_jump_count": int(len(actual_d)),
            "raw_delta_mae_on_jumps": raw_mae,
            "raw_delta_rmse_on_jumps": raw_rmse,
            "gain_scaled_delta_mae_on_jumps": adj_mae,
            "gain_scaled_delta_rmse_on_jumps": adj_rmse,
            "soft_gated_delta_mae_on_jumps": gated_mae,
            "soft_gated_delta_rmse_on_jumps": gated_rmse,
            "delta_direction_accuracy_on_jumps": direction,
            "configured_delta_gain": gain,
            "mean_jump_probability_on_true_jumps": float(np.mean(probs[:, :, target_idx][jump_mask])) if jump_mask.any() else float("nan"),
        })

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "forecast_conditional_wp.csv", forecast_rows)
    write_csv(out_dir / "jump_classification_metrics.csv", jump_rows)
    write_csv(out_dir / "delta_metrics_on_true_jumps.csv", delta_rows)

    summary = {
        "package": package_name,
        "validation_path": str(parquet_path),
        "sequence_indices": selected[:len(sequence_lengths)],
        "n_sequences_processed": int(len(sequence_lengths)),
        "n_rows_per_sequence_min": int(min(sequence_lengths)),
        "n_rows_per_sequence_max": int(max(sequence_lengths)),
        "tau": float(args.tau),
        "jump_probability_threshold": float(args.jump_prob_threshold),
        "hard_gate_threshold": float(args.hard_threshold),
        "warmup": int(warmup),
        "deployment_settings": {k: settings[k].tolist() if isinstance(settings[k], np.ndarray) else settings[k]
                                 for k in settings},
        "elapsed_seconds": float(time.time() - start_time),
        "outputs": ["forecast_conditional_wp.csv", "jump_classification_metrics.csv", "delta_metrics_on_true_jumps.csv"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nFORECAST WP: all scored rows vs true jump rows vs quiet rows")
    print(f"{'Target':<14} {'Mode':<12} {'WP all':>9} {'WP jump':>9} {'WP quiet':>10}")
    for row in forecast_rows:
        print(f"{row['target']:<14} {row['mode']:<12} {fmt(row['wp_all_scored']):>9} "
              f"{fmt(row['wp_true_jump_steps']):>9} {fmt(row['wp_quiet_steps']):>10}")

    print("\nJUMP CLASSIFICATION")
    print(f"{'Target':<14} {'Events':>10} {'Prev.':>8} {'Prec.':>8} {'Recall':>8} {'F1':>8} {'AP/PR-AUC':>11} {'Brier':>8}")
    for row in jump_rows:
        print(f"{row['target']:<14} {row['positives']:>10,} {fmt(row['prevalence']):>8} "
              f"{fmt(row['precision']):>8} {fmt(row['recall']):>8} {fmt(row['f1']):>8} "
              f"{fmt(row['average_precision_pr_auc']):>11} {fmt(row['brier']):>8}")

    print("\nDELTA-HEAD ACCURACY ON TRUE JUMP STEPS")
    print(f"{'Target':<14} {'N jumps':>10} {'Raw MAE':>10} {'Scaled MAE':>11} {'Gated MAE':>10} {'Direction':>10}")
    for row in delta_rows:
        print(f"{row['target']:<14} {row['true_jump_count']:>10,} {fmt(row['raw_delta_mae_on_jumps']):>10} "
              f"{fmt(row['gain_scaled_delta_mae_on_jumps']):>11} {fmt(row['soft_gated_delta_mae_on_jumps']):>10} "
              f"{fmt(row['delta_direction_accuracy_on_jumps']):>10}")

    print(f"\nSaved diagnostic reports to: {out_dir}")
    print(f"Total elapsed: {(time.time() - start_time) / 60:.1f} minutes")
    print("Interpretation: compare modes on the same held-out rows; jump-only WP uses only true event steps, "
          "quiet WP excludes event steps. AP/PR-AUC is more informative than accuracy for rare jumps.")


if __name__ == "__main__":
    main()
