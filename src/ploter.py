"""
Generate macro/microstructure trajectory plots (24_mdn_resgru_compact_predictions.png)
and 6-panel diagnostics (25_mdn_resgru_compact_diagnostics.png) from a submission ZIP.
"""
from __future__ import annotations

import argparse
import importlib.util
import tempfile
import time
import zipfile
from types import SimpleNamespace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq

from utils import WARMUP, weighted_pearson
from mdn_resgru_compact_mixture import read_sequence


def load_zip_predictor(zip_path: Path, tmp_dir: Path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(tmp_dir)
    sol_path = tmp_dir / "solution.py"
    spec = importlib.util.spec_from_file_location("sub_solution", sol_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.PredictionModel()


def run_sequence(predictor, seq_ix: int, feats: np.ndarray) -> Tuple[np.ndarray, float]:
    T = feats.shape[0]
    preds = np.zeros((T, 2), dtype=np.float32)
    dp = SimpleNamespace(seq_ix=seq_ix, step_in_seq=0, state=None, need_prediction=True)
    t0 = time.perf_counter()
    for step in range(T):
        dp.step_in_seq = step
        dp.state = feats[step]
        out = predictor.predict(dp)
        if out is not None:
            preds[step] = out
    us_per_step = ((time.perf_counter() - t0) / T) * 1e6
    return preds, us_per_step


def main():
    parser = argparse.ArgumentParser(description="Plot microstructure and diagnostics for submission ZIP")
    parser.add_argument("--zip-path", type=str, default="submission_mdn_resgru_compact.zip")
    parser.add_argument("--valid-path", type=str, default="datasets/valid.parquet")
    parser.add_argument("--n-seqs", type=int, default=5)
    parser.add_argument("--out-prefix", type=str, default="mdn_resgru_compact")
    args = parser.parse_args()

    pf = pq.ParquetFile(args.valid_path)
    seq_preds, seq_targs, seq_masks, seq_wps, latencies = [], [], [], [], []

    with tempfile.TemporaryDirectory() as tmp:
        predictor = load_zip_predictor(Path(args.zip_path), Path(tmp))
        for g in range(min(args.n_seqs, pf.num_row_groups)):
            feats, targs, mask = read_sequence(pf, g, with_scored=True, validate=False)
            preds, us_step = run_sequence(predictor, g, feats)
            r0 = weighted_pearson(targs[:, 0][mask], preds[:, 0][mask])
            r1 = weighted_pearson(targs[:, 1][mask], preds[:, 1][mask])
            wp = 0.5 * (r0 + r1)
            seq_preds.append(preds)
            seq_targs.append(targs)
            seq_masks.append(mask)
            seq_wps.append(wp)
            latencies.append(us_step)
            print(f"Seq {g}: WP={wp:.4f} (t0={r0:.4f}, t1={r1:.4f}) | {us_step:.1f} us/step")

    mean_us = float(np.mean(latencies))
    mean_wp = float(np.mean(seq_wps))
    p0_seq0, t0_seq0 = seq_preds[0][:, 0], seq_targs[0][:, 0]
    p1_seq0, t1_seq0 = seq_preds[0][:, 1], seq_targs[0][:, 1]

    # Figure 1: Trajectory, Microstructure Zoom (steps 2000-2600), Error & Density
    fig1 = plt.figure(figsize=(18, 14), constrained_layout=True)
    gs = fig1.add_gridspec(4, 2)

    ax_macro = fig1.add_subplot(gs[0, :])
    ax_macro.plot(t0_seq0, label="Actual Target t0", color="#1f77b4", alpha=0.8, lw=0.8)
    ax_macro.plot(p0_seq0, label=f"MDN ResGRU Compact (WP={seq_wps[0]:.4f})", color="#2ca02c", lw=0.8)
    ax_macro.axvspan(0, WARMUP, color="orange", alpha=0.15, label=f"Warmup (0-{WARMUP-1})")
    ax_macro.axhline(2.0, color="red", ls=":", lw=0.8)
    ax_macro.axhline(-2.0, color="red", ls=":", lw=0.8)
    ax_macro.set_title(f"Macro Trajectory: Target t0 Over Full {len(t0_seq0):,} Steps (Seq 0) | Latency: {mean_us:.1f} µs/step")
    ax_macro.legend(loc="upper right", ncol=3)

    sl = slice(2000, 2600)
    steps_zoom = np.arange(2000, 2600)
    ax_z0 = fig1.add_subplot(gs[1, 0])
    ax_z0.plot(steps_zoom, t0_seq0[sl], label="Actual t0 (Hold & Jump)", color="#1f77b4", lw=1.8)
    ax_z0.plot(steps_zoom, p0_seq0[sl], label="Predicted p0", color="#2ca02c", lw=1.5)
    ax_z0.set_title("Zoom Microstructure: Target t0 (Steps 2000-2600)")
    ax_z0.legend()

    ax_z1 = fig1.add_subplot(gs[1, 1])
    ax_z1.plot(steps_zoom, t1_seq0[sl], label="Actual t1 (Hold & Jump)", color="#d95f02", lw=1.8)
    ax_z1.plot(steps_zoom, p1_seq0[sl], label="Predicted p1", color="#7570b3", lw=1.5)
    ax_z1.set_title("Zoom Microstructure: Target t1 (Inverse Mirror Tracking)")
    ax_z1.legend()

    ax_err = fig1.add_subplot(gs[2, :])
    abs_err = np.abs(t0_seq0[sl] - p0_seq0[sl])
    ax_err.plot(steps_zoom, abs_err, color="#2ca02c", label=f"Absolute Error (Mean={abs_err.mean():.4f})")
    ax_err.set_title("Microstructure Absolute Tracking Error (|Actual t0 - Predicted p0|)")
    ax_err.legend()

    for j, (ax_col, name, col_act, col_pred) in enumerate([
        (gs[3, 0], "t0", "#1f77b4", "#2ca02c"),
        (gs[3, 1], "t1", "#d95f02", "#7570b3"),
    ]):
        ax_d = fig1.add_subplot(ax_col)
        act_v = np.clip(seq_targs[0][:, j][seq_masks[0]], -2.5, 2.5)
        prd_v = seq_preds[0][:, j][seq_masks[0]]
        ax_d.hist(act_v, bins=80, density=True, histtype="step", lw=2, color=col_act, label=f"Actual {name} (std={act_v.std():.2f})")
        ax_d.hist(prd_v, bins=80, density=True, histtype="step", lw=2, color=col_pred, label=f"Pred {name} (std={prd_v.std():.2f})")
        ax_d.set_title(f"Amplitude Distribution & Peak Variance: Target {name}")
        ax_d.legend()

    fig1.savefig(f"24_{args.out_prefix}_predictions.png", dpi=160)
    print(f"Saved -> 24_{args.out_prefix}_predictions.png")

    # Figure 2: 6-Panel Diagnostics
    all_p = np.concatenate([p[m] for p, m in zip(seq_preds, seq_masks)], axis=0)
    all_t = np.clip(np.concatenate([t[m] for t, m in zip(seq_targs, seq_masks)], axis=0), -2.0, 2.0)

    fig2, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    axes[0, 0].bar([f"Seq {i}" for i in range(len(seq_wps))], seq_wps, color="#2ca02c")
    axes[0, 0].set_title(f"Multi-Sequence Validation Benchmark (Mean WP: {mean_wp:.4f})")

    r_act_couple = np.corrcoef(all_t[:, 0], all_t[:, 1])[0, 1]
    r_prd_couple = np.corrcoef(all_p[:, 0], all_p[:, 1])[0, 1]
    axes[0, 1].hexbin(all_p[:, 0], all_p[:, 1], gridsize=45, cmap="viridis", mincnt=1)
    axes[0, 1].set_title(f"Learned Inverse Coupling: p0 vs p1 | Actual r={r_act_couple:.3f} vs Model r={r_prd_couple:.3f}")
    axes[0, 1].set_xlabel("Predicted p0")
    axes[0, 1].set_ylabel("Predicted p1")

    dt0 = np.concatenate([ np.diff(t[:, 0]) for t in seq_targs ])
    dp0 = np.concatenate([ np.diff(p[:, 0]) for p in seq_preds ])
    shock_m = np.abs(dt0) > 0.10
    r_jump = np.corrcoef(dt0[shock_m], dp0[shock_m])[0, 1] if shock_m.any() else 0.0
    axes[1, 0].hexbin(dt0[shock_m], dp0[shock_m], gridsize=40, cmap="YlOrRd", mincnt=1)
    axes[1, 0].plot([-2, 2], [-2, 2], "k--", lw=1)
    axes[1, 0].set_title(f"Jump Velocity Tracking (|Δt0| > 0.10) | Jump Corr r={r_jump:.3f}")

    err0 = all_t[:, 0] - all_p[:, 0]
    axes[1, 1].hist(err0, bins=90, density=True, histtype="step", lw=2, color="#2ca02c", label=f"Error (std={err0.std():.3f})")
    axes[1, 1].axvline(0.0, color="k", ls="--", lw=0.8)
    axes[1, 1].set_title("Residual Prediction Error Distribution (Target t0)")
    axes[1, 1].legend()

    bins = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5)]
    maes = [np.abs(err0[(np.abs(all_t[:, 0]) >= lo) & (np.abs(all_t[:, 0]) < hi)]).mean() for lo, hi in bins]
    axes[2, 0].bar([f"[{lo}, {hi})" for lo, hi in bins], maes, color="#2ca02c")
    axes[2, 0].set_title("Target Magnitude-Stratified MAE")

    est_mins = (mean_us * 25.6e6) / 1e6 / 60.0
    axes[2, 1].bar(["Exported Submission ZIP"], [est_mins], color="#2ca02c" if est_mins < 50 else "#d62728")
    axes[2, 1].axhline(50.0, color="r", ls="--", label="50.0 min Timeout Limit")
    axes[2, 1].set_title(f"Projected Runtime: {est_mins:.1f} mins ({mean_us:.1f} µs/step)")
    axes[2, 1].legend()

    fig2.savefig(f"25_{args.out_prefix}_diagnostics.png", dpi=160)
    print(f"Saved -> 25_{args.out_prefix}_diagnostics.png")


if __name__ == "__main__":
    main()