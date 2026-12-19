"""
Post-training validation sweep for mix_temp, MDN/direct blend weights,
2x2 cross-target calibration, and predictor-corrector jump filter.
Re-exports `submission_mdn_resgru_compact.zip` with the best configuration.
"""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

import mdn_resgru_compact_mixture as mdn_mod
from mdn_resgru_compact_mixture import (
    EMA_ALPHA_FEAT,
    ResConnectomeAuxiliaryGRU,
    compute_chunk_stream_features,
    export_submission_package,
    fit_blend_weights,
    fit_calibration_and_filter,
    load_cached_validation,
)


@torch.no_grad()
def collect_validation_latents(
    model: ResConnectomeAuxiliaryGRU,
    val_feats: List[np.ndarray],
    chunk_len: int = 1000,
    val_batch_size: int = 64,
    device: torch.device = torch.device("cpu"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run the recurrent backbone once and cache MDN logits/means + direct/jump/delta outputs."""
    model.eval()
    n_val = len(val_feats)
    T = val_feats[0].shape[0]
    K = model.n_mixtures
    H = model.hidden_dim

    all_mix_logits = np.empty((n_val, T, 2, K), dtype=np.float32)
    all_mix_means = np.empty((n_val, T, 2, K), dtype=np.float32)
    all_residual_plus_assist = np.empty((n_val, T, 2), dtype=np.float32)
    all_direct = np.empty((n_val, T, 2), dtype=np.float32)
    all_probs = np.empty((n_val, T, 2), dtype=np.float32)
    all_deltas = np.empty((n_val, T, 2), dtype=np.float32)

    for b_start in range(0, n_val, val_batch_size):
        b_end = min(b_start + val_batch_size, n_val)
        actual_B = b_end - b_start
        f_batch = np.stack(val_feats[b_start:b_end], axis=0)
        if actual_B < val_batch_size:
            f_batch = np.pad(
                f_batch, ((0, val_batch_size - actual_B), (0, 0), (0, 0)), mode="edge"
            )
        feats_b = torch.from_numpy(f_batch).to(device, non_blocking=True)
        h0 = torch.zeros(1, val_batch_size, H, device=device)
        h1 = torch.zeros(1, val_batch_size, H, device=device)
        prev_x = feats_b[:, 0:1, :]
        ema_state = feats_b[:, 0:1, :]

        for s in range(0, T, chunk_len):
            e = min(s + chunk_len, T)
            stream_chunk, prev_x, ema_state = compute_chunk_stream_features(
                feats_b[:, s:e], prev_x, ema_state, EMA_ALPHA_FEAT
            )
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                (
                    _, p_logits_c, delta_c, mix_logits_c, mix_means_c, _,
                    mdn_c, direct_c, h0, h1,
                ) = model.forward_from_stream_features(stream_chunk, h0, h1)
                mix_w_default = torch.softmax(mix_logits_c * (1.0 / model.mix_temp), dim=-1)
                mode_mean_default = (mix_w_default * mix_means_c).sum(dim=-1)
                res_assist_c = mdn_c - mode_mean_default

            sl = slice(b_start, b_end)
            all_mix_logits[sl, s:e] = mix_logits_c[:actual_B].float().cpu().numpy()
            all_mix_means[sl, s:e] = mix_means_c[:actual_B].float().cpu().numpy()
            all_residual_plus_assist[sl, s:e] = res_assist_c[:actual_B].float().cpu().numpy()
            all_direct[sl, s:e] = direct_c[:actual_B].float().cpu().numpy()
            all_probs[sl, s:e] = torch.sigmoid(p_logits_c[:actual_B]).float().cpu().numpy()
            all_deltas[sl, s:e] = delta_c[:actual_B].float().cpu().numpy()

    return (
        all_mix_logits,
        all_mix_means,
        all_residual_plus_assist,
        all_direct,
        all_probs,
        all_deltas,
    )


def decode_mdn_with_temp(
    mix_logits: np.ndarray,
    mix_means: np.ndarray,
    res_assist: np.ndarray,
    temp: float,
) -> np.ndarray:
    scaled = mix_logits * np.float32(1.0 / temp)
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    exp_s = np.exp(scaled)
    weights = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
    mode_mean = np.sum(weights * mix_means, axis=-1)
    return (mode_mean + res_assist).astype(np.float32, copy=False)


def main():
    parser = argparse.ArgumentParser(description="Post-tune MDN temperature, blend, 2x2 cal & filter")
    parser.add_argument(
        "--ckpt",
        type=str,
        default="artifacts_mdn_resgru_compact/mdn_resgru_t0focus_best_checkpoint.pt",
    )
    parser.add_argument("--valid-path", type=str, default="datasets/valid.parquet")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts_mdn_resgru_compact")
    parser.add_argument("--output-zip", type=str, default="submission_mdn_resgru_compact.zip")
    parser.add_argument("--n-val-seqs", type=int, default=256)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    state = ckpt["model_state"]

    hidden_dim = state["input_proj.weight"].shape[0]
    head_dim = state["shared_trunk.0.weight"].shape[0]
    n_mixtures = state["head_mix_logits.weight"].shape[0] // 2

    model = ResConnectomeAuxiliaryGRU(
        raw_input_dim=112,
        hidden_dim=hidden_dim,
        head_dim=head_dim,
        output_dim=2,
        dropout=0.0,
        n_mixtures=n_mixtures,
    ).to(device)
    model.load_state_dict(state)
    model.eval()

    val_feats, val_targs, val_masks, _ = load_cached_validation(
        args.valid_path, n_seqs=args.n_val_seqs, seed=42
    )
    val_targs_arr = np.stack(val_targs, axis=0)
    val_masks_arr = np.stack(val_masks, axis=0)

    print(f"Running single backbone pass over {len(val_feats)} validation sequences...")
    mix_logits, mix_means, res_assist, direct_all, probs_all, deltas_all = (
        collect_validation_latents(model, val_feats, device=device)
    )

    temp_candidates = [0.05, 0.15, 0.25, 0.35, 0.50, 0.75, 1.00, 1.35]
    couple_candidates = [0.0, 0.35, 0.50, 0.65]

    best_overall_wp = -np.inf
    best_cfg = None

    for temp in temp_candidates:
        mdn_all = decode_mdn_with_temp(mix_logits, mix_means, res_assist, temp)
        blend_w, blend_wp, r0_b, r1_b = fit_blend_weights(
            mdn_all, direct_all, val_targs_arr, val_masks_arr
        )
        blended_all = (
            mdn_all * blend_w.reshape(1, 1, 2)
            + direct_all * (1.0 - blend_w.reshape(1, 1, 2))
        ).astype(np.float32, copy=False)

        for couple_gain in couple_candidates:
            mdn_mod.JUMP_COUPLE_GAIN = couple_gain
            cal_mat, beta, br, jg, th, dg, cal_wp, cal_r0, cal_r1 = fit_calibration_and_filter(
                blended_all, probs_all, deltas_all, val_targs_arr, val_masks_arr
            )
            print(
                f"temp={temp:4.2f} | couple={couple_gain:4.2f} | "
                f"MDN_w=({blend_w[0]:.2f}, {blend_w[1]:.2f}) | "
                f"Blend WP={blend_wp:.6f} -> Cal+Filt WP={cal_wp:.6f} "
                f"(t0={cal_r0:.6f}, t1={cal_r1:.6f})"
            )
            if cal_wp > best_overall_wp:
                best_overall_wp = cal_wp
                best_cfg = (temp, couple_gain, blend_w, cal_mat, beta, br, jg, th, dg, cal_r0, cal_r1)

    temp, couple_gain, blend_w, cal_mat, beta, br, jg, th, dg, cal_r0, cal_r1 = best_cfg
    print("\n" + "=" * 70)
    print(f"Best Post-Tuned Validation WP: {best_overall_wp:.6f} (t0: {cal_r0:.6f}, t1: {cal_r1:.6f})")
    print(f"Selected mix_temp={temp:.2f}, JUMP_COUPLE_GAIN={couple_gain:.2f}, MDN_weights={blend_w.round(2)}")
    print("=" * 70)

    model.mix_temp = float(temp)
    mdn_mod.JUMP_COUPLE_GAIN = float(couple_gain)
    export_submission_package(
        copy.deepcopy(model).cpu(),
        blend_w,
        cal_mat,
        beta,
        br,
        jg,
        th,
        dg,
        output_zip_path=Path(args.output_zip),
        artifacts_dir=Path(args.artifacts_dir),
    )


if __name__ == "__main__":
    main()