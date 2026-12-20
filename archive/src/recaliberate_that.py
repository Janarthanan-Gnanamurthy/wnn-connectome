"""
Fine-grained Non-Linear Tanh + Deadzone Recalibrator & Submission Packager.
Run:
  python src/recaliberate_that.py
Evaluates existing artifacts_resgru_auxiliary/model.onnx on 256 validation sequences,
finds optimal (temp, scale, beta, base_rate, jump_gain, deadzone) per target, and
rewrites submission_resgru_auxiliary.zip without retraining!
"""
from pathlib import Path
import random
import sys
import zipfile
import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH, WARMUP, weighted_pearson

EMA_ALPHA = 0.10


def compute_stream_seq(feats: np.ndarray) -> np.ndarray:
    T, D = feats.shape
    out = np.empty((T, D * 3), dtype=np.float32)
    out[:, :D] = feats
    out[0, D : 2 * D] = 0.0
    out[1:, D : 2 * D] = feats[1:] - feats[:-1]
    cur = feats[0].copy()
    out[0, 2 * D :] = 0.0
    one_minus_a = 1.0 - EMA_ALPHA
    for t in range(1, T):
        cur = one_minus_a * cur + EMA_ALPHA * feats[t]
        out[t, 2 * D :] = feats[t] - cur
    return out


def vectorized_wp_f64(t: np.ndarray, P: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    t64 = t.astype(np.float64, copy=False)
    P64 = P.astype(np.float64, copy=False)
    w = np.abs(t64)
    W = np.sum(w) + eps
    t_mean = np.sum(w * t64) / W
    t_c = t64 - t_mean
    var_t = np.sum(w * (t_c * t_c))
    w_t_c = w * t_c
    P_mean = (P64 @ w) / W
    P_c = P64 - P_mean[:, None]
    cov = P_c @ w_t_c
    var_P = (P_c * P_c) @ w
    return cov / np.sqrt(np.maximum(var_P * var_t, eps))


def apply_deadzone_filter_2d(
    y_cal_2d: np.ndarray,
    p_jmp_2d: np.ndarray,
    base_rate: float,
    jump_gain: float,
    deadzone: float,
) -> np.ndarray:
    if base_rate >= 0.999:
        return y_cal_2d.copy()
    g_base = np.clip(base_rate + jump_gain * p_jmp_2d, 0.05, 1.0)
    N, T = y_cal_2d.shape
    out = np.empty_like(y_cal_2d)
    cur = y_cal_2d[:, 0].copy()
    out[:, 0] = cur
    for t in range(1, T):
        yr = y_cal_2d[:, t]
        diff = yr - cur
        g_t = np.where(np.abs(diff) > deadzone, 1.0, g_base[:, t])
        cur = cur + g_t * diff
        out[:, t] = cur
    return out


def main():
    art_dir = Path("artifacts_resgru_auxiliary")
    onnx_path = art_dir / "model.onnx"
    valid_path = Path("datasets/valid.parquet")
    pf = pq.ParquetFile(str(valid_path))
    rng = random.Random(42)
    sampled = sorted(rng.sample(range(pf.num_row_groups), min(256, pf.num_row_groups)))

    print(f"Loading {len(sampled)} validation sequences and running ONNX model...")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])

    preds_list, probs_list, targs_list, masks_list = [], [], [], []
    h0 = np.zeros((1, 1, 128), dtype=np.float32)
    h1 = np.zeros((1, 1, 128), dtype=np.float32)

    for idx, g in enumerate(sampled):
        table = pf.read_row_group(g, use_threads=True)
        feats = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        targs = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        mask = table["is_scored"].to_numpy().astype(bool) & (np.arange(SEQUENCE_LENGTH) >= WARMUP)

        stream = compute_stream_seq(feats)[:, None, :]
        h0.fill(0.0)
        h1.fill(0.0)
        p_seq = np.empty((SEQUENCE_LENGTH, 2), dtype=np.float32)
        pr_seq = np.empty((SEQUENCE_LENGTH, 2), dtype=np.float32)
        for t in range(SEQUENCE_LENGTH):
            pred, prob, h0, h1 = session.run(
                None, {"stream_features": stream[t : t + 1], "hidden_0": h0, "hidden_1": h1}
            )
            p_seq[t] = pred[0, 0]
            pr_seq[t] = prob[0, 0]

        preds_list.append(p_seq)
        probs_list.append(pr_seq)
        targs_list.append(targs)
        masks_list.append(mask)
        if (idx + 1) % 32 == 0:
            print(f"  Processed {idx + 1}/{len(sampled)} seqs")

    masks_2d = np.stack(masks_list, axis=0)
    preds_3d = np.stack(preds_list, axis=0)
    probs_3d = np.stack(probs_list, axis=0)
    targs_cat = [
        np.concatenate([t[m, 0] for t, m in zip(targs_list, masks_list)]),
        np.concatenate([t[m, 1] for t, m in zip(targs_list, masks_list)]),
    ]

    temp_grid = np.linspace(0.50, 3.00, 26, dtype=np.float32)
    scale_grid = np.linspace(0.90, 3.60, 28, dtype=np.float32)
    beta_grid = np.linspace(-0.06, 0.06, 13, dtype=np.float32)

    filter_candidates = [
        (1.00, 0.00, 10.0),
        (0.90, 0.20, 0.25),
        (0.80, 0.40, 0.20),
        (0.70, 0.60, 0.15),
        (0.55, 0.75, 0.12),
    ]

    best_temps = [100.0, 100.0]
    best_scales = [100.0, 100.0]
    best_betas = [0.0, 0.0]
    best_brs = [1.0, 1.0]
    best_jgs = [0.0, 0.0]
    best_dzs = [10.0, 10.0]
    best_rs = []

    for j in range(2):
        t_j = targs_cat[j]
        raw_2d = preds_3d[:, :, j]
        prob_2d = probs_3d[:, :, j]
        raw_p = raw_2d[masks_2d]

        base_r = float(weighted_pearson(t_j, raw_p))
        best_r = base_r
        best_t, best_s, best_b = 100.0, 100.0, 0.0
        best_br, best_jg, best_dz = 1.0, 0.0, 10.0

        # 1. Vectorized search over (temp, scale)
        for temp in temp_grid:
            th_p = np.tanh(raw_p / temp)
            P_scale = np.clip(scale_grid[:, None] * th_p[None, :], -2.0, 2.0)
            r_scales = vectorized_wp_f64(t_j, P_scale)
            s_idx = int(np.argmax(r_scales))
            if float(r_scales[s_idx]) > best_r:
                best_r = float(r_scales[s_idx])
                best_t = float(temp)
                best_s = float(scale_grid[s_idx])

        # 2. Fine-tune beta given best (temp, scale)
        th_best = best_s * np.tanh(raw_p / best_t)
        P_beta = np.clip(th_best[None, :] + beta_grid[:, None], -2.0, 2.0)
        r_betas = vectorized_wp_f64(t_j, P_beta)
        b_idx = int(np.argmax(r_betas))
        cand_b = float(beta_grid[b_idx])
        cal_2d = np.clip(best_s * np.tanh(raw_2d / best_t) + cand_b, -2.0, 2.0)
        r_cal = float(weighted_pearson(t_j, cal_2d[masks_2d]))
        if r_cal >= best_r:
            best_r = r_cal
            best_b = cand_b
        else:
            cal_2d = np.clip(best_s * np.tanh(raw_2d / best_t), -2.0, 2.0)

        # 3. Test Deadzone Jump Filter on top of Tanh-calibrated predictions
        for br, jg, dz in filter_candidates:
            filt_2d = apply_deadzone_filter_2d(cal_2d, prob_2d, br, jg, dz)
            r_f = float(weighted_pearson(t_j, filt_2d[masks_2d]))
            if r_f > best_r:
                best_r = r_f
                best_br, best_jg, best_dz = br, jg, dz

        best_temps[j] = best_t
        best_scales[j] = best_s
        best_betas[j] = best_b
        best_brs[j] = best_br
        best_jgs[j] = best_jg
        best_dzs[j] = best_dz
        best_rs.append(best_r)
        print(
            f"Target t{j}: Base WP = {base_r:.6f} -> Tanh+Filter WP = {best_r:.6f} "
            f"(temp={best_t:.2f}, scale={best_s:.2f}, beta={best_b:.3f}, br={best_br:.2f}, dz={best_dz:.2f})"
        )

    final_wp = 0.5 * (best_rs[0] + best_rs[1])
    print(f"\n>>> Final Combined Validation WP: {final_wp:.6f} <<<")

    # Package updated solution.py with Tanh + Deadzone filter
    solution_code = f'''"""
Competition submission solution for Edge-Aware Highway ResConnectomeAuxiliaryGRU.
Includes Tanh S-curve plateau sharpening and zero-lag deadzone jump filtering.
"""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = {EMA_ALPHA:.6f}
INV_TEMPS = np.array([{1.0 / best_temps[0]:.6f}, {1.0 / best_temps[1]:.6f}], dtype=np.float32)
TANH_SCALES = np.array([{best_scales[0]:.6f}, {best_scales[1]:.6f}], dtype=np.float32)
TANH_BETAS = np.array([{best_betas[0]:.6f}, {best_betas[1]:.6f}], dtype=np.float32)
BASE_RATES = np.array([{best_brs[0]:.6f}, {best_brs[1]:.6f}], dtype=np.float32)
JUMP_GAINS = np.array([{best_jgs[0]:.6f}, {best_jgs[1]:.6f}], dtype=np.float32)
DEADZONES = np.array([{best_dzs[0]:.6f}, {best_dzs[1]:.6f}], dtype=np.float32)


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.enable_mem_pattern = True
        options.enable_cpu_mem_arena = True
        if hasattr(options, "use_per_session_threads"):
            options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")

        model_path = Path(__file__).resolve().parent / "model.onnx"
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 1, 336), dtype=np.float32)
        self.stream_view = self.stream_buf[0, 0]
        self.filt_y = np.zeros((2,), dtype=np.float32)
        self.ort_inputs = {{
            "stream_features": self.stream_buf,
            "hidden_0": self.hidden_0,
            "hidden_1": self.hidden_1,
        }}

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,):
            raise ValueError("expected 112 float32 features")

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = 0
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
            self.stream_view[:112] = state
            self.stream_view[112:].fill(0.0)
        else:
            if step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.previous_step = step
            self.ema_x += EMA_ALPHA * (state - self.ema_x)
            self.stream_view[:112] = state
            np.subtract(state, self.prev_x, out=self.stream_view[112:224])
            np.subtract(state, self.ema_x, out=self.stream_view[224:])
            np.copyto(self.prev_x, state)

        self.ort_inputs["hidden_0"] = self.hidden_0
        self.ort_inputs["hidden_1"] = self.hidden_1
        prediction, jump_prob, self.hidden_0, self.hidden_1 = self.session.run(
            None, self.ort_inputs
        )

        # Non-linear Tanh S-curve plateau sharpening
        y_raw = prediction[0, 0]
        y_cal = np.clip(TANH_SCALES * np.tanh(y_raw * INV_TEMPS) + TANH_BETAS, -2.0, 2.0)

        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            diff = y_cal - self.filt_y
            p_jmp = jump_prob[0, 0]
            g = np.where(
                np.abs(diff) > DEADZONES,
                1.0,
                np.clip(BASE_RATES + JUMP_GAINS * p_jmp, 0.05, 1.0),
            )
            self.filt_y += g * diff

        if not data_point.need_prediction:
            return None

        return self.filt_y.copy()
'''
    sol_file = art_dir / "solution.py"
    sol_file.write_text(solution_code, encoding="utf-8")

    zip_dst = Path("submission_resgru_auxiliary.zip")
    with zipfile.ZipFile(zip_dst, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(sol_file, arcname="solution.py")
        zf.write(onnx_path, arcname="model.onnx")

    print(f"Successfully packaged Tanh-calibrated submission -> {zip_dst.resolve()}")


if __name__ == "__main__":
    main()