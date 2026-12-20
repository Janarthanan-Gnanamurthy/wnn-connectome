# Competition submission solution: Quantile-Anchored MDN + Direct Highway ResGRU.
# Uses a fused trunk, 2x2 cross-target calibration, and quadratic jump-gated plateau filter.
# Single-threaded ONNX Runtime; state resets at each sequence boundary.
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = 0.100000
JUMP_COUPLE_GAIN = np.float32(0.650000)
BASE_RATES = np.array([1.000000, 1.000000], dtype=np.float32)
JUMP_GAINS = np.array([0.000000, 0.000000], dtype=np.float32)
THETAS = np.array([0.000000, 0.000000], dtype=np.float32)
INV_DENOMS = np.array([1.000000, 1.000000], dtype=np.float32)
DELTA_GAINS = np.array([0.000000, 0.000000], dtype=np.float32)


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(options, "use_per_session_threads"):
            options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        model_path = Path(__file__).resolve().parent / "model.onnx"
        self.session = ort.InferenceSession(
            str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._run = self.session.run
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 112), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 112), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 336), dtype=np.float32)
        self.filt_y = np.zeros((2,), dtype=np.float32)
        self.ort_inputs = {
            "stream_features": self.stream_buf,
            "hidden_0": self.hidden_0,
            "hidden_1": self.hidden_1,
        }

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
            self.filt_y.fill(0.0)
        else:
            if self.previous_step is not None and step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.ema_x += EMA_ALPHA * (state - self.ema_x)
        self.previous_step = step
        self.stream_buf[0, :112] = state
        self.stream_buf[0, 112:224] = state - self.prev_x
        self.stream_buf[0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)
        self.ort_inputs["hidden_0"] = self.hidden_0
        self.ort_inputs["hidden_1"] = self.hidden_1
        prediction, jump_prob, delta_pred, self.hidden_0, self.hidden_1 = self._run(
            None, self.ort_inputs
        )
        y_cal = prediction[0]
        p_jmp = jump_prob[0]
        d_cal = delta_pred[0]
        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            p_joint = np.maximum(p_jmp, JUMP_COUPLE_GAIN * p_jmp[::-1])
            p_eff = np.clip((p_joint - THETAS) * INV_DENOMS, 0.0, 1.0)
            p_gate = p_eff * p_eff
            g = np.clip(BASE_RATES + JUMP_GAINS * p_gate, 0.001, 1.0)
            self.filt_y = np.clip(
                (1.0 - g) * self.filt_y + g * y_cal + DELTA_GAINS * p_gate * d_cal,
                -2.0,
                2.0,
            )
        if not data_point.need_prediction:
            return None
        return np.asarray(self.filt_y, dtype=np.float32)
