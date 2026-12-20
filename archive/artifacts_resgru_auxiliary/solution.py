"""
Competition submission solution for Edge-Aware Highway ResConnectomeAuxiliaryGRU.
Computes [x_t, dx_t, x_t - ema_t] stream features and runs single-threaded ONNX Runtime.
"""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

EMA_ALPHA = 0.100000
BASE_RATES = np.array([1.000000, 1.000000], dtype=np.float32)
JUMP_GAINS = np.array([0.000000, 0.000000], dtype=np.float32)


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
        self.filt_y = np.zeros((2,), dtype=np.float32)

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

        # Populate [x_t, dx_t, dev_t] in preallocated buffer
        self.stream_buf[0, 0, :112] = state
        self.stream_buf[0, 0, 112:224] = state - self.prev_x
        self.stream_buf[0, 0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)

        prediction, jump_prob, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {
                "stream_features": self.stream_buf,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            },
        )

        y_cal = prediction[0, 0]
        p_jmp = jump_prob[0, 0]
        if step == 0:
            np.copyto(self.filt_y, y_cal)
        else:
            g = np.clip(BASE_RATES + JUMP_GAINS * p_jmp, 0.05, 1.0)
            self.filt_y = (1.0 - g) * self.filt_y + g * y_cal

        if not data_point.need_prediction:
            return None

        return np.asarray(self.filt_y, dtype=np.float32)
