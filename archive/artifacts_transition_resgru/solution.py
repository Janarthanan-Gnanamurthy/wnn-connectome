"""
Competition submission for the hold-or-jump transition GRU.
Runs single-threaded ONNX Runtime and maintains recurrent/transition state per sequence.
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
CAL_ALPHA = np.array([1.275000, 1.250000], dtype=np.float32)
CAL_BETA = np.array([0.150000, -0.050000], dtype=np.float32)
DELTA_GAIN = np.array([0.500000, 1.250000], dtype=np.float32)
JUMP_THRESHOLD = np.array([0.000000, 0.000000], dtype=np.float32)
TRANSITION_MIX = np.array([0.000000, 0.500000], dtype=np.float32)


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
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)
        self.prev_x = np.zeros((112,), dtype=np.float32)
        self.ema_x = np.zeros((112,), dtype=np.float32)
        self.stream_buf = np.zeros((1, 1, 336), dtype=np.float32)
        self.prev_direct = np.zeros((2,), dtype=np.float32)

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
            self.prev_direct.fill(0.0)
        else:
            if self.previous_step is not None and step != self.previous_step + 1:
                raise ValueError("rows must arrive in sequence order")
            self.ema_x += EMA_ALPHA * (state - self.ema_x)

        self.previous_step = step
        self.stream_buf[0, 0, :112] = state
        self.stream_buf[0, 0, 112:224] = state - self.prev_x
        self.stream_buf[0, 0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)

        direct_out, jump_out, delta_out, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {
                "stream_features": self.stream_buf,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            },
        )
        direct = direct_out[0, 0]
        jump_prob = jump_out[0, 0]
        delta = delta_out[0, 0]

        if step == 0:
            raw_pred = direct.copy()
        else:
            denom = np.maximum(1.0 - JUMP_THRESHOLD, 1e-6)
            jump_gate = np.clip((jump_prob - JUMP_THRESHOLD) / denom, 0.0, 1.0)
            transition_pred = self.prev_direct + jump_gate * DELTA_GAIN * delta
            raw_pred = (1.0 - TRANSITION_MIX) * direct + TRANSITION_MIX * transition_pred

        # Anchor transitions on the previous direct prediction to avoid recursive
        # accumulation of errors in the final forecast.
        np.copyto(self.prev_direct, direct)
        prediction = np.clip(raw_pred * CAL_ALPHA + CAL_BETA, -2.0, 2.0)

        if not data_point.need_prediction:
            return None
        return np.asarray(prediction, dtype=np.float32)
