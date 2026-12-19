"""
Competition submission solution for Cache-Locked 2-Layer Differential Highway ResGRU.
Strictly adheres to: 1 vCPU, 16 GB RAM, <60 min runtime, <20 MB ZIP, Offline CPU.
"""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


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
        self.feat_state = np.zeros((1, 2, 112), dtype=np.float32)
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)
        self.prev_y = np.zeros((1, 1, 2), dtype=np.float32)

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")

        x_in = state.reshape(1, 1, 112)

        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.feat_state[:] = x_in
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
            self.prev_y.fill(0.0)

        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        prediction, self.feat_state, self.hidden_0, self.hidden_1, self.prev_y = self.session.run(
            None,
            {
                "features": x_in,
                "feat_state": self.feat_state,
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
                "prev_y": self.prev_y,
            },
        )

        if not data_point.need_prediction:
            return None

        return np.asarray(prediction[0, 0], dtype=np.float32)
