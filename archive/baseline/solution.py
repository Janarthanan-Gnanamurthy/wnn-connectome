"""Inference-only stateful ONNX baseline for the public competition kit."""
from pathlib import Path
import os

# These environment limits cover common numerical runtimes.  ONNX Runtime is
# also configured explicitly below, which is the authoritative thread limit.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import onnxruntime as ort


class PredictionModel:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.use_per_session_threads = True
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(Path(__file__).resolve().parent / "baseline.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.current_seq_ix = None
        self.previous_step = None
        self.hidden_0 = np.zeros((1, 1, 128), dtype=np.float32)
        self.hidden_1 = np.zeros((1, 1, 128), dtype=np.float32)

    def predict(self, data_point):
        seq_ix = int(data_point.seq_ix)
        step = int(data_point.step_in_seq)
        if self.current_seq_ix != seq_ix:
            if step != 0:
                raise ValueError("a new sequence must start at step zero")
            self.current_seq_ix = seq_ix
            self.previous_step = None
            self.hidden_0.fill(0.0)
            self.hidden_1.fill(0.0)
        if self.previous_step is not None and step != self.previous_step + 1:
            raise ValueError("rows must arrive in sequence order")
        self.previous_step = step

        state = np.asarray(data_point.state, dtype=np.float32)
        if state.shape != (112,) or not np.isfinite(state).all():
            raise ValueError("expected 112 finite float32 features")
        prediction, self.hidden_0, self.hidden_1 = self.session.run(
            None,
            {
                "features": state.reshape(1, 1, 112),
                "hidden_0": self.hidden_0,
                "hidden_1": self.hidden_1,
            },
        )
        if not data_point.need_prediction:
            return None
        return np.asarray(prediction[0, 0], dtype=np.float32)


def _make_session(model_name, intra_op_threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    options.use_per_session_threads = True
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    options.add_session_config_entry("session.inter_op.allow_spinning", "0")
    return ort.InferenceSession(
        str(Path(__file__).resolve().parent / model_name),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def score_sequences(dataset_path, batch_size=8, threads=4):
    """Local scorer: one ONNX call per batch of full 20k-step sequences.

    Predictions match PredictionModel.predict(); this only avoids 20k
    session.run calls per sequence. Use ScorerStepByStep for callback parity.
    """
    import sys
    import pyarrow.parquet as pq
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import (
        FEATURE_COLUMNS,
        SEQUENCE_LENGTH,
        TARGET_COLUMNS,
        WARMUP,
        GlobalAccumulator,
        validate_sequence,
    )

    parquet = pq.ParquetFile(dataset_path)
    expected = [
        "seq_ix", "step_in_seq", "need_prediction", "is_scored",
        *FEATURE_COLUMNS, *TARGET_COLUMNS,
    ]
    if parquet.schema_arrow.names != expected:
        raise ValueError("local scoring requires the labeled validation schema")
    session = _make_session("baseline_seq.onnx", threads)
    accumulator = GlobalAccumulator()
    n_groups = parquet.num_row_groups
    seen = set()
    for start in range(0, n_groups, batch_size):
        end = min(start + batch_size, n_groups)
        width = end - start
        features = np.empty((width, SEQUENCE_LENGTH, 112), dtype=np.float32)
        targets = np.empty((width, SEQUENCE_LENGTH, 2), dtype=np.float32)
        masks = np.empty((width, SEQUENCE_LENGTH), dtype=bool)
        for i, group in enumerate(range(start, end)):
            table = parquet.read_row_group(group, use_threads=False)
            seq, need = validate_sequence(table)
            if seq in seen:
                raise ValueError("duplicate sequence ID")
            seen.add(seq)
            features[i] = np.column_stack(
                [table[c].to_numpy() for c in FEATURE_COLUMNS]
            )
            targets[i] = np.column_stack(
                [table[c].to_numpy() for c in TARGET_COLUMNS]
            )
            masks[i] = table["is_scored"].to_numpy().astype(bool) & need
        hidden_0 = np.zeros((1, width, 128), dtype=np.float32)
        hidden_1 = np.zeros((1, width, 128), dtype=np.float32)
        prediction, _, _ = session.run(
            None,
            {"features": features, "hidden_0": hidden_0, "hidden_1": hidden_1},
        )
        for i in range(width):
            accumulator.add(targets[i], prediction[i], masks[i])
        print(f"scored {end}/{n_groups} sequences", flush=True)
    result = accumulator.result()
    result["rows_seen"] = n_groups * SEQUENCE_LENGTH
    result["predictions_required"] = n_groups * (SEQUENCE_LENGTH - WARMUP)
    return result


if __name__ == "__main__":
    import argparse
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils import ScorerStepByStep

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", required=True)
    parser.add_argument(
        "--callback",
        action="store_true",
        help="use the slow row-by-row ScorerStepByStep path",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = parser.parse_args()
    if args.callback:
        print(ScorerStepByStep(args.validation).score(PredictionModel()))
    else:
        print(score_sequences(args.validation, args.batch_size, args.threads))
