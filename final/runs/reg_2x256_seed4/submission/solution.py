"""Stateful stacked-GRU inference in plain numpy. Weights come from train.py (weights*.npz)."""
from pathlib import Path
import os

# One BLAS thread: the scorer has a single vCPU and the matrices are small.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np


class Network:
    """One stacked GRU, advanced one row at a time.

    The weight file stores, per layer, W = [W_ih | b_ih] and R = [W_hh | b_hh] in PyTorch
    gate order (r, z, n). The biases are extra columns that multiply a constant 1 appended
    to each input vector, the feature standardisation is folded into layer 0, and the r/z
    rows are pre-halved so that sigmoid(a) = 0.5 * tanh(a / 2) + 0.5 needs a single tanh.
    """

    def __init__(self, path):
        with np.load(path) as w:
            self.lo, self.hi = w["lo"], w["hi"]            # feature clamp, in raw units
            self.head = np.ascontiguousarray(w["head"])    # [2, hidden + 1]
            matrices = []
            while f"W{len(matrices)}" in w.files:
                i = len(matrices)
                matrices.append((np.asfortranarray(w[f"W{i}"]), np.asfortranarray(w[f"R{i}"])))
        self.x = np.ones(len(self.lo) + 1, dtype=np.float32)       # features + constant 1
        self.features = self.x[:-1]
        self.layers, self.states = [], []
        below = self.x
        for W, R in matrices:
            H = R.shape[1] - 1
            h_aug = np.zeros(H + 1, dtype=np.float32)              # hidden state + constant 1
            h_aug[H] = 1.0
            h = h_aug[:H]
            gi = np.empty(3 * H, dtype=np.float32)
            gh = np.empty(3 * H, dtype=np.float32)
            self.layers.append((W, R, below, h_aug, h, gi, gh, gi[:2 * H], gh[:2 * H],
                                gi[:H], gi[H:2 * H], gi[2 * H:], gh[2 * H:], np.empty(H, dtype=np.float32)))
            self.states.append(h)
            below = h_aug
        self.top = below

    def reset(self):
        for h in self.states:
            h.fill(0.0)

    def step(self, features):
        """Advance the state by one row and return float32 [t0, t1]."""
        dot, tanh, add, subtract = np.dot, np.tanh, np.add, np.subtract
        np.clip(features, self.lo, self.hi, out=self.features)
        for W, R, below, h_aug, h, gi, gh, gi_rz, gh_rz, r, z, gi_n, gh_n, tmp in self.layers:
            dot(W, below, out=gi)                  # W_ih x + b_ih
            dot(R, h_aug, out=gh)                  # W_hh h + b_hh
            add(gi_rz, gh_rz, out=gi_rz)
            tanh(gi_rz, out=gi_rz)
            gi_rz *= 0.5
            gi_rz += 0.5                           # r and z gates
            gh_n *= r
            gh_n += gi_n
            tanh(gh_n, out=gh_n)                   # n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
            subtract(h, gh_n, out=tmp)
            tmp *= z
            add(gh_n, tmp, out=h)                  # h = n + z * (h - n), in place
        return dot(self.head, self.top)


class PredictionModel:
    """Averages the networks stored next to this file (weights*.npz); state resets when seq_ix changes."""

    def __init__(self):
        folder = Path(__file__).resolve().parent
        self.networks = [Network(path) for path in sorted(folder.glob("weights*.npz"))]
        self.scale = np.float32(1.0 / len(self.networks))
        self.seq_ix = None

    def predict(self, data_point):
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            for network in self.networks:
                network.reset()
        features = np.asarray(data_point.state, dtype=np.float32)
        total = self.networks[0].step(features)
        for network in self.networks[1:]:
            total += network.step(features)
        if not data_point.need_prediction:
            return None
        return total * self.scale if len(self.networks) > 1 else total     # float32 [t0, t1]


if __name__ == "__main__":
    import argparse
    import sys
    import time

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", help="score a labeled validation parquet row by row")
    parser.add_argument("--benchmark", type=int, default=0, metavar="ROWS",
                        help="print microseconds per row on synthetic rows")
    args = parser.parse_args()

    if args.benchmark:
        class Row:
            __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")

            def __init__(self, step, state):
                self.seq_ix, self.step_in_seq, self.need_prediction, self.state = 0, step, step >= 99, state

        states = np.random.default_rng(0).standard_normal((args.benchmark, 112)).astype(np.float32)
        rows = [Row(step, state) for step, state in enumerate(states)]
        model = PredictionModel()
        best = float("inf")
        for _ in range(5):
            model.seq_ix = None
            started = time.perf_counter()
            for row in rows:
                model.predict(row)
            best = min(best, time.perf_counter() - started)
        print(f"{best / len(rows) * 1e6:.2f}")

    if args.validation:
        here = Path(__file__).resolve()
        for folder in (Path.cwd(), *here.parents):        # utils.py lives in the starterpack root
            if (folder / "utils.py").exists():
                sys.path.insert(0, str(folder))
                break
        from utils import ScorerStepByStep
        print(ScorerStepByStep(args.validation).score(PredictionModel()))
