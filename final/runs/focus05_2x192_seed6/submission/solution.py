"""Stateful inference for the networks trained by train.py (weights*.npz), one row at a time.

Two implementations of the same arithmetic:
  * Engine: engine.c, compiled when the model is created with the C compiler found on this
    machine. Used if it compiles, loads and reproduces the numpy result on rows.npy.
  * Network: plain numpy. The reference, and the fallback when there is no compiled engine.
    If that fallback is too slow for an average of several networks, the last ones are left out.
Set SOLUTION_ENGINE=numpy to force the numpy path (with every network).
"""
from pathlib import Path
import os
import sys
import time

# One BLAS thread: the scorer has a single vCPU and the matrices are small.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np


class Network:
    """One model, advanced one row at a time: [causal convolutions ->] stacked GRU [-> attention].

    Every matrix carries its bias as a last column that multiplies a constant 1 appended to
    the vector it is applied to, and the feature standardisation is folded into whatever
    reads the features.

    GRU: per layer, W = [W_ih | b_ih] and R = [W_hh | b_hh] in PyTorch gate order (r, z, n),
    with the r/z rows pre-halved so that sigmoid(a) = 0.5 * tanh(a / 2) + 0.5 needs a single tanh.

    Convolutions (present if the file has C0, C1, ...): stage i keeps the rows of its input
    that its taps still need, oldest first, as one flat vector; C{i} is the convolution
    written as a matrix on that vector, with zero columns for the rows between taps. The
    last stage writes next to the features in the GRU's input vector.

    Attention (present if the file has Q): every `stride` rows the top GRU state is stored,
    as a key and a value, in a memory of `slots` entries. Each row turns its top state into
    a query, takes a softmax per head over the memory plus one empty entry, and the head
    reads the weighted values next to the top state. M and Vt hold the keys and the values
    of all heads, each head in its own block, so one product serves all heads.
    """

    def __init__(self, path):
        with np.load(path) as file:
            w = {name: file[name] for name in file.files}
        self.lo, self.hi = w["lo"], w["hi"]                        # feature clamp, in raw units
        self.head = np.ascontiguousarray(w["head"])
        n = len(self.lo)

        convolutions = []
        while f"C{len(convolutions)}" in w:
            convolutions.append(np.asfortranarray(w[f"C{len(convolutions)}"]))
        local = convolutions[-1].shape[0] if convolutions else 0
        self.x = np.ones(n + local + 1, dtype=np.float32)          # GRU input: features, convolutions, constant 1
        self.features = self.x[:n]
        histories = [np.ones(C.shape[1], dtype=np.float32) for C in convolutions]
        self.stages, self.shifts, width, kept_rows = [], [], n, 0
        for i, C in enumerate(convolutions):
            history = histories[i]
            kept_rows += (len(history) - 1) // width
            # Dropping the oldest row moves the rest down by `width`; the newest row is the last before the 1.
            self.shifts.append((history[:-1 - width], history[width:-1]))
            out = histories[i + 1][-1 - C.shape[0]:-1] if i + 1 < len(convolutions) else self.x[n:n + local]
            self.stages.append((C, history, out))
            width = C.shape[0]
        self.newest = histories[0][-1 - n:-1] if convolutions else None

        self.layers, self.states = [], []
        attention = "Q" in w
        below, i = self.x, 0
        while f"W{i}" in w:
            W, R = np.asfortranarray(w[f"W{i}"]), np.asfortranarray(w[f"R{i}"])
            H = R.shape[1] - 1
            last = f"W{i + 1}" not in w
            # hidden state + constant 1 (+ what the attention read, for the top layer)
            buffer = np.zeros(H + 1 + (w["Q"].shape[0] if last and attention else 0), dtype=np.float32)
            buffer[H] = 1.0
            h_aug, h = buffer[:H + 1], buffer[:H]
            gi = np.empty(3 * H, dtype=np.float32)
            gh = np.empty(3 * H, dtype=np.float32)
            self.layers.append((W, R, below, h_aug, h, gi, gh, gi[:2 * H], gh[:2 * H],
                                gi[:H], gi[H:2 * H], gi[2 * H:], gh[2 * H:], np.empty(H, dtype=np.float32)))
            self.states.append(h)
            below, i = h_aug, i + 1
        self.top, self.top_state = buffer, h_aug

        self.slots = 0
        if attention:
            self.slots, self.stride, self.heads = (int(v) for v in w["attention"])
            self.Q, self.K, self.V = (np.asfortranarray(w[name]) for name in "QKV")
            self.key_position, self.value_position = w["key_position"], w["value_position"]   # [heads, slots, width]
            D = self.Q.shape[0]
            rows = self.heads * (self.slots + 1)
            self.M = np.zeros((rows, D + 1), dtype=np.float32, order="F")      # scores = M [query, 1]
            self.Vt = np.zeros((D, rows), dtype=np.float32, order="F")         # read = Vt weights
            self.q = np.ones(D + 1, dtype=np.float32)
            self.query = self.q[:D]
            self.scores = np.empty(rows, dtype=np.float32)
            self.scores2 = self.scores.reshape(self.heads, self.slots + 1)
            self.peak = np.empty(self.heads, dtype=np.float32)
            self.total = np.empty(self.heads, dtype=np.float32)
            self.peak2, self.total2 = self.peak[:, None], self.total[:, None]
            self.ones = np.ones(self.slots + 1, dtype=np.float32)
            self.read = self.top[H + 1:]
            self.read2 = self.read.reshape(self.heads, D // self.heads)
            self.keys = np.zeros((self.slots, D), dtype=np.float32)
            self.values = np.zeros((self.slots, D), dtype=np.float32)

        self.initial = []
        self.reset()
        if convolutions:
            # Before the first row every earlier row counts as the feature mean (a standardised
            # zero). Feed the mean until every stage holds nothing else and keep that as the start.
            mean = w["mean"]
            for _ in range(kept_rows):
                self.step(mean)
            self.initial = [history.copy() for history in histories]
            self.reset()

    def reset(self):
        for h in self.states:
            h.fill(0.0)
        for (_, history, _), start in zip(self.stages, self.initial):
            history[:] = start
        if self.slots:
            self.row = self.filled = 0
            self.M.fill(0.0)
            self.M[:, -1] = -1e30                                   # an empty memory entry is never read ...
            self.M[self.slots::self.slots + 1, -1] = 0.0            # ... the extra entry of each head always can be
            self.Vt.fill(0.0)
            self.read.fill(0.0)

    def store(self):
        """Put the top state into the memory as its newest entry; the oldest entry drops out."""
        slots, D = self.slots, self.keys.shape[1]
        d = D // self.heads
        self.keys[:-1] = self.keys[1:]
        self.values[:-1] = self.values[1:]
        np.dot(self.K, self.top_state, out=self.keys[-1])
        np.dot(self.V, self.top_state, out=self.values[-1])
        self.filled = min(self.filled + 1, slots)
        for head in range(self.heads):
            first, columns = head * (slots + 1), slice(head * d, (head + 1) * d)
            self.M[first:first + slots, columns] = self.keys[:, columns] + self.key_position[head]
            self.M[first + slots - self.filled:first + slots, -1] = 0.0
            self.Vt[columns, first:first + slots] = (self.values[:, columns] + self.value_position[head]).T

    def step(self, features):
        """Advance the state by one row and return float32 [t0, t1]."""
        dot, tanh, add, subtract = np.dot, np.tanh, np.add, np.subtract
        if self.stages:
            for older, newer in self.shifts:
                older[:] = newer
            np.clip(features, self.lo, self.hi, out=self.newest)
            self.features[:] = self.newest
            for C, history, out in self.stages:
                dot(C, history, out=out)
                np.maximum(out, 0.0, out=out)
        else:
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
        if self.slots:
            dot(self.Q, self.top_state, out=self.query)
            dot(self.M, self.q, out=self.scores)
            np.maximum.reduce(self.scores2, axis=1, out=self.peak)
            self.scores2 -= self.peak2
            np.exp(self.scores2, out=self.scores2)
            dot(self.scores2, self.ones, out=self.total)
            dot(self.Vt, self.scores, out=self.read)
            self.read2 /= self.total2
            output = dot(self.head, self.top)
            self.row += 1
            if self.row % self.stride == 0:        # stored after this row's output: a row never reads itself
                self.store()
            return output
        return dot(self.head, self.top)


def pack(path):
    """One weights*.npz as (int32 sizes, float32 values) in the order engine_add of engine.c reads them."""
    with np.load(path) as file:
        w = {name: file[name] for name in file.files}
    n = len(w["lo"])
    stages, layers = [], []
    while f"C{len(stages)}" in w:
        stages.append(w[f"C{len(stages)}"].astype(np.float64))
    while f"W{len(layers)}" in w:
        layers.append((w[f"W{len(layers)}"].astype(np.float64), w[f"R{len(layers)}"].astype(np.float64)))
    slots, stride, heads = (int(v) for v in w["attention"]) if "Q" in w else (0, 0, 0)
    sizes = [n, len(stages), len(layers), slots, stride, heads, w["Q"].shape[0] if slots else 0]
    # The engine maps the clamped features from [lo, hi] to [-1, 1]. The weights in the file act
    # on raw features (large offsets, tiny spreads); rewritten for the scaled features they
    # lose the cancellation between large terms.
    lo, hi = w["lo"].astype(np.float64), w["hi"].astype(np.float64)
    center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-30)
    values = [w["lo"], w["hi"], center, 1.0 / half]
    width = n
    for C in stages:
        out = C.shape[0]
        taps, bias = C[:, :-1].reshape(out, -1, width), C[:, -1]       # taps: [out, rows, width], oldest row first
        rows = taps.shape[1]
        used = [r for r in range(rows) if np.any(taps[:, r])]         # the rows between taps are all zero
        if width == n:
            bias = bias + taps.sum(axis=1) @ center
            taps = taps * half
        sizes += [out, width, len(used), rows, *[rows - 1 - r for r in used]]
        values += [taps[:, r].T for r in used] + [bias]
        width = out
    for i, (W, R) in enumerate(layers):
        weights, bias = W[:, :-1].copy(), W[:, -1]
        if i == 0:
            bias = bias + weights[:, :n] @ center
            weights[:, :n] *= half
        sizes += [weights.shape[1], R.shape[1] - 1]
        values += [weights.T, bias, R[:, :-1].T, R[:, -1]]             # matrices column by column
    if slots:
        values += [w["Q"].T, w["K"].T, w["V"].T, w["key_position"], w["value_position"]]
    values.append(w["head"])
    flat = np.concatenate([np.ascontiguousarray(a, dtype=np.float32).ravel() for a in values])
    return np.asarray(sizes, dtype=np.int32), flat


class Engine:
    """The networks of the given weight files inside engine.c, compiled here and now."""

    # Tried in order until one compiles. HALF_PRECISION takes effect only on CPUs with F16C, FMA and AVX2.
    FLAGS = (["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-DHALF_PRECISION"],
             ["-O3", "-fno-math-errno", "-fno-trapping-math"],
             ["-O2"])

    def __init__(self, source, paths):
        import ctypes
        import shutil
        import subprocess
        import tempfile

        compiler = next((name for name in ("gcc", "cc", "clang") if shutil.which(name)), None)
        if compiler is None:
            raise RuntimeError("no C compiler found")
        # The compiler's own folder first on PATH: on Windows its helper programs need the DLLs next to it.
        search = {**os.environ, "PATH": os.path.dirname(shutil.which(compiler)) + os.pathsep + os.environ.get("PATH", "")}
        probe = "import ctypes, sys; sys.exit(ctypes.CDLL(sys.argv[1]).engine_selftest())"
        lib, problem = None, "nowhere to build"
        # Build in the temporary folder, or else next to this file, in the working folder or in the cache folder.
        for place in (None, str(Path(source).parent), os.getcwd(), os.environ.get("XDG_CACHE_HOME")):
            try:
                library = Path(tempfile.mkdtemp(prefix="engine_", dir=place)) / ("engine.dll" if os.name == "nt" else "engine.so")
            except OSError as error:
                problem = str(error)
                continue
            for flags in self.FLAGS:
                run = subprocess.run([compiler, *flags, "-shared", "-fPIC", "-o", str(library), str(source), "-lm"],
                                     capture_output=True, text=True, timeout=600, env=search)
                if run.returncode:
                    problem = f"compiler exit code {run.returncode}: {run.stderr[-300:]}"
                    continue
                # The self-test runs in another process: if this build cannot run here, only that process dies.
                test = subprocess.run([sys.executable, "-c", probe, str(library)], capture_output=True, timeout=600)
                if test.returncode:
                    problem = f"self-test exit code {test.returncode}"
                    continue
                lib = ctypes.CDLL(str(library))
                break
            if lib is not None:
                break
        if lib is None:
            raise RuntimeError(f"engine.c could not be built ({problem})")
        lib.engine_create.restype = ctypes.c_void_p
        lib.engine_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.engine_reset.argtypes = [ctypes.c_void_p]
        lib.engine_reset.restype = None
        lib.engine_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.engine_step.restype = None
        self.lib, self.handle = lib, ctypes.c_void_p(lib.engine_create())
        for path in paths:
            sizes, values = pack(path)
            if lib.engine_add(self.handle, sizes.ctypes.data, values.ctypes.data):
                raise RuntimeError(f"engine.c could not load {path.name}")
        self.features = np.zeros(int(sizes[0]), dtype=np.float32)
        self.output = np.zeros(2, dtype=np.float32)
        self.arguments = (self.handle, ctypes.c_void_p(self.features.ctypes.data), ctypes.c_void_p(self.output.ctypes.data))
        self.advance = lib.engine_step
        self.description = f"{compiler} {' '.join(flags)}, {'half' if lib.engine_half() else 'full'} precision"

    def reset(self):
        self.lib.engine_reset(self.handle)

    def step(self, features):
        """Advance every network by one row; returns the mean [t0, t1] in a buffer that the next call overwrites."""
        self.features[:] = features
        self.advance(*self.arguments)
        return self.output


def compiled_engine(source, paths, networks, rows, tolerance=5e-3):
    """An Engine that reproduces the mean of the numpy `networks` on `rows`, or None."""
    try:
        engine = Engine(source, paths)
        for row in rows:
            expected = sum(network.step(row) for network in networks) / len(networks)
            if not np.abs(engine.step(row) - expected).max() < tolerance:      # also catches NaN
                raise RuntimeError("the compiled engine does not reproduce numpy")
        engine.reset()
        return engine
    except Exception as error:
        print(f"solution.py: no compiled engine ({error}); running in numpy", file=sys.stderr)
        return None


def affordable(networks, rows, budget=55.0):
    """The leading networks whose numpy time stays within `budget` microseconds per row.

    Only matters when an average of several networks has to run without the compiled
    engine: better to answer with fewer networks than to run out of time.
    """
    kept, spent = [], 0.0
    for network in networks:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            for row in rows:
                network.step(row)
            best = min(best, time.perf_counter() - started)
        spent += best / len(rows) * 1e6
        if kept and spent > budget:
            print(f"solution.py: numpy is too slow for {len(networks)} networks; using {len(kept)}", file=sys.stderr)
            break
        kept.append(network)
    return kept


class PredictionModel:
    """Averages the networks stored next to this file (weights*.npz); state resets when seq_ix changes."""

    def __init__(self):
        folder = Path(__file__).resolve().parent
        paths = sorted(folder.glob("weights*.npz"))
        self.networks = [Network(path) for path in paths]
        if (folder / "rows.npy").exists():
            rows = np.load(folder / "rows.npy")            # real feature rows, for the self-check
        else:
            spread = (self.networks[0].hi - self.networks[0].lo) / 16
            rows = (self.networks[0].lo + 8 * spread + spread * np.random.default_rng(0).standard_normal((200, len(spread)))).astype(np.float32)
        self.engine = None
        if os.environ.get("SOLUTION_ENGINE", "") != "numpy":
            self.engine = compiled_engine(folder / "engine.c", paths, self.networks, rows)
            if self.engine is None and len(self.networks) > 1:
                self.networks = affordable(self.networks, rows)
        self.scale = np.float32(1.0 / len(self.networks))
        self.seq_ix = None

    def predict(self, data_point):
        if self.engine is not None:
            if data_point.seq_ix != self.seq_ix:
                self.seq_ix = data_point.seq_ix
                self.engine.reset()
            output = self.engine.step(data_point.state)
            return output.copy() if data_point.need_prediction else None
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
        print("engine:", model.engine.description if model.engine else "numpy", file=sys.stderr)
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
