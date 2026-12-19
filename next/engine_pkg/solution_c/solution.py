"""Highway ResConnectomeAuxiliaryGRU -- fast stateful inference.

Primary engine : gru_engine.c compiled at start-up with the image's gcc (build-essential) and
                 called through ctypes, one call per row (features + 2 GRU blocks + head in C).
Fallback engine: ONNX Runtime on a lean packed graph (features in-graph, IOBinding, 1 call/row)
                 holding model 0 only, so an ensemble degrades to its first member instead of timing out.
A start-up self-test runs both engines on the same synthetic rows and keeps the C engine only if
it matches ORT to 1e-3; any compile/load/self-test failure silently selects the ORT fallback.
Force an engine with env SOLUTION_ENGINE=c|ort.

weights.npz holds K models (keys "m0/<name>", "m1/<name>", ...); predictions are averaged.
FP16_WEIGHTS=True stores matrices as fp16 (F16C) -> half the bytes per row (use for K>=2).
TIMING_PROBE_COPIES=n runs n extra copies of model 0 but returns model 0's prediction only:
the score is unchanged and the platform duration measures the cost of a (1+n)-model ensemble.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import ctypes
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
TILE = 64
FP16_WEIGHTS = False
TIMING_PROBE_COPIES = 0


# ----------------------------------------------------------------------------- C engine
def _compile(src, extra=()):
    is_win = sys.platform.startswith("win")
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise RuntimeError("no compiler")
    name = "gru.dll" if is_win else "libgru.so"
    last = None
    for base in (None, os.environ.get("XDG_CACHE_HOME"), str(HERE), "/dev/shm"):
        try:
            d = tempfile.mkdtemp(prefix="gru_", dir=base)
        except Exception as e:                       # noqa: BLE001
            last = repr(e)
            continue
        out = os.path.join(d, name)
        for opt in (["-O3", "-march=native"], ["-O2", "-mf16c", "-mavx"] if extra else ["-O2"]):
            cmd = [cc, *opt, *extra, "-ffp-contract=off", "-shared", str(src), "-o", out]
            cmd += ["-static-libgcc"] if is_win else ["-fPIC", "-lm"]
            try:
                env = dict(os.environ, PATH=os.path.dirname(cc) + os.pathsep + os.environ.get("PATH", ""))
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
                if r.returncode == 0:
                    return ctypes.CDLL(out)          # may fail on noexec mounts -> next dir
                last = r.stderr[-500:]
            except Exception as e:                   # noqa: BLE001
                last = repr(e)
    raise RuntimeError(f"compile/load failed: {last}")


def _tiles(W):
    K, N = W.shape
    return np.ascontiguousarray(W.reshape(K, N // TILE, TILE).transpose(1, 0, 2).reshape(-1), dtype=np.float32)


def _model_arrays(W):
    """[(is_matvec_matrix, float32 array)] in the order eng_create() expects."""
    f = lambda a: (False, np.ascontiguousarray(a, dtype=np.float32).reshape(-1))
    t = lambda a: (True, _tiles(a))
    arr = [f(W["in_ln_w"]), f(W["in_ln_b"]), t(W["ip_W"]), f(W["ip_b"])]
    for j in range(2):
        G = W[f"b{j}_W"].shape[0]
        arr += [f(W[f"b{j}_ln_w"]), f(W[f"b{j}_ln_b"]), t(W[f"b{j}_W"].T), f(W[f"b{j}_B"][:G]),
                t(W[f"b{j}_R"].T), f(W[f"b{j}_B"][G:]), t(W[f"b{j}_g_W"]), f(W[f"b{j}_g_b"])]
    arr += [f(W["out_ln_w"]), f(W["out_ln_b"]), t(W["hd0_W"]), f(W["hd0_b"]),
            f(W["hd3_W"].T), f(W["hd3_b"]), f(W["cal_a"]), f(W["cal_b"])]
    return arr


class _CEngine:
    def __init__(self, Ws, fp16=False):
        lib = _compile(HERE / "gru_engine.c", ("-DWF16",) if fp16 else ())
        lib.eng_create.restype = ctypes.c_void_p
        lib.eng_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.eng_step.restype = ctypes.c_int
        lib.eng_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        if bool(lib.eng_wf16()) != fp16:
            raise RuntimeError("engine build / weight format mismatch")
        arrays, Hs = [], []
        for W in Ws:
            for is_mat, a in _model_arrays(W):
                if fp16 and is_mat:
                    a = a.astype(np.float16).view(np.float32)    # two halves per float32 slot
                arrays.append(a)
            Hs.append(W["b0_R"].shape[1])
        offs, pos = [], 0
        for a in arrays:
            offs.append(pos)
            pos += (a.size + 7) // 8 * 8
        raw = np.zeros(pos + 16, np.float32)
        shift = ((-raw.ctypes.data) % 32) // 4
        self._raw = raw
        blob = raw[shift: shift + pos]
        for a, o in zip(arrays, offs):
            blob[o: o + a.size] = a
        self._offs = np.array(offs, np.int64)
        self._Hs = np.array(Hs, np.int32)
        self.lib = lib
        self.h = lib.eng_create(blob.ctypes.data, self._offs.ctypes.data, self._Hs.ctypes.data, len(Ws))
        if not self.h:
            raise RuntimeError("eng_create failed")
        self.K = len(Ws)


# ----------------------------------------------------------------------------- ORT fallback
class _OrtPacked:
    """packed graph: x[1,112], state[1,S] -> out[1,S+2K]; state = [prev|ema|h0|h1...]."""
    def __init__(self, path, S, K):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.use_per_session_threads = True
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        self.S, self.K = S, K
        self.xbuf = np.zeros((1, 112), np.float32)
        self.bufs = [np.zeros((1, S + 2 * K), np.float32), np.zeros((1, S + 2 * K), np.float32)]
        xo = ort.OrtValue.ortvalue_from_numpy(self.xbuf)
        self.binds = []
        for i in range(2):
            b = self.sess.io_binding()
            b.bind_ortvalue_input("x", xo)
            b.bind_ortvalue_input("state", ort.OrtValue.ortvalue_from_numpy(self.bufs[1 - i][:, :S]))
            b.bind_ortvalue_output("out", ort.OrtValue.ortvalue_from_numpy(self.bufs[i]))
            self.binds.append(b)
        self.i = 0

    def step(self, x, reset):
        if reset:
            st = self.bufs[1 - self.i]
            st[0, :self.S] = 0.0
            st[0, :112] = x
            st[0, 112:224] = x
        np.copyto(self.xbuf[0], x)
        i = self.i
        self.sess.run_with_iobinding(self.binds[i])
        self.i = 1 - i
        return self.bufs[i][0, self.S:]


# ----------------------------------------------------------------------------- model
def _load_weights():
    z = np.load(HERE / "weights.npz")
    keys = sorted({k.split("/", 1)[0] for k in z.files})
    return [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(m + "/")} for m in keys]


class PredictionModel:
    def __init__(self):
        Ws = _load_weights()
        self.K = len(Ws)
        S0 = 224 + 2 * Ws[0]["b0_R"].shape[1]
        self.ort = _OrtPacked(HERE / "model_packed.onnx", S0, 1)       # model 0 only
        self.xbuf = np.zeros(112, np.float32)
        self.cur = None
        self.engine = "ort"
        want = os.environ.get("SOLUTION_ENGINE", "auto")
        self.Kc = self.K + TIMING_PROBE_COPIES       # C engine runs Kc models, uses the first K
        self.cout = np.zeros(2 * self.Kc, np.float32)
        if want in ("auto", "c"):
            try:
                self.c = _CEngine(Ws + [Ws[0]] * TIMING_PROBE_COPIES, fp16=FP16_WEIGHTS)
                self._step = self.c.lib.eng_step
                self._h = self.c.h
                self._xp = self.xbuf.ctypes.data
                self._op = self.cout.ctypes.data
                self.self_test_err = self._self_test()
                if self.self_test_err < (1e-2 if FP16_WEIGHTS else 1e-3):
                    self.engine = "c"
            except Exception as e:  # noqa: BLE001
                if want == "c":
                    raise
                self.c_error = repr(e)
        if self.engine != "c":
            self.predict = self._predict_ort      # instance attribute shadows the class method

    def _self_test(self):
        rng = np.random.default_rng(12345)
        X = (rng.standard_normal((400, 112)) * 0.5).astype(np.float32).cumsum(0) * np.float32(0.1)
        worst = 0.0
        for t in range(X.shape[0]):
            np.copyto(self.xbuf, X[t])
            self._step(self._h, self._xp, self._op, int(t == 0))
            ref = self.ort.step(X[t], t == 0)
            worst = max(worst, float(np.abs(self.cout[:2] - ref).max()))
        return worst

    def predict(self, dp):
        """C-engine path (default); replaced per-instance by _predict_ort when the C engine is unavailable."""
        reset = 0
        if dp.seq_ix != self.cur:
            self.cur = dp.seq_ix
            reset = 1
        np.copyto(self.xbuf, dp.state)
        self._step(self._h, self._xp, self._op, reset)
        if not dp.need_prediction:
            return None
        if self.K == 1:
            return self.cout[:2].copy()                # always a fresh array
        return self.cout[: 2 * self.K].reshape(self.K, 2).mean(0)

    def _predict_ort(self, dp):
        reset = dp.seq_ix != self.cur
        if reset:
            self.cur = dp.seq_ix
        o = self.ort.step(dp.state, reset)
        if not dp.need_prediction:
            return None
        return o.copy()
