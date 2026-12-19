"""ResGRU-family ensemble (structurally different members) -- fast stateful inference.

Primary engine : gru_engine.c (engine2, API 4), compiled at start-up with the image's gcc and called once per row
                 through ctypes. One call computes the shared feature bank (x, dx, every EMA the members need, in
                 float32 for 'stream' members and float64 for 'multiscale' members), runs all K members and the
                 weighted average. Build ladder: -O3 -march=native -> -O3 -mavx2 -mfma (-mf16c) if /proc/cpuinfo
                 has them -> -O2 generic (fp32 weights). Every candidate build is first exercised in a CHILD process
                 (a SIGILL/SIGSEGV cannot kill the scorer), then loaded in-process; both runs are checked against a
                 float64 numpy reference of EVERY member (and the weighted average) on synthetic rows incl. extremes.
Two-speed members (API 5, 2026-11-09): cfg slow_H > 0 adds a slow lane stepped only on marker rows (see gru_engine.c).
Fallback engine: ONNX Runtime on model_fallback.onnx (packed graph, features in-graph, one call per row) holding the
                 first FALLBACK_MEMBERS members (default 1 = member 0 only; put the cheapest strong member first).
Force an engine with env SOLUTION_ENGINE=c|ort; SOLUTION_VERBOSE=1 prints the selection to stderr.

weights.npz: "m<k>/<name>" arrays per member (matrices may be float16), "meta/member_weights",
             "meta/config" (JSON: member configs, feature bank, fallback state layout).
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
import json
import shutil
import subprocess
import sys
import tempfile
from math import erf
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# ---- package configuration (rewritten by make_solution.py) -------------------------------------------------
TIMING_PROBE_COPIES = 0      # extra zero-weight copies of member 0: same score, duration of a (K+n)-member run
ENGINE_SIGNATURE = False     # probe builds only: if the ORT fallback is used, zero the prediction on rows with
                             # step % 64 == 0 so the leaderboard score reveals which engine ran
FALLBACK_MEMBERS = 1         # members held by model_fallback.onnx
# -------------------------------------------------------------------------------------------------------------
SELFTEST_TOL = 1e-3
API = 5
NF, TILE = 112, 64
MAXL, MAXIDX = 4, 8
APM = 4 + 8 * MAXL + 10 + 4 + 8 * MAXL
ICFG, FCFG = 24, 4
A_IN_LN_W, A_IN_LN_B, A_IP_W, A_IP_B, A_BLK = 0, 1, 2, 3, 4
A_OUT_LN_W = 4 + 8 * MAXL
A_OUT_LN_B, A_HD0_W, A_HD0_B, A_HD3_WT, A_HD3_B, A_CAL_A, A_CAL_B, A_X_MEAN, A_X_STD = range(A_OUT_LN_W + 1, A_OUT_LN_W + 10)
A_S_IN_W, A_S_IN_B, A_S_LN_W, A_S_LN_B, A_SBLK = range(A_X_STD + 1, A_X_STD + 6)   # two-speed slow lane


BLOCK_CODE = {"highway": 0, "plain": 1, "resscale": 2, "lrgate": 3}
C_RANK = 20
C_SH, C_SL, C_MKCOL = 21, 22, 23                 # two-speed: slow width, slow blocks, marker column


def _mats(L):
    return ("ip_W", "hd0_W", "s_in_W") + tuple(f"b{j}_{n}" for j in range(L) for n in ("W", "R", "g_W", "gd_W", "gu_W")) \
        + tuple(f"s{j}_{n}" for j in range(MAXL) for n in ("W", "R", "g_W"))


def _log(msg):
    if os.environ.get("SOLUTION_VERBOSE"):
        print(f"[solution] {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------- weights / packing
def _load_package():
    z = np.load(HERE / "weights.npz")
    cfg = json.loads(str(z["meta/config"]))
    K = len(cfg["members"])
    Ws = [{k.split("/", 1)[1]: z[k] for k in z.files if k.startswith(f"m{i}/")} for i in range(K)]
    wts = [float(w) for w in z["meta/member_weights"]] if "meta/member_weights" in z.files else [1.0 / K] * K
    return Ws, cfg["members"], wts, [tuple(b) for b in cfg["bank"]], cfg.get("fallback")


def _tiles(W):
    """[K, N] -> tile-major [N//64][K][64], then (N % 64 == 32) one 32-wide tail tile [K][32] (2026-11-09)."""
    K, N = W.shape
    assert N % (TILE // 2) == 0, N
    F = N // TILE * TILE
    full = W[:, :F].reshape(K, N // TILE, TILE).transpose(1, 0, 2).reshape(-1)
    return np.ascontiguousarray(np.concatenate([full, np.ascontiguousarray(W[:, F:]).reshape(-1)]) if N > F else full)


def _model_arrays(W, c, wf16):
    """APM arrays in eng_create() slot order (None = absent); matrices tile-packed (fp16 bits viewed as float32)."""
    def f(a):
        return np.ascontiguousarray(a, dtype=np.float32).reshape(-1)

    def t(a):
        a = _tiles(np.asarray(a, np.float16 if wf16 else np.float32))
        return a.view(np.float32) if wf16 else a

    L, H = int(c["n_layers"]), int(c["H"])
    arr = [None] * APM
    if c["in_norm"]:
        arr[A_IN_LN_W], arr[A_IN_LN_B] = f(W["in_ln_w"]), f(W["in_ln_b"])
    arr[A_IP_W], arr[A_IP_B] = t(W["ip_W"]), f(W["ip_b"])
    G = 3 * H
    for j in range(L):
        b = A_BLK + 8 * j
        bk = c["block"]
        if bk != "plain":                                  # pre-LayerNorm of highway / resscale / lrgate
            arr[b + 0], arr[b + 1] = f(W[f"b{j}_ln_w"]), f(W[f"b{j}_ln_b"])
        if bk == "highway":
            arr[b + 6], arr[b + 7] = t(W[f"b{j}_g_W"]), f(W[f"b{j}_g_b"])
        elif bk == "resscale":                             # per-unit scale in the gate-bias slot
            arr[b + 7] = f(W[f"b{j}_s"])
        elif bk == "lrgate":                               # down [2H,r] then up [r,H], packed back to back
            arr[b + 6] = np.concatenate([t(W[f"b{j}_gd_W"]), t(W[f"b{j}_gu_W"])])
            arr[b + 7] = f(W[f"b{j}_g_b"])
        arr[b + 2], arr[b + 3] = t(np.asarray(W[f"b{j}_W"]).T), f(W[f"b{j}_B"][:G])
        arr[b + 4], arr[b + 5] = t(np.asarray(W[f"b{j}_R"]).T), f(W[f"b{j}_B"][G:])
    if c["out_norm"]:
        arr[A_OUT_LN_W], arr[A_OUT_LN_B] = f(W["out_ln_w"]), f(W["out_ln_b"])
    arr[A_HD0_W], arr[A_HD0_B] = t(W["hd0_W"]), f(W["hd0_b"])
    arr[A_HD3_WT], arr[A_HD3_B] = f(np.asarray(W["hd3_W"], np.float32).T), f(W["hd3_b"])
    arr[A_CAL_A], arr[A_CAL_B] = f(W["cal_a"]), f(W["cal_b"])
    if c["input"] == "raw_std":
        arr[A_X_MEAN], arr[A_X_STD] = f(W["x_mean"]), f(W["x_std"])
    S = int(c.get("slow_H", 0))
    if S:                                                  # two-speed slow lane (highway blocks of width S)
        arr[A_S_IN_W], arr[A_S_IN_B] = t(W["s_in_W"]), f(W["s_in_b"])
        arr[A_S_LN_W], arr[A_S_LN_B] = f(W["s_ln_w"]), f(W["s_ln_b"])
        for j in range(int(c["slow_L"])):
            b = A_SBLK + 8 * j
            arr[b + 0], arr[b + 1] = f(W[f"s{j}_ln_w"]), f(W[f"s{j}_ln_b"])
            arr[b + 2], arr[b + 3] = t(np.asarray(W[f"s{j}_W"]).T), f(W[f"s{j}_B"][:3 * S])
            arr[b + 4], arr[b + 5] = t(np.asarray(W[f"s{j}_R"]).T), f(W[f"s{j}_B"][3 * S:])
            arr[b + 6], arr[b + 7] = t(W[f"s{j}_g_W"]), f(W[f"s{j}_g_b"])
    return arr


def _icfg(c):
    v = np.zeros(ICFG, np.int32)
    raw = c["input"] == "raw_std"
    idx = [] if raw else list(c["bank_idx"])
    v[:9] = [c["H"], c["Hd"], c["n_layers"], 1 if raw else 0, c["in_dim"], int(bool(c["in_norm"])),
             int(bool(c["out_norm"])), BLOCK_CODE[c["block"]], len(idx)]
    v[9: 9 + len(idx)] = idx
    v[C_RANK] = int(c.get("rank", 0)) if c["block"] == "lrgate" else 0
    if c.get("slow_H"):
        v[C_SH], v[C_SL], v[C_MKCOL] = int(c["slow_H"]), int(c["slow_L"]), int(c["marker_col"])
    return v


# ----------------------------------------------------------------------------- float64 reference (self-test)
def _ref_inputs(X, resets, c, W):
    """member input rows [T, in_dim] float32, computed with exactly the C engine's feature arithmetic."""
    X = np.asarray(X, np.float32)
    T = len(X)
    raw = c["input"] == "raw_std"
    alphas = [] if raw else list(c["alphas"])
    e64 = bool(c.get("ema64", False))
    a32 = [np.float32(a) for a in alphas]
    a64 = [np.float64(a) for a in alphas]
    out = np.empty((T, NF if raw else NF * (2 + len(alphas))), np.float32)
    if raw:
        mean = np.asarray(W["x_mean"], np.float32); std = np.asarray(W["x_std"], np.float32)
        cv = np.float32(c["clamp"])
    prev = np.zeros(NF, np.float32)
    ema = []
    for t in range(T):
        x = X[t]
        if resets[t]:
            x0 = np.where(np.isfinite(x), x, np.float32(0)).astype(np.float32)
            prev = x0.copy()
            ema = [x0.astype(np.float64) if e64 else x0.copy() for _ in alphas]
        x = np.where(np.isfinite(x), x, prev).astype(np.float32)
        if raw:
            out[t] = np.clip((x - mean) / std, -cv, cv)
            prev = x
            continue
        out[t, :NF] = x
        out[t, NF:2 * NF] = x - prev
        prev = x
        xd = x.astype(np.float64)
        for j in range(len(alphas)):
            if e64:
                ema[j] = ema[j] + a64[j] * (xd - ema[j])
                out[t, (2 + j) * NF:(3 + j) * NF] = (xd - ema[j]).astype(np.float32)
            else:
                ema[j] = ema[j] + a32[j] * (x - ema[j])
                out[t, (2 + j) * NF:(3 + j) * NF] = x - ema[j]
    return out


def _ln(x, w, b):
    mu = x.mean(); d = x - mu
    return d / np.sqrt((d * d).mean() + 1e-5) * w + b


def _sig(x):
    with np.errstate(over="ignore"):                   # exp overflow -> inf -> sigmoid 0 (correct limit)
        return 1.0 / (1.0 + np.exp(-x))


def _ref_member(W, c, X, resets, inputs=None):
    """float64 reference of one member over rows X (resets[t] = start of a sequence). Returns [T, 2]."""
    S = (_ref_inputs(X, resets, c, W) if inputs is None else inputs).astype(np.float64)
    W = {k: np.asarray(v, np.float64) for k, v in W.items()}
    H, L, bk = int(c["H"]), int(c["n_layers"]), c["block"]
    hw = bk != "plain"                                  # pre-LayerNorm everywhere but 'plain'
    P = np.empty((len(S), 2))
    h = [np.zeros(H) for _ in range(L)]
    SH, SL = int(c.get("slow_H", 0)), int(c.get("slow_L", 0))
    if SH:                                              # two-speed: marker test in float32 on the cleaned raw x
        mcol, mval, mtol = int(c["marker_col"]), np.float32(c["marker_val"]), np.float32(c["marker_tol"])
    sh, slast = [np.zeros(SH) for _ in range(SL)], np.zeros(SH)
    for t in range(len(S)):
        if resets[t]:
            h = [np.zeros(H) for _ in range(L)]
            sh, slast = [np.zeros(SH) for _ in range(SL)], np.zeros(SH)
        s = S[t]
        if c["in_norm"]:
            s = _ln(s, W["in_ln_w"], W["in_ln_b"])
        u = s @ W["ip_W"] + W["ip_b"]
        for k in range(L):
            v = _ln(u, W[f"b{k}_ln_w"], W[f"b{k}_ln_b"]) if hw else u
            gx = W[f"b{k}_W"] @ v + W[f"b{k}_B"][:3 * H]
            gh = W[f"b{k}_R"] @ h[k] + W[f"b{k}_B"][3 * H:]
            z = _sig(gx[:H] + gh[:H]); r = _sig(gx[H:2 * H] + gh[H:2 * H]); n = np.tanh(gx[2 * H:] + r * gh[2 * H:])
            h[k] = (1 - z) * n + z * h[k]
            if bk == "highway":
                g = _sig(np.concatenate([u, h[k]]) @ W[f"b{k}_g_W"] + W[f"b{k}_g_b"])
                u = (1 - g) * u + g * h[k]
            elif bk == "lrgate":
                g = _sig((np.concatenate([u, h[k]]) @ W[f"b{k}_gd_W"]) @ W[f"b{k}_gu_W"] + W[f"b{k}_g_b"])
                u = (1 - g) * u + g * h[k]
            elif bk == "resscale":
                u = u + W[f"b{k}_s"] * h[k]
            else:
                u = h[k]
        o = _ln(u, W["out_ln_w"], W["out_ln_b"]) if c["out_norm"] else u
        if SH:
            if abs(np.float32(S[t, mcol]) - mval) < mtol:  # marker row: step the slow lane
                su = np.concatenate([o, s]) @ W["s_in_W"] + W["s_in_b"]
                for k in range(SL):
                    v = _ln(su, W[f"s{k}_ln_w"], W[f"s{k}_ln_b"])
                    gx = W[f"s{k}_W"] @ v + W[f"s{k}_B"][:3 * SH]
                    gh = W[f"s{k}_R"] @ sh[k] + W[f"s{k}_B"][3 * SH:]
                    z = _sig(gx[:SH] + gh[:SH]); r = _sig(gx[SH:2 * SH] + gh[SH:2 * SH])
                    n = np.tanh(gx[2 * SH:] + r * gh[2 * SH:])
                    sh[k] = (1 - z) * n + z * sh[k]
                    g = _sig(np.concatenate([su, sh[k]]) @ W[f"s{k}_g_W"] + W[f"s{k}_g_b"])
                    su = (1 - g) * su + g * sh[k]
                slast = _ln(su, W["s_ln_w"], W["s_ln_b"])
            o = np.concatenate([o, slast])
        q = o @ W["hd0_W"] + W["hd0_b"]
        q = 0.5 * q * (1.0 + np.array([erf(v * 0.7071067811865476) for v in q]))
        P[t] = np.clip((q @ W["hd3_W"] + W["hd3_b"]) * W["cal_a"] + W["cal_b"], -2, 2)
    return P


def _selftest_inputs(cfgs=()):
    rng = np.random.default_rng(12345)
    X = (rng.standard_normal((300, NF)) * 0.5).astype(np.float32).cumsum(0) * np.float32(0.1)
    X[180:186] *= np.float32(300.0)                     # extreme rows (saturating gates / clamps)
    X[186:190] = X[185]                                 # constant rows
    X[190:192] = np.float32(1e4) * np.sign(X[190:192])
    resets = np.zeros(len(X), bool); resets[0] = True; resets[200] = True   # two sequences
    for c in cfgs:                                      # two-speed members: ~20% marker rows so the slow lane runs
        if c.get("slow_H"):
            mk = np.random.default_rng(777).random(len(X)) < 0.2
            X[mk, int(c["marker_col"])] = np.float32(c["marker_val"])
    return np.ascontiguousarray(X, np.float32), resets


# ----------------------------------------------------------------------------- C engine
def _cpu_flags():
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith(("flags", "Features")):
                    return set(line.split(":", 1)[1].split())
    except Exception:  # noqa: BLE001
        pass
    return None


def _compilers():
    seen, out = set(), []
    for c in (os.environ.get("CC"), "gcc", "cc", "gcc-12", "clang", "/usr/bin/gcc", "/usr/bin/cc", "/usr/local/bin/gcc"):
        if not c:
            continue
        p = shutil.which(c) or (c if os.path.isabs(c) and os.access(c, os.X_OK) else None)
        if p and os.path.realpath(p) not in seen:
            seen.add(os.path.realpath(p)); out.append(p)
    return out


def _build_dirs():
    cands = [None, os.environ.get("XDG_CACHE_HOME"), os.environ.get("HOME"), "/tmp", "/var/tmp", "/dev/shm", str(HERE), os.getcwd()]
    seen = set()
    for c in cands:
        key = c or "<default>"
        if key in seen:
            continue
        seen.add(key)
        try:
            if c:
                os.makedirs(c, exist_ok=True)
            yield tempfile.mkdtemp(prefix="gru2_", dir=c)
        except Exception:  # noqa: BLE001
            continue


def _variants(want_f16):
    is_x86 = (os.uname().machine if hasattr(os, "uname") else "x86_64").lower() in ("x86_64", "amd64", "i686", "i386") \
        if not sys.platform.startswith("win") else True
    flags = _cpu_flags()
    v = []
    if want_f16 and is_x86:
        v.append(("native-f16", ["-O3", "-march=native", "-DWF16"], True))
    v.append(("native", ["-O3", "-march=native"], False))
    if is_x86 and flags is not None and {"avx2", "fma"} <= flags:
        if want_f16 and "f16c" in flags:
            v.append(("avx2-f16", ["-O3", "-mavx2", "-mfma", "-mf16c", "-DWF16"], True))
        v.append(("avx2", ["-O3", "-mavx2", "-mfma"], False))
    v.append(("generic", ["-O2"], False))
    return v


class _CompileError(RuntimeError):
    pass


def _compile(cc, src, opts, d):
    is_win = sys.platform.startswith("win")
    out = os.path.join(d, "gru2.dll" if is_win else "libgru2.so")
    cmd = [cc, *opts, "-std=gnu99", "-ffp-contract=off", "-fno-strict-aliasing", "-shared", str(src), "-o", out]
    cmd += ["-static-libgcc"] if is_win else ["-fPIC", "-lm"]
    env = dict(os.environ, TMPDIR=d, TMP=d, TEMP=d, LC_ALL="C")
    env["PATH"] = os.path.dirname(cc) + os.pathsep + env.get("PATH", "")
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, env=env, cwd=d)
    if r.returncode != 0 or not os.path.exists(out):
        raise _CompileError("compile failed: " + r.stderr.decode("utf-8", "replace")[-400:])
    return out


class _CEngine:
    def __init__(self, lib_path, Ws, cfgs, wts, bank, wf16):
        import ctypes
        lib = ctypes.CDLL(lib_path)
        lib.eng_api_version.restype = ctypes.c_int
        if lib.eng_api_version() != API or lib.eng_arrays_per_model() != APM or lib.eng_icfg_len() != ICFG \
                or lib.eng_fcfg_len() != FCFG:
            raise RuntimeError("engine API mismatch")
        if bool(lib.eng_wf16()) != bool(wf16):
            raise RuntimeError("engine build / weight format mismatch")
        lib.eng_create.restype = ctypes.c_void_p
        lib.eng_create.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int]
        lib.eng_step.restype = ctypes.c_int
        lib.eng_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
        lib.eng_run.restype = ctypes.c_int
        lib.eng_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
        lib.eng_free.restype = None
        lib.eng_free.argtypes = [ctypes.c_void_p]
        arrays = []
        for W, c in zip(Ws, cfgs):
            arrays += _model_arrays(W, c, wf16)
        offs, pos = [], 0
        for a in arrays:
            if a is None:
                offs.append(-1)
            else:
                offs.append(pos); pos += (a.size + 7) // 8 * 8
        raw = np.zeros(pos + 16, np.float32)
        shift = ((-raw.ctypes.data) % 32) // 4
        blob = raw[shift: shift + pos]
        for a, o in zip(arrays, offs):
            if a is not None:
                blob[o: o + a.size] = a
        self._raw = raw                                   # keeps the weights alive for the engine's lifetime
        self._offs = np.array(offs, np.int64)
        self._icfg = np.ascontiguousarray(np.stack([_icfg(c) for c in cfgs]), np.int32)
        fc = np.zeros((len(cfgs), FCFG), np.float32)
        for k, c in enumerate(cfgs):
            fc[k, 0] = wts[k]
            fc[k, 1] = float(c.get("clamp", 8.0))
            if c.get("slow_H"):
                fc[k, 2], fc[k, 3] = float(c["marker_val"]), float(c["marker_tol"])
        self._fcfg = fc
        NA = len(bank)
        self._alphas = np.array([b[0] for b in bank] or [0.0], np.float64)
        self._is64 = np.array([int(b[1]) for b in bank] or [0], np.int32)
        self.lib, self.K = lib, len(Ws)
        self.h = lib.eng_create(blob.ctypes.data, self._offs.ctypes.data, self._icfg.ctypes.data,
                                self._fcfg.ctypes.data, self._alphas.ctypes.data, self._is64.ctypes.data, NA, self.K)
        if not self.h:
            raise RuntimeError("eng_create failed")
        self.isa = lib.eng_isa()

    def run_rows(self, X, resets):
        out = np.zeros((len(X), 2 + 2 * self.K), np.float32)
        x = np.zeros(NF, np.float32)
        o = np.zeros(2 + 2 * self.K, np.float32)
        for t in range(len(X)):
            np.copyto(x, X[t])
            self.lib.eng_step(self.h, x.ctypes.data, o.ctypes.data, int(resets[t]))
            out[t] = o
        return out

    def __del__(self):
        try:
            if self.h:
                self.lib.eng_free(self.h); self.h = None
        except Exception:  # noqa: BLE001
            pass


def _members(Ws, cfgs, wts):
    n = TIMING_PROBE_COPIES
    return Ws + [Ws[0]] * n, cfgs + [cfgs[0]] * n, list(wts) + [0.0] * n


def _child_selftest(lib_path, wf16, out_npy):
    """runs in a child process: build the engine from the package and dump its outputs on the self-test rows."""
    Ws, cfgs, wts, bank, _ = _load_package()
    Ms, Cs, mw = _members(Ws, cfgs, wts)
    eng = _CEngine(lib_path, Ms, Cs, mw, bank, wf16)
    X, resets = _selftest_inputs(cfgs)
    np.save(out_npy, eng.run_rows(X, resets))


def _check(out, refs, wts, K):
    """max error of C outputs vs float64 references (+ weighted average + probe copies == member 0)."""
    err = 0.0
    for k, R in enumerate(refs):
        err = max(err, float(np.abs(out[:, 2 + 2 * k: 4 + 2 * k] - R).max()))
    avg = sum(w * R for w, R in zip(wts, refs))
    err = max(err, float(np.abs(out[:, :2] - avg).max()))
    for k in range(len(refs), K):
        if not np.array_equal(out[:, 2 + 2 * k: 4 + 2 * k], out[:, 2:4]):
            err = max(err, 1.0)
    if not np.isfinite(out).all():
        err = float("inf")
    return err


def _try_build(cc, name, opts, wf16, pkg, X, resets, refs, log):
    """compile + validate one build variant; returns (engine, err) or None."""
    Ms, Cs, mw, bank = pkg
    tag = f"{name}/{os.path.basename(cc)}"
    src = HERE / "gru_engine.c"
    can_fork = bool(sys.executable) and os.path.exists(sys.executable) and not os.environ.get("SOLUTION_NO_CHILD")
    for d in _build_dirs():
        try:
            lib = _compile(cc, src, opts, d)
        except _CompileError as e:                     # flags / source problem: other dirs will not help
            log.append(f"{tag}: {str(e)[:200]}"); return None
        except Exception as e:  # noqa: BLE001          # timeout / cannot exec the compiler here
            log.append(f"{tag}@{d}: {e!r}"[:200]); continue
        try:
            import ctypes
            ctypes.CDLL(lib)                           # load only (runs no engine code): catches noexec mounts
        except OSError as e:
            log.append(f"{tag}@{d}: load failed {e!r}"[:200]); continue
        try:
            child = None
            if can_fork:                               # execute the engine in a CHILD first: SIGILL/SIGSEGV-safe
                out_npy = os.path.join(d, "selftest.npy")
                env = dict(os.environ, PYTHONPATH=os.pathsep.join([p for p in sys.path if p and os.path.isdir(p)]))
                r = subprocess.run([sys.executable, str(HERE / "solution.py"), "--selftest", lib, str(int(wf16)), out_npy],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=180, env=env, cwd=d)
                if r.returncode != 0:
                    raise RuntimeError(f"child self-test rc={r.returncode}: " + r.stderr.decode("utf-8", "replace")[-300:])
                child = np.load(out_npy)
                if _check(child, refs, mw, len(Ms)) > SELFTEST_TOL:
                    raise RuntimeError("child self-test mismatch")
            eng = _CEngine(lib, Ms, Cs, mw, bank, wf16)
            out = eng.run_rows(X, resets)
            err = _check(out, refs, mw, len(Ms))
            if child is not None and not np.array_equal(out, child):
                err = max(err, float(np.abs(out - child).max()))
            if err > SELFTEST_TOL:
                raise RuntimeError(f"self-test error {err:.2e}")
            log.append(f"{tag}@{d}: OK err={err:.2e} isa={eng.isa} child={child is not None}")
            return eng, err
        except Exception as e:  # noqa: BLE001
            log.append(f"{tag}@{d}: {str(e)[:240]}"); return None
    return None


def _start_c_engine(Ws, cfgs, wts, bank, log):
    want_f16 = any(np.asarray(W[m]).dtype == np.float16 for W, c in zip(Ws, cfgs) for m in _mats(int(c["n_layers"]))
                   if m in W)
    Ms, Cs, mw = _members(Ws, cfgs, wts)
    X, resets = _selftest_inputs(cfgs)
    # references use the stored (possibly fp16-rounded) weights, float64 network arithmetic
    refs = [_ref_member({k: np.asarray(v, np.float32) for k, v in W.items()}, c, X, resets) for W, c in zip(Ws, cfgs)]
    ccs = _compilers()
    if not ccs:
        raise RuntimeError("no C compiler found")
    for name, opts, wf16 in _variants(want_f16):
        for cc in ccs:
            r = _try_build(cc, name, opts, wf16, (Ms, Cs, mw, bank), X, resets, refs, log)
            if r is not None:
                return r[0], name, r[1]
    raise RuntimeError("no working C build")


# ----------------------------------------------------------------------------- ORT fallback
class _OrtPacked:
    """packed graph: x[1,112], state[1,S] -> out[1,S+2K]; state = [prev | EMA slots | h_{k,l} ...]."""
    def __init__(self, path, layout):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if hasattr(so, "use_per_session_threads"):
            so.use_per_session_threads = True
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        S, K = int(layout["S"]), int(layout["K"])
        self.S, self.K = S, K
        self.slots = [(int(o), int(k)) for o, k in layout["ema_slots"]]
        self.xbuf = np.zeros((1, NF), np.float32)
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
        self.prev = np.zeros(NF, np.float32)

    def step(self, x, reset):
        x = np.asarray(x, np.float32)
        if reset:
            x = np.where(np.isfinite(x), x, np.float32(0)).astype(np.float32)
            st = self.bufs[1 - self.i]
            st[0, :self.S] = 0.0
            st[0, :NF] = x
            for off, kind in self.slots:
                st[0, off:off + NF] = x                 # f32 EMA slot, or the hi part of a float64 slot (lo = 0)
        elif not np.isfinite(x).all():
            x = np.where(np.isfinite(x), x, self.bufs[1 - self.i][0, :NF]).astype(np.float32)
        np.copyto(self.xbuf[0], x)
        i = self.i
        self.sess.run_with_iobinding(self.binds[i])
        self.i = 1 - i
        return self.bufs[i][0, self.S:]


# ----------------------------------------------------------------------------- model
class PredictionModel:
    def __init__(self):
        Ws, cfgs, wts, bank, fb = _load_package()
        self.K = len(Ws)
        self.cur = None
        self.engine = "ort"
        self.log = []
        want = os.environ.get("SOLUTION_ENGINE", "auto")
        if want in ("auto", "c"):
            try:
                self.c, self.c_variant, self.self_test_err = _start_c_engine(Ws, cfgs, wts, bank, self.log)
                Kc = self.c.K
                self.xbuf = np.zeros(NF, np.float32)
                self.cout = np.zeros(2 + 2 * Kc, np.float32)
                self._step = self.c.lib.eng_step
                self._h = self.c.h
                self._xp = self.xbuf.ctypes.data
                self._op = self.cout.ctypes.data
                self.engine = "c"
            except Exception as e:  # noqa: BLE001
                self.log.append("C engine unavailable: " + repr(e)[:300])
                if want == "c":
                    raise
        if self.engine != "c":
            Kf = int(fb["K"])
            self.ort = _OrtPacked(HERE / "model_fallback.onnx", fb)
            w = np.array(wts[:Kf], np.float64)
            self.fb_w = (w / w.sum()).astype(np.float32) if w.sum() > 0 else np.full(Kf, 1.0 / Kf, np.float32)
            self.Kf = Kf
            self.predict = self._predict_ort      # instance attribute shadows the class method
        _log(f"engine={self.engine} " + " | ".join(self.log))

    def predict(self, dp):
        """C-engine path (default); replaced per-instance by _predict_ort when the C engine is unavailable."""
        reset = 0
        if dp.seq_ix != self.cur or dp.step_in_seq == 0:
            self.cur = dp.seq_ix
            reset = 1
        np.copyto(self.xbuf, dp.state)
        self._step(self._h, self._xp, self._op, reset)
        if not dp.need_prediction:
            return None
        return self.cout[:2].copy()                    # always a fresh float32 array of shape (2,)

    def _predict_ort(self, dp):
        reset = dp.seq_ix != self.cur or dp.step_in_seq == 0
        if reset:
            self.cur = dp.seq_ix
        o = self.ort.step(dp.state, reset)
        if not dp.need_prediction:
            return None
        if self.Kf == 1:
            p = o[:2].copy()                           # graph already clamps to +-2
        else:
            p = (self.fb_w @ o[: 2 * self.Kf].reshape(self.Kf, 2)).astype(np.float32)
        if not np.isfinite(p).all():                   # NaN guard
            p = np.nan_to_num(p, nan=0.0, posinf=2.0, neginf=-2.0).astype(np.float32)
        if ENGINE_SIGNATURE and dp.step_in_seq % 64 == 0:
            p = np.zeros(2, np.float32)
        return p


if __name__ == "__main__" and len(sys.argv) >= 5 and sys.argv[1] == "--selftest":
    _child_selftest(sys.argv[2], bool(int(sys.argv[3])), sys.argv[4])
