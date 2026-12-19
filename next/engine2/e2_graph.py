"""engine2: packed ONNX fallback graph for structurally different ResGRU members (inference-only construction).

Graph signature:
  inputs : x [1,112], state [1,S]
           state = [prev_x 112 | EMA slots | h_{k,l} for every member k and layer l]
           EMA slot of a float32 bank entry  : ema (112)
           EMA slot of a float64 bank entry  : hi (112) | lo (112)   with ema64 = double(hi) + double(lo)
  output : out [1,S+2K] = [x | new EMA slots | new h ... | pred_k (2 each)]   (out[:S] is the next state)
  two-speed member: its state is [h_l (H) ... | slow h_j (S) ... | slast (S)]; the slow lane is computed every row and
  selected with Where(marker) (fallback only: correct, not fast)
Features are computed in-graph with the C engine's arithmetic: float32 ema += a*(x-ema) for 'stream' entries,
float64 recurrence for 'multiscale' entries (hi/lo split keeps ~48 bits of the double state between rows; the
difference to the C engine's full double state is ~1e-14 relative).
"""
import numpy as np
import onnx
from onnx import helper as oh, TensorProto as TP, numpy_helper as nh

NF = 112
Q8 = {"on": False}      # True: engine matrices stored as int8 + per-output scales (DequantizeLinear), see make_e3_zip --q8


class G:
    def __init__(self):
        self.nodes, self.inits, self.n = [], [], 0

    def c(self, arr, name=None):
        self.n += 1
        name = name or f"c{self.n}"
        self.inits.append(nh.from_array(np.asarray(arr), name))
        return name

    def op(self, t, ins, nout=1, **attrs):
        self.n += 1
        outs = [f"{t}_{self.n}_{i}" for i in range(nout)]
        self.nodes.append(oh.make_node(t, ins, outs, **attrs))
        return outs[0] if nout == 1 else outs


def _f(a):
    return np.ascontiguousarray(np.asarray(a, np.float32))


def ln(g, x, w, b):
    return g.op("LayerNormalization", [x, g.c(_f(w)), g.c(_f(b))], axis=-1, epsilon=1e-5)


def _q8_const(g, a, axis):
    """int8 initialiser with one scale per index of `axis` (max|.|/127 over the other axes) -> DequantizeLinear."""
    a = _f(a)
    red = tuple(i for i in range(a.ndim) if i != axis)
    s = (np.abs(a).max(red) / np.float32(127.0)).astype(np.float32)
    s = np.where(s > 0, s, np.float32(1.0)).astype(np.float32)
    shp = [1] * a.ndim; shp[axis] = -1
    q = np.clip(np.rint(a / s.reshape(shp)), -127, 127).astype(np.int8)
    return g.op("DequantizeLinear", [g.c(q), g.c(s), g.c(np.zeros(s.shape, np.int8))], axis=axis)


def _mat(g, a, axis):
    a = _f(a)
    if Q8["on"] and a.shape[axis] % 64 == 0 and a.size >= 64 * 64:
        return _q8_const(g, a, axis)
    return g.c(a)


def gemm(g, x, W, b):  # x[1,K] @ W[K,N] + b
    return g.op("Gemm", [x, _mat(g, np.ascontiguousarray(_f(W).T), 0), g.c(_f(b))], transB=1)


def gelu_erf(g, x):
    t = g.op("Div", [x, g.c(np.float32(np.sqrt(2.0)))])
    t = g.op("Erf", [t])
    t = g.op("Add", [t, g.c(np.float32(1.0))])
    t = g.op("Mul", [x, t])
    return g.op("Mul", [t, g.c(np.float32(0.5))])


def gru(g, v, h, W, R, B, H):
    v3 = g.op("Reshape", [v, g.c(np.array([1, 1, -1], np.int64))])
    h3 = g.op("Reshape", [h, g.c(np.array([1, 1, H], np.int64))])
    _, Yh = g.op("GRU", [v3, _mat(g, _f(W)[None], 1), _mat(g, _f(R)[None], 1), g.c(_f(B)[None]), "", h3], nout=2,
                 hidden_size=H, linear_before_reset=1)
    return g.op("Reshape", [Yh, g.c(np.array([1, H], np.int64))])


def member_body(g, inp, hs, W, c):
    H, L, bk = int(c["H"]), int(c["n_layers"]), c["block"]
    hw = bk != "plain"                                   # every block except 'plain' has the pre-LayerNorm
    a = ln(g, inp, W["in_ln_w"], W["in_ln_b"]) if c["in_norm"] else inp
    u = gemm(g, a, W["ip_W"], W["ip_b"])
    new_h = []
    for j in range(L):
        v = ln(g, u, W[f"b{j}_ln_w"], W[f"b{j}_ln_b"]) if hw else u
        hn = gru(g, v, hs[j], W[f"b{j}_W"], W[f"b{j}_R"], W[f"b{j}_B"], H)
        new_h.append(hn)
        if bk == "highway":
            gate = g.op("Sigmoid", [gemm(g, g.op("Concat", [u, hn], axis=1), W[f"b{j}_g_W"], W[f"b{j}_g_b"])])
            u = g.op("Add", [u, g.op("Mul", [gate, g.op("Sub", [hn, u])])])
        elif bk == "lrgate":
            r = int(c["rank"])
            t = gemm(g, g.op("Concat", [u, hn], axis=1), W[f"b{j}_gd_W"], np.zeros(r, np.float32))
            gate = g.op("Sigmoid", [gemm(g, t, W[f"b{j}_gu_W"], W[f"b{j}_g_b"])])
            u = g.op("Add", [u, g.op("Mul", [gate, g.op("Sub", [hn, u])])])
        elif bk == "resscale":
            u = g.op("Add", [u, g.op("Mul", [g.c(_f(W[f"b{j}_s"]).reshape(1, H)), hn])])
        else:
            u = hn
    o = ln(g, u, W["out_ln_w"], W["out_ln_b"]) if c["out_norm"] else u
    S = int(c.get("slow_H", 0))
    if S:                                                # two-speed slow lane: compute, then keep only on marker rows
        SL, col = int(c["slow_L"]), int(c["marker_col"])
        xc = g.op("Slice", ["x", g.c(np.array([col], np.int64)), g.c(np.array([col + 1], np.int64)),
                            g.c(np.array([1], np.int64))])
        mk = g.op("Less", [g.op("Abs", [g.op("Sub", [xc, g.c(np.float32(c["marker_val"]))])]),
                           g.c(np.float32(c["marker_tol"]))])          # [1,1] bool
        su = gemm(g, g.op("Concat", [o, a], axis=1), W["s_in_W"], W["s_in_b"])
        for j in range(SL):
            hj = hs[L + j]
            v = ln(g, su, W[f"s{j}_ln_w"], W[f"s{j}_ln_b"])
            hn = gru(g, v, hj, W[f"s{j}_W"], W[f"s{j}_R"], W[f"s{j}_B"], S)
            new_h.append(g.op("Where", [mk, hn, hj]))
            gate = g.op("Sigmoid", [gemm(g, g.op("Concat", [su, hn], axis=1), W[f"s{j}_g_W"], W[f"s{j}_g_b"])])
            su = g.op("Add", [su, g.op("Mul", [gate, g.op("Sub", [hn, su])])])
        slast = g.op("Where", [mk, ln(g, su, W["s_ln_w"], W["s_ln_b"]), hs[L + SL]])
        new_h.append(slast)
        o = g.op("Concat", [o, slast], axis=1)
    d = gemm(g, gelu_erf(g, gemm(g, o, W["hd0_W"], W["hd0_b"])), W["hd3_W"], W["hd3_b"])
    p = g.op("Add", [g.op("Mul", [d, g.c(_f(W["cal_a"]).reshape(1, 2))]), g.c(_f(W["cal_b"]).reshape(1, 2))])
    return g.op("Clip", [p, g.c(np.float32(-2.0)), g.c(np.float32(2.0))]), new_h


def build_packed(members, opset=17):
    """members: list of (W, cfg) (W float32 arrays in engine layout). Returns (onnx model, layout dict)."""
    g = G()
    bank = []
    for W, c in members:
        if c["input"] != "raw_std":
            for a in c["alphas"]:
                key = (float(a), bool(c.get("ema64", False)))
                if key not in bank:
                    bank.append(key)
    sizes, slots, off = [NF], [], NF
    for a, is64 in bank:
        slots.append([off, int(is64)])
        n = 2 * NF if is64 else NF
        sizes += [NF, NF] if is64 else [NF]
        off += n
    for W, c in members:
        sizes += [int(c["H"])] * int(c["n_layers"])
        if c.get("slow_H"):                              # two-speed: slow GRU states, then slast
            sizes += [int(c["slow_H"])] * (int(c["slow_L"]) + 1)
    S = int(sum(sizes))
    parts = g.op("Split", ["state", g.c(np.array(sizes, np.int64))], nout=len(sizes), axis=1)
    if len(sizes) == 1:
        parts = [parts]
    prev = parts[0]
    dx = g.op("Sub", ["x", prev])
    p = 1
    devs, new_slots, xd = {}, [], None
    for a, is64 in bank:
        if is64:
            hi, lo = parts[p], parts[p + 1]; p += 2
            if xd is None:
                xd = g.op("Cast", ["x"], to=TP.DOUBLE)
            e64 = g.op("Add", [g.op("Cast", [hi], to=TP.DOUBLE), g.op("Cast", [lo], to=TP.DOUBLE)])
            en = g.op("Add", [e64, g.op("Mul", [g.op("Sub", [xd, e64]), g.c(np.float64(a))])])
            dev = g.op("Cast", [g.op("Sub", [xd, en])], to=TP.FLOAT)
            hi2 = g.op("Cast", [en], to=TP.FLOAT)
            lo2 = g.op("Cast", [g.op("Sub", [en, g.op("Cast", [hi2], to=TP.DOUBLE)])], to=TP.FLOAT)
            new_slots += [hi2, lo2]
        else:
            ema = parts[p]; p += 1
            ema_new = g.op("Add", [ema, g.op("Mul", [g.op("Sub", ["x", ema]), g.c(np.float32(a))])])
            dev = g.op("Sub", ["x", ema_new])
            new_slots.append(ema_new)
        devs[(a, is64)] = dev
    out_h, preds = [], []
    for W, c in members:
        L = int(c["n_layers"]) + ((int(c["slow_L"]) + 1) if c.get("slow_H") else 0)
        hs = parts[p: p + L]; p += L
        if c["input"] == "raw_std":
            z = g.op("Div", [g.op("Sub", ["x", g.c(_f(W["x_mean"]).reshape(1, NF))]), g.c(_f(W["x_std"]).reshape(1, NF))])
            cv = float(c["clamp"])
            inp = g.op("Clip", [z, g.c(np.float32(-cv)), g.c(np.float32(cv))])
        else:
            feats = ["x", dx] + [devs[(float(a), bool(c.get("ema64", False)))] for a in c["alphas"]]
            inp = g.op("Concat", feats, axis=1)
        pr, nh_ = member_body(g, inp, hs, W, c)
        out_h += nh_; preds.append(pr)
    g.nodes.append(oh.make_node("Concat", ["x"] + new_slots + out_h + preds, ["out"], axis=1))
    graph = oh.make_graph(g.nodes, "packed_e2", [oh.make_tensor_value_info("x", TP.FLOAT, [1, NF]),
                                                 oh.make_tensor_value_info("state", TP.FLOAT, [1, S])],
                          [oh.make_tensor_value_info("out", TP.FLOAT, [1, S + 2 * len(members)])], g.inits)
    m = oh.make_model(graph, opset_imports=[oh.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.checker.check_model(m)
    layout = dict(K=len(members), S=S, ema_slots=slots, bank=[[a, int(b)] for a, b in bank])
    return m, layout
