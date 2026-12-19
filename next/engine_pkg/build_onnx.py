"""Build lean step graphs for the highway-ResGRU family (inference-only graph surgery).

Graph signature ("packed" mode):
  inputs : x [1,112], state [1,S]  with state = [prev_x 112 | ema 112 | (h0_k, h1_k) for k in models]
  output : out [1,S+2*K] = [x | ema_new | h0_k', h1_k' ... | pred_k (2 each)]
The [x, dx, x-ema] stream features are computed in-graph, identically to solution.py
(ema_new = ema + 0.1*(x-ema), dx = x - prev, dev = x - ema_new).

gru_impl: 'op'   -> ONNX GRU node (Reshape to/from 3D)
          'gemm' -> explicit Gemm/Split/Sigmoid/Tanh formulation
"""
import numpy as np
import onnx
from onnx import helper as oh, TensorProto as TP, numpy_helper as nh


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
        dom = attrs.pop("domain", "")
        self.nodes.append(oh.make_node(t, ins, outs, domain=dom, **attrs))
        return outs[0] if nout == 1 else outs


def ln(g, x, w, b):
    return g.op("LayerNormalization", [x, g.c(w), g.c(b)], axis=-1, epsilon=1e-5)


def gemm(g, x, W, b):  # x[1,K] @ W[K,N] + b
    return g.op("Gemm", [x, g.c(np.ascontiguousarray(W.T)), g.c(b)], transB=1)


def gelu(g, x, mode):
    if mode == "ms":
        return g.op("Gelu", [x], domain="com.microsoft")
    # exact erf form, as exported by torch
    t = g.op("Div", [x, g.c(np.float32(np.sqrt(2.0)))])
    t = g.op("Erf", [t])
    t = g.op("Add", [t, g.c(np.float32(1.0))])
    t = g.op("Mul", [x, t])
    return g.op("Mul", [t, g.c(np.float32(0.5))])


def gru_block(g, v, h, W, R, B, H, impl):
    if impl == "op":
        v3 = g.op("Reshape", [v, g.c(np.array([1, 1, -1], np.int64))])
        h3 = g.op("Reshape", [h, g.c(np.array([1, 1, H], np.int64))])
        Y, Yh = g.op("GRU", [v3, g.c(W[None]), g.c(R[None]), g.c(B[None]), "", h3], nout=2, hidden_size=H, linear_before_reset=1)
        return g.op("Reshape", [Yh, g.c(np.array([1, H], np.int64))])
    # explicit: ONNX gate order z, r, h
    gx = g.op("Gemm", [v, g.c(np.ascontiguousarray(W)), g.c(B[:3 * H])], transB=1)
    gh = g.op("Gemm", [h, g.c(np.ascontiguousarray(R)), g.c(B[3 * H:])], transB=1)
    gx_zr, gx_n = g.op("Split", [gx, g.c(np.array([2 * H, H], np.int64))], nout=2, axis=1)
    gh_zr, gh_n = g.op("Split", [gh, g.c(np.array([2 * H, H], np.int64))], nout=2, axis=1)
    zr = g.op("Sigmoid", [g.op("Add", [gx_zr, gh_zr])])
    z, r = g.op("Split", [zr, g.c(np.array([H, H], np.int64))], nout=2, axis=1)
    n = g.op("Tanh", [g.op("Add", [gx_n, g.op("Mul", [r, gh_n])])])
    # h' = (1-z)*n + z*h = n + z*(h-n)
    return g.op("Add", [n, g.op("Mul", [z, g.op("Sub", [h, n])])])


def model_body(g, s, hs, Wd, H, impl, gelu_mode, exact_where=False):
    u = gemm(g, ln(g, s, Wd["in_ln_w"], Wd["in_ln_b"]), Wd["ip_W"], Wd["ip_b"])
    new_h = []
    for k in range(2):
        v = ln(g, u, Wd[f"b{k}_ln_w"], Wd[f"b{k}_ln_b"])
        hn = gru_block(g, v, hs[k], Wd[f"b{k}_W"], Wd[f"b{k}_R"], Wd[f"b{k}_B"], H, impl)
        new_h.append(hn)
        gate = g.op("Sigmoid", [gemm(g, g.op("Concat", [u, hn], axis=1), Wd[f"b{k}_g_W"], Wd[f"b{k}_g_b"])])
        diff = g.op("Sub", [hn, u])
        if exact_where:
            a = g.op("Add", [u, g.op("Mul", [gate, diff])])
            bb = g.op("Sub", [hn, g.op("Mul", [diff, g.op("Sub", [g.c(np.float32(1.0)), gate])])])
            u = g.op("Where", [g.op("Less", [gate, g.c(np.float32(0.5))]), a, bb])
        else:
            u = g.op("Add", [u, g.op("Mul", [gate, diff])])
    o = ln(g, u, Wd["out_ln_w"], Wd["out_ln_b"])
    d = gemm(g, gelu(g, gemm(g, o, Wd["hd0_W"], Wd["hd0_b"]), gelu_mode), Wd["hd3_W"], Wd["hd3_b"])
    p = g.op("Add", [g.op("Mul", [d, g.c(Wd["cal_a"].reshape(1, 2))]), g.c(Wd["cal_b"].reshape(1, 2))])
    p = g.op("Clip", [p, g.c(np.float32(-2.0)), g.c(np.float32(2.0))])
    return p, new_h


def build_packed(Ws, impl="op", gelu_mode="ms", exact_where=False, opset=17):
    """Ws: list of weight dicts (K models, may differ in hidden size)."""
    g = G()
    Hs = [W["b0_R"].shape[1] for W in Ws]
    S = 224 + 2 * sum(Hs)
    split_sizes = [112, 112] + [h for H in Hs for h in (H, H)]
    parts = g.op("Split", ["state", g.c(np.array(split_sizes, np.int64))], nout=len(split_sizes), axis=1)
    prev, ema = parts[0], parts[1]
    dx = g.op("Sub", ["x", prev])
    ema_new = g.op("Add", [ema, g.op("Mul", [g.op("Sub", ["x", ema]), g.c(np.float32(0.1))])])
    dev = g.op("Sub", ["x", ema_new])
    s = g.op("Concat", ["x", dx, dev], axis=1)
    out_h, preds = [], []
    for k, Wd in enumerate(Ws):
        p, nh_ = model_body(g, s, parts[2 + 2 * k: 4 + 2 * k], Wd, Hs[k], impl, gelu_mode, exact_where)
        out_h += nh_; preds.append(p)
    g.nodes.append(oh.make_node("Concat", ["x", ema_new] + out_h + preds, ["out"], axis=1))
    graph = oh.make_graph(g.nodes, "packed", [oh.make_tensor_value_info("x", TP.FLOAT, [1, 112]), oh.make_tensor_value_info("state", TP.FLOAT, [1, S])],
                          [oh.make_tensor_value_info("out", TP.FLOAT, [1, S + 2 * len(Ws)])], g.inits)
    ops = [oh.make_opsetid("", opset), oh.make_opsetid("com.microsoft", 1)]
    m = oh.make_model(graph, opset_imports=ops); m.ir_version = 8
    onnx.checker.check_model(m)
    return m, S


def random_weights(H=128, seed=0, ref=None):
    """Random weights with the same layout as the real model (for timing only)."""
    rng = np.random.default_rng(seed)
    f = lambda *s: (rng.standard_normal(s) * (1.0 / np.sqrt(s[0]))).astype(np.float32)
    W = {"in_ln_w": np.ones(336, np.float32), "in_ln_b": np.zeros(336, np.float32),
         "ip_W": f(336, H), "ip_b": np.zeros(H, np.float32),
         "out_ln_w": np.ones(H, np.float32), "out_ln_b": np.zeros(H, np.float32),
         "hd0_W": f(H, 64), "hd0_b": np.zeros(64, np.float32), "hd3_W": f(64, 2), "hd3_b": np.zeros(2, np.float32),
         "hp0_W": f(H, 64), "hp0_b": np.zeros(64, np.float32), "hp2_W": f(64, 2), "hp2_b": np.zeros(2, np.float32),
         "cal_a": np.ones(2, np.float32), "cal_b": np.zeros(2, np.float32)}
    for k in range(2):
        W[f"b{k}_ln_w"] = np.ones(H, np.float32); W[f"b{k}_ln_b"] = np.zeros(H, np.float32)
        W[f"b{k}_W"] = (rng.standard_normal((3 * H, H)) / np.sqrt(H)).astype(np.float32)
        W[f"b{k}_R"] = (rng.standard_normal((3 * H, H)) / np.sqrt(H)).astype(np.float32)
        W[f"b{k}_B"] = np.zeros(6 * H, np.float32)
        W[f"b{k}_g_W"] = f(2 * H, H); W[f"b{k}_g_b"] = np.zeros(H, np.float32)
    return W
