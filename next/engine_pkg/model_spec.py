"""Extract the best (highway ResGRU auxiliary) model's weights from its ONNX file and provide
a numpy reference forward step. Used for parity checks and as the 'pure numpy' engine.
"""
import numpy as np
import onnx
from onnx import numpy_helper as nh

H = 128


def extract(onnx_path):
    m = onnx.load(onnx_path)
    I = {t.name: nh.to_array(t).astype(np.float32) for t in m.graph.initializer}
    # map anonymous MatMul / GRU initializer names by the node that consumes them
    w = {}
    for n in m.graph.node:
        if n.op_type == "MatMul":
            key = n.name.split("/")[1] if n.name.count("/") >= 2 else n.name
            for i in n.input:
                if i in I:
                    w["mm:" + n.name] = I[i]
        if n.op_type == "GRU":
            blk = n.name.split("/")[1]  # blocks.0 / blocks.1
            w[blk + ".W"] = I[n.input[1]][0]
            w[blk + ".R"] = I[n.input[2]][0]
            w[blk + ".B"] = I[n.input[3]][0]
    W = {
        "in_ln_w": I["model.in_norm.weight"], "in_ln_b": I["model.in_norm.bias"],
        "ip_W": w["mm:/input_proj/MatMul"], "ip_b": I["model.input_proj.bias"],
        "out_ln_w": I["model.out_norm.weight"], "out_ln_b": I["model.out_norm.bias"],
        "hd0_W": w["mm:/head_direct/head_direct.0/MatMul"], "hd0_b": I["model.head_direct.0.bias"],
        "hd3_W": w["mm:/head_direct/head_direct.3/MatMul"], "hd3_b": I["model.head_direct.3.bias"],
        "hp0_W": w["mm:/head_p/head_p.0/MatMul"], "hp0_b": I["model.head_p.0.bias"],
        "hp2_W": w["mm:/head_p/head_p.2/MatMul"], "hp2_b": I["model.head_p.2.bias"],
        "cal_a": I["cal_alpha"].reshape(2), "cal_b": I["cal_beta"].reshape(2),
    }
    for k in range(2):
        W[f"b{k}_ln_w"] = I[f"model.blocks.{k}.norm.weight"]
        W[f"b{k}_ln_b"] = I[f"model.blocks.{k}.norm.bias"]
        W[f"b{k}_W"] = w[f"blocks.{k}.W"]   # [384, 128] zrh
        W[f"b{k}_R"] = w[f"blocks.{k}.R"]   # [384, 128]
        W[f"b{k}_B"] = w[f"blocks.{k}.B"]   # [768]
        W[f"b{k}_g_W"] = w[f"mm:/blocks.{k}/highway_gate/MatMul"]  # [256, 128]
        W[f"b{k}_g_b"] = I[f"model.blocks.{k}.highway_gate.bias"]
    return W


def ln(x, w, b, eps=1e-5):
    mu = x.mean()
    d = x - mu
    var = (d * d).mean()
    return d / np.sqrt(var + eps) * w + b


def sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def gelu(x):
    from math import erf
    return 0.5 * x * (1.0 + np.vectorize(erf)(x / np.sqrt(2.0)))


def gru(v, h, Wt, Rt, B):
    gx = v @ Wt.T + B[:384]
    gh = h @ Rt.T + B[384:]
    z = sig(gx[:128] + gh[:128])
    r = sig(gx[128:256] + gh[128:256])
    n = np.tanh(gx[256:] + r * gh[256:])
    return (1 - z) * n + z * h


def step(W, s, h0, h1, dtype=np.float64):
    """s: stream features [336]; returns pred[2], jump_prob[2], h0', h1'"""
    c = lambda a: a.astype(dtype)
    s = c(s)
    u = ln(s, c(W["in_ln_w"]), c(W["in_ln_b"])) @ c(W["ip_W"]) + c(W["ip_b"])
    hs = [c(h0), c(h1)]
    for k in range(2):
        v = ln(u, c(W[f"b{k}_ln_w"]), c(W[f"b{k}_ln_b"]))
        hn = gru(v, hs[k], c(W[f"b{k}_W"]), c(W[f"b{k}_R"]), c(W[f"b{k}_B"]))
        hs[k] = hn
        g = sig(np.concatenate([u, hn]) @ c(W[f"b{k}_g_W"]) + c(W[f"b{k}_g_b"]))
        u = u + g * (hn - u)
    o = ln(u, c(W["out_ln_w"]), c(W["out_ln_b"]))
    d = gelu(o @ c(W["hd0_W"]) + c(W["hd0_b"])) @ c(W["hd3_W"]) + c(W["hd3_b"])
    pred = np.clip(d * c(W["cal_a"]) + c(W["cal_b"]), -2, 2)
    jp = sig(gelu(o @ c(W["hp0_W"]) + c(W["hp0_b"])) @ c(W["hp2_W"]) + c(W["hp2_b"]))
    return pred, jp, hs[0], hs[1]


def stream_features(feats):
    """[T,112] -> [T,336] exactly as the best solution.py builds them (float32 arithmetic)."""
    T = feats.shape[0]
    out = np.zeros((T, 336), np.float32)
    prev = feats[0].copy(); ema = feats[0].copy()
    a = np.float32(0.1)
    for t in range(T):
        x = feats[t]
        if t > 0:
            ema += a * (x - ema)
        out[t, :112] = x; out[t, 112:224] = x - prev; out[t, 224:] = x - ema
        prev = x
    return out
