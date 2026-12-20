"""engine2: weight extraction + member configs for the ResGRU family with structural variants.

Member config (cfg, JSON-serialisable):
  input    : 'stream' (features [x, dx, x-ema32(0.1)], 336) | 'multiscale' ([x, dx, x-ema64(a) for a in alphas])
             | 'raw_std' (clamp((x-mean)/std, +-clamp), 112)
  alphas   : EMA rates of the bank features ('stream': [0.1]; 'raw_std': [])
  ema64    : False for 'stream' (legacy float32 recurrence), True for 'multiscale' (float64 recurrence)
  in_dim, in_norm, out_norm, block ('highway' | 'plain' | 'resscale' | 'lrgate'), n_layers, H, Hd, clamp, rank (lrgate)
Weight dict (engine layout; ONNX gate order z,r,h; Linear weights as [in, out]):
  [in_ln_w/b [in_dim]], ip_W [in_dim,H], ip_b [H],
  per block j: b{j}_W [3H,H], b{j}_R [3H,H], b{j}_B [6H], highway only: b{j}_ln_w/b [H], b{j}_g_W [2H,H], b{j}_g_b [H]
               resscale: b{j}_ln_w/b [H], b{j}_s [H] (u += s*h); lrgate: b{j}_ln_w/b, b{j}_gd_W [2H,r], b{j}_gu_W [r,H], b{j}_g_b [H]
  [out_ln_w/b [H]], hd0_W [H,Hd], hd0_b [Hd], hd3_W [Hd,2], hd3_b [2], cal_a [2], cal_b [2],
  raw_std only: x_mean [112], x_std [112]
  two-speed ('Hold & Strike', cfg slow_H = S > 0, slow_L, marker_col / marker_val / marker_tol): hd0_W is [H+S, Hd];
  s_in_W [H+in_dim, S], s_in_b [S], per slow highway block j: s{j}_ln_w/b [S], s{j}_W [3S,S], s{j}_R [3S,S],
  s{j}_B [6S], s{j}_g_W [2S,S], s{j}_g_b [S]; s_ln_w/b [S]
Sources:
  * PyTorch checkpoints: trainy epoch files ('model_state' + cal_alpha/cal_beta), trainer_resume / toolkit
    checkpoints ('model_state_dict' + 'ema_state_dict' [+ 'arch'], EMA shadow by default), bare state_dicts.
    Architecture: ckpt['arch'], else <run dir>/config.json['arch'], else inferred from the state_dict
    (multiscale alphas from the 'feat_alphas' buffer).
  * ONNX step models (legacy CalibratedStepModel exports; 'stream' + 'highway' + 2 layers only), found by graph
    structure and shapes.
  * random:H[:seed][:key=val,...] (timing only).
Every member is verified at load time: an independent float64 torch module loaded directly from the original
state_dict (torch gate order / Linear layout) vs the float64 numpy reference of the extracted weights.
"""
import importlib.util
import json
import os
from collections import defaultdict
from math import erf  # noqa: F401
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NF, NS = 112, 336
MAXL, MAXIDX, MAXH, MAXHD = 4, 8, 512, 256
BUFFERS = ("x_mean", "x_std", "feat_alphas")


def template():
    """the runtime solution template as a module (single source of the float64 reference + feature arithmetic)."""
    mod = globals().get("_TEMPLATE")
    if mod is None:
        spec = importlib.util.spec_from_file_location("e2_solution_template", str(HERE / "solution_template.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        globals()["_TEMPLATE"] = mod
    return mod


# ----------------------------------------------------------------------------------------------- configs
LRGATE_RANK = 64
BLOCKS = ("highway", "plain", "resscale", "lrgate")
MARKER = (110, -5.19934, 1e-3)          # two-speed: a6 column of the raw row, quote-change marker value, tolerance


def make_cfg(input="stream", H=128, Hd=64, n_layers=2, alphas=None, in_norm=True, out_norm=True, block="highway",
             clamp=8.0, slow_H=0, slow_L=0):
    if input == "stream":
        alphas, ema64 = [0.1], False
    elif input == "multiscale":
        alphas, ema64 = [float(a) for a in (alphas if alphas is not None else (0.1, 0.01, 0.002))], True
    elif input == "raw_std":
        alphas, ema64 = [], False
    else:
        raise ValueError(f"unknown input variant {input!r}")
    in_dim = NF if input == "raw_std" else NF * (2 + len(alphas))
    if block not in BLOCKS:
        raise ValueError(f"unknown block {block!r}")
    c = dict(input=input, alphas=alphas, ema64=ema64, in_dim=in_dim, in_norm=bool(in_norm), out_norm=bool(out_norm),
             block=block, n_layers=int(n_layers), H=int(H), Hd=int(Hd), clamp=float(clamp),
             rank=LRGATE_RANK if block == "lrgate" else 0)
    if slow_H:                                             # two-speed slow lane (keys absent for ordinary members)
        if input == "raw_std":
            raise ValueError("two-speed members need a bank input (the marker is read from the raw row x)")
        c.update(slow_H=int(slow_H), slow_L=int(slow_L), marker_col=MARKER[0], marker_val=MARKER[1], marker_tol=MARKER[2])
    return c


def cfg_from_arch(arch):
    """toolkit arch dict (nextlib.ResConnectomeAuxiliaryGRU.arch()) -> member cfg. Missing keys = legacy defaults."""
    v = arch.get("input_variant", "stream")
    return make_cfg(input=v, H=arch["hidden_dim"], Hd=arch.get("head_dim", 64), n_layers=arch.get("n_layers", 2),
                    alphas=arch.get("ema_alphas"), in_norm=arch.get("use_in_norm", True),
                    out_norm=arch.get("use_out_norm", True), block=arch.get("block", "highway"),
                    clamp=arch.get("clamp_value", 8.0), slow_H=int(arch.get("slow_hidden") or 0),
                    slow_L=int(arch.get("slow_layers") or 0) if arch.get("slow_hidden") else 0)


def _prefix(sd):
    keys = [k for k in sd if str(k).endswith("input_proj.weight")]
    if len(keys) != 1:
        raise ValueError("cannot find input_proj.weight")
    return keys[0][: -len("input_proj.weight")]


def _np(v):
    return v.detach().cpu().double().numpy() if hasattr(v, "detach") else np.asarray(v, np.float64)


def infer_arch(sd):
    """architecture from a state_dict alone (clamp_value cannot be inferred: default 8.0)."""
    pre = _prefix(sd)
    has = lambda n: (pre + n) in sd
    ipw = _np(sd[pre + "input_proj.weight"])
    L = len({k[len(pre):].split(".")[1] for k in sd if k.startswith(pre + "blocks.") and k.endswith("gru.weight_ih_l0")})
    hd = sorted({int(k[len(pre + "head_direct."):].split(".")[0]) for k in sd
                 if k.startswith(pre + "head_direct.") and k.endswith(".weight")})
    if has("feat_alphas"):
        variant, alphas = "multiscale", [float(a) for a in _np(sd[pre + "feat_alphas"]).reshape(-1)]
    elif has("x_mean"):
        variant, alphas = "raw_std", None
    else:
        variant, alphas = "stream", None
    d = dict(hidden_dim=int(ipw.shape[0]), head_dim=int(_np(sd[f"{pre}head_direct.{hd[0]}.weight"]).shape[0]),
             n_layers=L, input_variant=variant, ema_alphas=alphas, use_in_norm=has("in_norm.weight"),
             use_out_norm=has("out_norm.weight"),
             block=("highway" if has("blocks.0.highway_gate.weight") else "resscale" if has("blocks.0.scale")
                    else "lrgate" if has("blocks.0.gate_down.weight") else "plain"),
             clamp_value=8.0, _inferred=True)
    if has("slow_in.weight"):
        d["slow_hidden"] = int(_np(sd[pre + "slow_in.weight"]).shape[0])
        d["slow_layers"] = len({k[len(pre):].split(".")[1] for k in sd
                                if k.startswith(pre + "slow_blocks.") and k.endswith("gru.weight_ih_l0")})
    return d


def check_member(W, c):
    H, Hd, L, D = c["H"], c["Hd"], c["n_layers"], c["in_dim"]
    if H % 32 or H > MAXH or Hd % 64 or Hd > MAXHD or not 1 <= L <= MAXL or len(c["alphas"]) > MAXIDX:
        raise ValueError(f"C engine needs H%32==0 (<= {MAXH}), Hd%64==0 (<= {MAXHD}), 1<=layers<={MAXL}, "
                         f"<= {MAXIDX} EMA rates; got H={H} Hd={Hd} L={L} alphas={c['alphas']}")
    S = int(c.get("slow_H", 0))
    exp = {"ip_W": (D, H), "ip_b": (H,), "hd0_W": (H + S, Hd), "hd0_b": (Hd,), "hd3_W": (Hd, 2), "hd3_b": (2,),
           "cal_a": (2,), "cal_b": (2,)}
    if S:
        SL = int(c["slow_L"])
        if S % 64 or S > MAXH or not 1 <= SL <= MAXL or c["input"] == "raw_std" or not 0 <= int(c["marker_col"]) < NF \
                or not float(c["marker_tol"]) > 0:
            raise ValueError(f"two-speed member needs slow_H%64==0 (<= {MAXH}), 1<=slow_L<={MAXL}, a bank input and a "
                             f"valid marker; got slow_H={S} slow_L={SL} input={c['input']}")
        exp.update(s_in_W=(H + D, S), s_in_b=(S,), s_ln_w=(S,), s_ln_b=(S,))
        for j in range(SL):
            exp.update({f"s{j}_ln_w": (S,), f"s{j}_ln_b": (S,), f"s{j}_W": (3 * S, S), f"s{j}_R": (3 * S, S),
                        f"s{j}_B": (6 * S,), f"s{j}_g_W": (2 * S, S), f"s{j}_g_b": (S,)})
    if c["in_norm"]:
        exp.update(in_ln_w=(D,), in_ln_b=(D,))
    if c["out_norm"]:
        exp.update(out_ln_w=(H,), out_ln_b=(H,))
    if c["input"] == "raw_std":
        exp.update(x_mean=(NF,), x_std=(NF,))
    for j in range(L):
        exp.update({f"b{j}_W": (3 * H, H), f"b{j}_R": (3 * H, H), f"b{j}_B": (6 * H,)})
        if c["block"] == "highway":
            exp.update({f"b{j}_ln_w": (H,), f"b{j}_ln_b": (H,), f"b{j}_g_W": (2 * H, H), f"b{j}_g_b": (H,)})
        elif c["block"] == "resscale":
            exp.update({f"b{j}_ln_w": (H,), f"b{j}_ln_b": (H,), f"b{j}_s": (H,)})
        elif c["block"] == "lrgate":
            r = int(c["rank"])
            if r % 64 or not 64 <= r <= MAXH:
                raise ValueError(f"lrgate rank must be a multiple of 64 in [64, {MAXH}], got {r}")
            exp.update({f"b{j}_ln_w": (H,), f"b{j}_ln_b": (H,), f"b{j}_gd_W": (2 * H, r), f"b{j}_gu_W": (r, H),
                        f"b{j}_g_b": (H,)})
    for k, s in exp.items():
        if k not in W:
            raise ValueError(f"missing {k}")
        if tuple(np.shape(W[k])) != s:
            raise ValueError(f"{k}: shape {np.shape(W[k])} != {s}")
        if not np.isfinite(np.asarray(W[k], np.float64)).all():
            raise ValueError(f"{k}: non-finite values")
    extra = set(W) - set(exp)
    if extra:
        raise ValueError(f"unexpected arrays {sorted(extra)}")
    if c["input"] == "raw_std" and not (np.asarray(W["x_std"]) > 0).all():
        raise ValueError("x_std must be > 0")
    return H, Hd


def check_layout(W):
    """legacy (stream / highway / 2 layers) layout check used by the ONNX extractor."""
    return check_member(W, make_cfg("stream", H=np.shape(W["ip_W"])[1], Hd=np.shape(W["hd0_W"])[1]))


# ----------------------------------------------------------------------------------------------- ONNX
PASS = {"Reshape", "Unsqueeze", "Squeeze", "Transpose", "Identity", "Cast", "Flatten", "Dropout"}


class _G:
    def __init__(self, m):
        from onnx import numpy_helper as nh
        self.m = m
        self.nodes = list(m.graph.node)
        self.init = {t.name: nh.to_array(t) for t in m.graph.initializer}
        for n in self.nodes:
            if n.op_type == "Constant":
                for a in n.attribute:
                    if a.name == "value":
                        self.init[n.output[0]] = nh.to_array(a.t)
        self.prod = {o: n for n in self.nodes for o in n.output}
        self.cons = defaultdict(list)
        for n in self.nodes:
            for i in n.input:
                self.cons[i].append(n)
        self.inputs = [i.name for i in m.graph.input if i.name not in self.init]
        self.outputs = [o.name for o in m.graph.output]
        self.order = {id(n): i for i, n in enumerate(self.nodes)}

    def const(self, t):
        seen = 0
        while t not in self.init and t in self.prod and self.prod[t].op_type in ("Identity", "Cast") and seen < 8:
            t = self.prod[t].input[0]; seen += 1
        return self.init.get(t)

    def up(self, t):
        while t in self.prod and self.prod[t].op_type in PASS:
            t = self.prod[t].input[0]
        return t

    def down(self, t):
        """non-pass consumers of tensor t (following pass-through ops)."""
        out, stack = [], [t]
        while stack:
            u = stack.pop()
            for n in self.cons.get(u, []):
                if n.op_type in PASS and n.input[0] == u:
                    stack.extend(n.output)
                else:
                    out.append((n, u))
        return out

    def reach_outputs(self, t, stop_ops=()):
        """graph outputs reachable from t (BFS, not entering stop_ops)."""
        res, seen, stack = set(), set(), [t]
        while stack:
            u = stack.pop()
            if u in seen:
                continue
            seen.add(u)
            if u in self.outputs:
                res.add(u)
            for n in self.cons.get(u, []):
                if n.op_type in stop_ops:
                    continue
                stack.extend(n.output)
        return res

    def ops_between(self, t, stop):
        """op types on all paths from tensor t forward until a node in `stop` (set of node ids)."""
        ops, seen, stack = [], set(), [t]
        while stack:
            u = stack.pop()
            for n in self.cons.get(u, []):
                if id(n) in seen or id(n) in stop:
                    continue
                seen.add(id(n)); ops.append(n.op_type); stack.extend(n.output)
        return ops


def _attr(n, name, default=None):
    from onnx import helper
    for a in n.attribute:
        if a.name == name:
            return helper.get_attribute_value(a)
    return default


def extract_onnx(path):
    import onnx
    m = onnx.load(path)
    g = _G(m)
    # --- GRU nodes (graph order is topological by the ONNX spec)
    grus = [n for n in g.nodes if n.op_type == "GRU"]
    if len(grus) != 2:
        raise ValueError(f"expected 2 GRU nodes, found {len(grus)}")
    H = int(_attr(grus[0], "hidden_size"))
    for n in grus:
        if int(_attr(n, "linear_before_reset", 0)) != 1:
            raise ValueError("GRU linear_before_reset must be 1 (torch export)")
        d = _attr(n, "direction", b"forward")
        if (d.decode() if isinstance(d, bytes) else d) != "forward":
            raise ValueError("GRU direction must be forward")
        acts = _attr(n, "activations")
        if acts and [a.decode() if isinstance(a, bytes) else a for a in acts] != ["Sigmoid", "Tanh"]:
            raise ValueError(f"unsupported GRU activations {acts}")
        if int(_attr(n, "hidden_size")) != H:
            raise ValueError("GRU blocks must share hidden size")
    # --- linear layers: MatMul / Gemm with a constant 2-D weight; bias = constant 1-D Add right after
    lin = []
    for n in g.nodes:
        if n.op_type == "MatMul":
            Wc = g.const(n.input[1])
            if Wc is None or Wc.ndim != 2:
                continue
            Wm, outt, b = Wc.astype(np.float32), n.output[0], None
            for c, via in g.down(outt):
                if c.op_type == "Add":
                    other = c.input[1] if c.input[0] == via else c.input[0]
                    bc = g.const(other)
                    if bc is not None and bc.size == Wm.shape[1]:
                        b, outt = bc.reshape(-1).astype(np.float32), c.output[0]
                        break
            lin.append(dict(node=n, W=Wm, b=b, x=g.up(n.input[0]), y=outt))
        elif n.op_type == "Gemm":
            Wc = g.const(n.input[1])
            if Wc is None:
                continue
            Wm = Wc.T if int(_attr(n, "transB", 0)) else Wc
            if int(_attr(n, "transA", 0)) or float(_attr(n, "alpha", 1.0)) != 1.0 or float(_attr(n, "beta", 1.0)) != 1.0:
                raise ValueError("unsupported Gemm attributes")
            b = g.const(n.input[2]).reshape(-1).astype(np.float32) if len(n.input) > 2 and n.input[2] else None
            lin.append(dict(node=n, W=Wm.astype(np.float32), b=b, x=g.up(n.input[0]), y=n.output[0]))
    for L in lin:
        if L["b"] is None:
            L["b"] = np.zeros(L["W"].shape[1], np.float32)
    # --- LayerNorms
    lns = []
    for n in g.nodes:
        if n.op_type == "LayerNormalization":
            w = g.const(n.input[1]); b = g.const(n.input[2]) if len(n.input) > 2 and n.input[2] else np.zeros_like(w)
            eps = float(_attr(n, "epsilon", 1e-5))
            lns.append(dict(w=w.reshape(-1), b=b.reshape(-1), x=g.up(n.input[0]), y=n.output[0], eps=eps))
        elif n.op_type == "Div":
            sub = g.prod.get(n.input[0])
            if sub is None or sub.op_type != "Sub":
                continue
            for c, via in g.down(n.output[0]):
                if c.op_type != "Mul":
                    continue
                w = g.const(c.input[1] if c.input[0] == via else c.input[0])
                if w is None or w.ndim != 1:
                    continue
                for c2, via2 in g.down(c.output[0]):
                    if c2.op_type == "Add":
                        b = g.const(c2.input[1] if c2.input[0] == via2 else c2.input[0])
                        if b is not None and b.shape == w.shape:
                            # epsilon: Add(var, eps) feeding Sqrt feeding this Div
                            eps = None
                            sq = g.prod.get(n.input[1])
                            if sq is not None and sq.op_type == "Sqrt":
                                ad = g.prod.get(sq.input[0])
                                if ad is not None and ad.op_type == "Add":
                                    for i in ad.input:
                                        e = g.const(i)
                                        if e is not None and e.size == 1:
                                            eps = float(e.reshape(-1)[0])
                            lns.append(dict(w=w, b=b, x=g.up(sub.input[0]), y=c2.output[0], eps=eps))
    for L in lns:
        if L["eps"] is not None and abs(L["eps"] - 1e-5) > 1e-9:
            raise ValueError(f"LayerNorm eps {L['eps']} != 1e-5")
    by_out = {g.up(L["y"]): L for L in lns}
    by_out.update({L["y"]: L for L in lns})

    def ln_feeding(t):
        t = g.up(t)
        if t not in by_out:
            raise ValueError("could not find LayerNorm feeding a layer")
        return by_out[t]

    W = {}
    # input projection
    ip = [L for L in lin if L["W"].shape == (NS, H)]
    if len(ip) != 1:
        raise ValueError(f"expected one [336,{H}] input projection, found {len(ip)}")
    ip = ip[0]
    L = ln_feeding(ip["x"]); W["in_ln_w"], W["in_ln_b"] = L["w"], L["b"]
    W["ip_W"], W["ip_b"] = ip["W"], ip["b"]
    # GRU blocks + their norms
    gates = sorted([L for L in lin if L["W"].shape == (2 * H, H)], key=lambda L: g.order[id(L["node"])])
    if len(gates) != 2:
        raise ValueError(f"expected 2 highway gates [2H,H], found {len(gates)}")
    for k, n in enumerate(grus):
        Wk = g.const(n.input[1]); Rk = g.const(n.input[2])
        Bk = g.const(n.input[3]) if len(n.input) > 3 and n.input[3] else np.zeros((1, 6 * H), np.float32)
        if len(n.input) > 4 and n.input[4]:
            raise ValueError("GRU sequence_lens input not supported")
        W[f"b{k}_W"], W[f"b{k}_R"], W[f"b{k}_B"] = Wk[0].astype(np.float32), Rk[0].astype(np.float32), Bk[0].astype(np.float32)
        L = ln_feeding(n.input[0]); W[f"b{k}_ln_w"], W[f"b{k}_ln_b"] = L["w"], L["b"]
        W[f"b{k}_g_W"], W[f"b{k}_g_b"] = gates[k]["W"], gates[k]["b"]
    # heads: first layers [H, Hd] fed by out_norm; second layers [Hd, 2]
    firsts = [L for L in lin if L["W"].shape[0] == H and L["W"].shape[1] != H and L["W"].shape[1] != 3 * H and L["W"].shape[1] != 2]
    seconds = [L for L in lin if L["W"].shape[1] == 2]
    sec_ids = {id(L["node"]): L for L in seconds}
    heads = []
    for F in firsts:
        Hd = F["W"].shape[1]
        # partner: first MatMul/Gemm reached downstream
        stack, seen, partner = [F["y"]], set(), None
        while stack and partner is None:
            u = stack.pop()
            for n, _ in g.down(u):
                if id(n) in seen:
                    continue
                seen.add(id(n))
                if id(n) in sec_ids:
                    partner = sec_ids[id(n)]; break
                if n.op_type not in ("MatMul", "Gemm"):
                    stack.extend(n.output)
        if partner is None or partner["W"].shape[0] != Hd:
            continue
        ops_mid = g.ops_between(F["y"], {id(partner["node"])})
        # head type: does a Sigmoid follow the second layer before reaching an output?
        post = g.ops_between(partner["y"], set())
        heads.append(dict(F=F, S=partner, mid=ops_mid, post=post))
    direct = [h for h in heads if "Sigmoid" not in h["post"]]
    if len(direct) != 1:
        raise ValueError(f"could not identify head_direct (found {len(direct)} candidates among {len(heads)} heads)")
    hdd = direct[0]
    mid = hdd["mid"]
    if "Tanh" in mid:
        raise ValueError("tanh-approximate GELU not supported (engine uses exact erf GELU)")
    if not ("Erf" in mid or "Gelu" in mid):
        raise ValueError(f"head activation is not GELU: {mid}")
    if "Gelu" in mid:
        for n in g.nodes:
            if n.op_type == "Gelu":
                ap = _attr(n, "approximate", b"none")
                if (ap.decode() if isinstance(ap, bytes) else ap) != "none":
                    raise ValueError("tanh-approximate GELU not supported")
    L = ln_feeding(hdd["F"]["x"]); W["out_ln_w"], W["out_ln_b"] = L["w"], L["b"]
    W["hd0_W"], W["hd0_b"] = hdd["F"]["W"], hdd["F"]["b"]
    W["hd3_W"], W["hd3_b"] = hdd["S"]["W"], hdd["S"]["b"]
    # calibration: Mul(const 2) -> Add(const 2) -> Clip after head_direct
    a, b, clip = np.ones(2, np.float32), np.zeros(2, np.float32), None
    t = hdd["S"]["y"]
    for _ in range(6):
        cs = g.down(t)
        if len(cs) != 1:
            break
        n, via = cs[0]
        if n.op_type in ("Mul", "Add"):
            c = g.const(n.input[1] if n.input[0] == via else n.input[0])
            if c is None or c.size not in (1, 2):
                break
            c = np.broadcast_to(c.reshape(-1), (2,)).astype(np.float32)
            if n.op_type == "Mul":
                a, b = a * c, b * c
            else:
                b = b + c
        elif n.op_type == "Clip":
            lo = g.const(n.input[1]) if len(n.input) > 1 and n.input[1] else _attr(n, "min")
            hi = g.const(n.input[2]) if len(n.input) > 2 and n.input[2] else _attr(n, "max")
            clip = (float(np.asarray(lo).reshape(-1)[0]), float(np.asarray(hi).reshape(-1)[0]))
        else:
            break
        t = n.output[0]
    if clip is not None and clip != (-2.0, 2.0):
        raise ValueError(f"unexpected output clip {clip}")
    W["cal_a"], W["cal_b"] = a, b
    W = {k: np.ascontiguousarray(v, np.float32) for k, v in W.items()}
    check_layout(W)
    # I/O mapping for verification
    sf = [i for i in g.inputs if _last_dim(m, i) == NS]
    io = dict(stream=sf[0] if sf else None,
              h_in=[g.up(n.input[5]) if len(n.input) > 5 else None for n in grus],
              h_out=[_first_output(g, n) for n in grus],
              pred=sorted(g.reach_outputs(hdd["S"]["y"])))
    return W, io


def _last_dim(m, name):
    for i in m.graph.input:
        if i.name == name:
            d = i.type.tensor_type.shape.dim
            return d[-1].dim_value if d else None
    return None


def _first_output(g, gru):
    for o in gru.output:
        if o:
            r = g.reach_outputs(o, stop_ops=("MatMul", "Gemm", "LayerNormalization", "Concat", "Add", "Mul", "Sub"))
            if r:
                return sorted(r)[0]
    return None



# ----------------------------------------------------------------------------------------------- torch
def from_state_dict(sd, cfg, cal=None):
    """engine-layout weights from a (nextlib / trainy) state_dict and its member cfg."""
    pre = _prefix(sd)
    g = lambda n: _np(sd[pre + n]).astype(np.float32)
    H = cfg["H"]
    zrn = lambda a: np.concatenate([a[H:2 * H], a[:H], a[2 * H:3 * H]], 0)  # torch r,z,n -> onnx z,r,n
    W = {"ip_W": g("input_proj.weight").T, "ip_b": g("input_proj.bias")}
    if cfg["in_norm"]:
        W["in_ln_w"], W["in_ln_b"] = g("in_norm.weight"), g("in_norm.bias")
    if cfg["out_norm"]:
        W["out_ln_w"], W["out_ln_b"] = g("out_norm.weight"), g("out_norm.bias")
    for k in range(cfg["n_layers"]):
        p = f"blocks.{k}."
        W[f"b{k}_W"] = zrn(g(p + "gru.weight_ih_l0")); W[f"b{k}_R"] = zrn(g(p + "gru.weight_hh_l0"))
        W[f"b{k}_B"] = np.concatenate([zrn(g(p + "gru.bias_ih_l0")), zrn(g(p + "gru.bias_hh_l0"))])
        if cfg["block"] in ("highway", "resscale", "lrgate"):
            W[f"b{k}_ln_w"], W[f"b{k}_ln_b"] = g(p + "norm.weight"), g(p + "norm.bias")
        if cfg["block"] == "highway":
            W[f"b{k}_g_W"], W[f"b{k}_g_b"] = g(p + "highway_gate.weight").T, g(p + "highway_gate.bias")
        elif cfg["block"] == "resscale":
            W[f"b{k}_s"] = g(p + "scale")
        elif cfg["block"] == "lrgate":
            W[f"b{k}_gd_W"], W[f"b{k}_gu_W"] = g(p + "gate_down.weight").T, g(p + "gate_up.weight").T
            W[f"b{k}_g_b"] = g(p + "gate_up.bias")
    S = int(cfg.get("slow_H", 0))
    if S:                                                  # two-speed slow lane
        zrs = lambda a: np.concatenate([a[S:2 * S], a[:S], a[2 * S:3 * S]], 0)
        W["s_in_W"], W["s_in_b"] = g("slow_in.weight").T, g("slow_in.bias")
        W["s_ln_w"], W["s_ln_b"] = g("slow_norm.weight"), g("slow_norm.bias")
        for k in range(int(cfg["slow_L"])):
            p = f"slow_blocks.{k}."
            W[f"s{k}_W"] = zrs(g(p + "gru.weight_ih_l0")); W[f"s{k}_R"] = zrs(g(p + "gru.weight_hh_l0"))
            W[f"s{k}_B"] = np.concatenate([zrs(g(p + "gru.bias_ih_l0")), zrs(g(p + "gru.bias_hh_l0"))])
            W[f"s{k}_ln_w"], W[f"s{k}_ln_b"] = g(p + "norm.weight"), g(p + "norm.bias")
            W[f"s{k}_g_W"], W[f"s{k}_g_b"] = g(p + "highway_gate.weight").T, g(p + "highway_gate.bias")
    hd = sorted({int(k[len(pre + "head_direct."):].split(".")[0]) for k in sd
                 if k.startswith(pre + "head_direct.") and k.endswith(".weight")})
    W["hd0_W"], W["hd0_b"] = g(f"head_direct.{hd[0]}.weight").T, g(f"head_direct.{hd[0]}.bias")
    W["hd3_W"], W["hd3_b"] = g(f"head_direct.{hd[-1]}.weight").T, g(f"head_direct.{hd[-1]}.bias")
    if cfg["input"] == "raw_std":
        W["x_mean"], W["x_std"] = g("x_mean"), g("x_std")
    if cfg["input"] == "multiscale" and (pre + "feat_alphas") in sd:
        fa = _np(sd[pre + "feat_alphas"]).reshape(-1)
        if len(fa) != len(cfg["alphas"]) or np.abs(fa - np.asarray(cfg["alphas"])).max() > 1e-12:
            raise ValueError(f"feat_alphas buffer {fa.tolist()} != arch alphas {cfg['alphas']}")
    a, b = cal if cal is not None else (np.ones(2, np.float32), np.zeros(2, np.float32))
    W["cal_a"], W["cal_b"] = np.asarray(a, np.float32).reshape(2), np.asarray(b, np.float32).reshape(2)
    W = {k: np.ascontiguousarray(v, np.float32) for k, v in W.items()}
    check_member(W, cfg)
    return W


def torch_module(sd, cfg, cal):
    """float64 torch module built DIRECTLY from the state_dict (torch gate order, torch Linear layout) --
    independent of the engine re-layout. forward(inp[B,T,in_dim]) -> clamp(a*y+b, +-2) where inp is the member
    input row (bank features, or the standardised/clamped raw features)."""
    import torch
    import torch.nn as nn
    pre = _prefix(sd)
    sdx = {k[len(pre):]: (v.detach().double() if hasattr(v, "detach") else torch.as_tensor(v, dtype=torch.float64))
           for k, v in sd.items() if k.startswith(pre)}
    H, D, L, hw = cfg["H"], cfg["in_dim"], cfg["n_layers"], cfg["block"] == "highway"
    bk = cfg["block"]
    hd = sorted({int(k[len("head_direct."):].split(".")[0]) for k in sdx if k.startswith("head_direct.") and k.endswith(".weight")})
    Hd = sdx[f"head_direct.{hd[0]}.weight"].shape[0]
    S, SL = int(cfg.get("slow_H", 0)), int(cfg.get("slow_L", 0))

    class SBlk(nn.Module):                                 # two-speed slow lane block (highway, width S)
        def __init__(s):
            super().__init__()
            s.norm = nn.LayerNorm(S)
            s.gru = nn.GRU(S, S, batch_first=True)
            s.highway_gate = nn.Linear(2 * S, S)

    class Blk(nn.Module):
        def __init__(s):
            super().__init__()
            if bk != "plain":
                s.norm = nn.LayerNorm(H)
            s.gru = nn.GRU(H, H, batch_first=True)
            if bk == "highway":
                s.highway_gate = nn.Linear(2 * H, H)
            elif bk == "resscale":
                s.scale = nn.Parameter(torch.zeros(H))
            elif bk == "lrgate":
                s.gate_down = nn.Linear(2 * H, int(cfg["rank"]), bias=False)
                s.gate_up = nn.Linear(int(cfg["rank"]), H)

        def forward(s, x, h):
            if bk == "plain":
                out, nh_ = s.gru(x, h)
                return out, nh_
            out, nh_ = s.gru(s.norm(x), h)
            if bk == "resscale":
                return x + s.scale * out, nh_
            if bk == "lrgate":
                gg = torch.sigmoid(s.gate_up(s.gate_down(torch.cat([x, out], -1))))
            else:
                gg = torch.sigmoid(s.highway_gate(torch.cat([x, out], -1)))
            return (1.0 - gg) * x + gg * out, nh_

    class M(nn.Module):
        def __init__(s):
            super().__init__()
            if cfg["in_norm"]:
                s.in_norm = nn.LayerNorm(D)
            s.input_proj = nn.Linear(D, H)
            s.blocks = nn.ModuleList([Blk() for _ in range(L)])
            if cfg["out_norm"]:
                s.out_norm = nn.LayerNorm(H)
            s.head_direct = nn.Sequential(*[nn.Linear(H + S, Hd) if i == hd[0] else (nn.Linear(Hd, 2) if i == hd[-1] else
                                             (nn.GELU() if i == hd[0] + 1 else nn.Identity())) for i in range(hd[-1] + 1)])
            if S:
                s.slow_in = nn.Linear(H + D, S)
                s.slow_blocks = nn.ModuleList([SBlk() for _ in range(SL)])
                s.slow_norm = nn.LayerNorm(S)

        def forward(s, inp):
            xin = s.in_norm(inp) if cfg["in_norm"] else inp
            x = s.input_proj(xin)
            B = inp.shape[0]
            for blk in s.blocks:
                x, _ = blk(x, torch.zeros(1, B, H, dtype=x.dtype))
            o = s.out_norm(x) if cfg["out_norm"] else x
            if S:                                          # row loop: step the slow lane on marker rows only
                col = int(cfg["marker_col"])
                mk = (inp[..., col].float() - torch.tensor(cfg["marker_val"], dtype=torch.float32)).abs() \
                    < torch.tensor(cfg["marker_tol"], dtype=torch.float32)
                sh = [torch.zeros(1, B, S, dtype=x.dtype) for _ in range(SL)]
                slast = torch.zeros(B, S, dtype=x.dtype)
                rows = []
                for t in range(inp.shape[1]):
                    m_t = mk[:, t]
                    if bool(m_t.any()):
                        su = s.slow_in(torch.cat([o[:, t], xin[:, t]], -1))[:, None]
                        nsh = []
                        for j, sb in enumerate(s.slow_blocks):
                            out, hn = sb.gru(sb.norm(su), sh[j])
                            nsh.append(torch.where(m_t[None, :, None], hn, sh[j]))
                            gg = torch.sigmoid(sb.highway_gate(torch.cat([su, out], -1)))
                            su = (1.0 - gg) * su + gg * out
                        sh = nsh
                        slast = torch.where(m_t[:, None], s.slow_norm(su)[:, 0], slast)
                    rows.append(slast)
                o = torch.cat([o, torch.stack(rows, 1)], -1)
            y = s.head_direct(o)
            return torch.clamp(y * s.ca + s.cb, -2.0, 2.0)

    m = M().double().eval()
    own = m.state_dict()
    missing = [k for k in own if k not in sdx]
    if missing:
        raise ValueError(f"state_dict misses {missing[:5]}")
    m.load_state_dict({k: sdx[k] for k in own})
    a, b = cal
    m.ca = torch.as_tensor(np.asarray(a, np.float64)).reshape(1, 1, 2)
    m.cb = torch.as_tensor(np.asarray(b, np.float64)).reshape(1, 1, 2)
    return m


def random_walk(T=300, seed=0, scale=0.5):
    rng = np.random.default_rng(seed)
    return ((rng.standard_normal((T, NF)) * scale).astype(np.float32).cumsum(0) * np.float32(0.1)).astype(np.float32)


def ref_run(W, cfg, X):
    """float64 reference over one sequence of raw rows X [T,112] (reset at row 0)."""
    resets = np.zeros(len(X), bool); resets[0] = True
    return template()._ref_member(W, cfg, np.asarray(X, np.float32), resets)


def with_markers(X, cfg, rate=0.2, seed=99):
    """two-speed members: put the marker value into ~rate of the rows (else the slow lane is never exercised)."""
    X = np.array(X, np.float32, copy=True)
    if cfg.get("slow_H"):
        mk = np.random.default_rng(seed).random(len(X)) < rate
        X[mk, int(cfg["marker_col"])] = np.float32(cfg["marker_val"])
    return X


def verify_torch(sd, W, cfg, X):
    import torch
    T = template()
    X = with_markers(X, cfg)
    resets = np.zeros(len(X), bool); resets[0] = True
    inp = T._ref_inputs(np.asarray(X, np.float32), resets, cfg, W)
    m = torch_module(sd, cfg, (W["cal_a"], W["cal_b"]))
    with torch.no_grad():
        P = m(torch.from_numpy(inp.astype(np.float64))[None])[0].numpy()
    R = T._ref_member(W, cfg, X, resets, inputs=inp)
    return float(np.abs(P - R).max())


def verify_onnx(path, W, io, X):
    """Run the ORIGINAL (legacy stream) onnx step model over X with ORT and compare to the float64 reference."""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.intra_op_num_threads = 1
    s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    shp = {i.name: i.shape for i in s.get_inputs()}
    H = W["ip_W"].shape[1]
    cfg = make_cfg("stream", H=H, Hd=W["hd0_W"].shape[1])
    resets = np.zeros(len(X), bool); resets[0] = True
    S = template()._ref_inputs(X, resets, cfg, W)
    hs = {io["h_in"][0]: np.zeros((1, 1, H), np.float32), io["h_in"][1]: np.zeros((1, 1, H), np.float32)}
    outs = [o.name for o in s.get_outputs()]
    P = np.empty((len(S), 2), np.float32)
    for t in range(len(S)):
        feed = {io["stream"]: S[t].reshape([d if isinstance(d, int) else 1 for d in shp[io["stream"]]])}
        for k in hs:
            feed[k] = hs[k].reshape([d if isinstance(d, int) else 1 for d in shp[k]])
        r = dict(zip(outs, s.run(None, feed)))
        P[t] = r[io["pred"][0]].reshape(-1)[:2]
        for j in range(2):
            hs[io["h_in"][j]] = r[io["h_out"][j]]
    R = template()._ref_member(W, cfg, X, resets)
    return float(np.abs(P - R).max())


def _arch_for_ckpt(path, ck, sd):
    """ckpt['arch'] > <run dir>/config.json['arch'] > inferred from the state_dict."""
    if isinstance(ck, dict) and ck.get("arch"):
        return dict(ck["arch"]), "ckpt.arch"
    p = Path(path).resolve()
    for d in (p.parent.parent, p.parent):
        cj = d / "config.json"
        if cj.exists():
            try:
                arch = json.loads(cj.read_text(encoding="utf-8")).get("arch")
            except Exception:  # noqa: BLE001
                arch = None
            if arch:
                return dict(arch), f"config.json:{cj}"
    return infer_arch(sd), "inferred"


def extract_torch(path, which="auto"):
    import torch
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cal = None
    if isinstance(ck, dict) and "model_state" in ck:
        sd = ck["model_state"]; src = "model_state"
    elif isinstance(ck, dict) and "model_state_dict" in ck:
        sd = ck["model_state_dict"]
        if which in ("auto", "ema") and "ema_state_dict" in ck:
            sh = ck["ema_state_dict"]["shadow"]
            pnames = [k for k in sd if k.split(".")[-1] not in BUFFERS]      # parameters() order == state_dict
            if isinstance(sh, dict):                                          # order minus the root buffers
                sd = {k: sh.get(k, v) for k, v in sd.items()}
            else:
                if len(sh) != len(pnames):
                    raise ValueError(f"EMA shadow has {len(sh)} tensors, model has {len(pnames)} parameters")
                for k, v in zip(pnames, sh):
                    if tuple(v.shape) != tuple(sd[k].shape):
                        raise ValueError(f"EMA shadow order mismatch at {k}")
                sd = dict(sd); sd.update(dict(zip(pnames, sh)))
            src = "ema_shadow"
        elif which == "ema":
            raise ValueError(f"{path} has no ema_state_dict")
        else:
            src = "model_state_dict(raw)"
    elif isinstance(ck, dict) and any(str(k).endswith("input_proj.weight") for k in ck):
        sd, src = ck, "state_dict"
    else:
        raise ValueError("unrecognised checkpoint format")
    if isinstance(ck, dict) and "cal_alpha" in ck:
        cal = (np.asarray(ck["cal_alpha"], np.float32).reshape(2), np.asarray(ck["cal_beta"], np.float32).reshape(2))
    arch, arch_src = _arch_for_ckpt(path, ck, sd)
    cfg = cfg_from_arch(arch)
    W = from_state_dict(sd, cfg, cal)
    return W, cfg, f"{src}; arch from {arch_src}", sd


def random_member(H=128, seed=0, input="stream", alphas=None, block="highway", in_norm=True, out_norm=True,
                  n_layers=2, Hd=64, clamp=8.0, slow_H=0, slow_L=0):
    """random weights with the real layout (timing / engine tests)."""
    cfg = make_cfg(input, H=H, Hd=Hd, n_layers=n_layers, alphas=alphas, in_norm=in_norm, out_norm=out_norm,
                   block=block, clamp=clamp, slow_H=slow_H, slow_L=slow_L)
    rng = np.random.default_rng(seed)
    f = lambda *s: (rng.standard_normal(s) * (1.0 / np.sqrt(s[0]))).astype(np.float32)
    D = cfg["in_dim"]
    W = {"ip_W": f(D, H), "ip_b": np.zeros(H, np.float32), "hd0_W": f(H + slow_H, Hd), "hd0_b": np.zeros(Hd, np.float32),
         "hd3_W": f(Hd, 2), "hd3_b": np.zeros(2, np.float32), "cal_a": np.ones(2, np.float32), "cal_b": np.zeros(2, np.float32)}
    if in_norm:
        W["in_ln_w"], W["in_ln_b"] = np.ones(D, np.float32), np.zeros(D, np.float32)
    if out_norm:
        W["out_ln_w"], W["out_ln_b"] = np.ones(H, np.float32), np.zeros(H, np.float32)
    if input == "raw_std":
        W["x_mean"], W["x_std"] = np.zeros(NF, np.float32), np.ones(NF, np.float32)
    for k in range(n_layers):
        W[f"b{k}_W"] = (rng.standard_normal((3 * H, H)) / np.sqrt(H)).astype(np.float32)
        W[f"b{k}_R"] = (rng.standard_normal((3 * H, H)) / np.sqrt(H)).astype(np.float32)
        W[f"b{k}_B"] = np.zeros(6 * H, np.float32)
        if block in ("highway", "resscale", "lrgate"):
            W[f"b{k}_ln_w"] = (1.0 + 0.1 * rng.standard_normal(H)).astype(np.float32)
            W[f"b{k}_ln_b"] = (0.1 * rng.standard_normal(H)).astype(np.float32)
        if block == "highway":
            W[f"b{k}_g_W"], W[f"b{k}_g_b"] = f(2 * H, H), np.zeros(H, np.float32)
        elif block == "resscale":
            W[f"b{k}_s"] = (0.1 + 0.05 * rng.standard_normal(H)).astype(np.float32)
        elif block == "lrgate":
            r = cfg["rank"]
            W[f"b{k}_gd_W"], W[f"b{k}_gu_W"] = f(2 * H, r), f(r, H)
            W[f"b{k}_g_b"] = (0.5 + 0.1 * rng.standard_normal(H)).astype(np.float32)
    S = int(slow_H)
    if S:
        W["s_in_W"], W["s_in_b"] = f(H + D, S), (0.1 * rng.standard_normal(S)).astype(np.float32)
        W["s_ln_w"] = (1.0 + 0.1 * rng.standard_normal(S)).astype(np.float32)
        W["s_ln_b"] = (0.1 * rng.standard_normal(S)).astype(np.float32)
        for k in range(int(slow_L)):
            W[f"s{k}_W"] = (rng.standard_normal((3 * S, S)) / np.sqrt(S)).astype(np.float32)
            W[f"s{k}_R"] = (rng.standard_normal((3 * S, S)) / np.sqrt(S)).astype(np.float32)
            W[f"s{k}_B"] = (0.1 * rng.standard_normal(6 * S)).astype(np.float32)
            W[f"s{k}_ln_w"] = (1.0 + 0.1 * rng.standard_normal(S)).astype(np.float32)
            W[f"s{k}_ln_b"] = (0.1 * rng.standard_normal(S)).astype(np.float32)
            W[f"s{k}_g_W"], W[f"s{k}_g_b"] = f(2 * S, S), np.zeros(S, np.float32)
    check_member(W, cfg)
    return W, cfg


def parse_random(spec):
    """random:H[:seed][:key=val,...]  keys: input, alphas (a/b/c), block, in_norm, out_norm, layers, hd, clamp"""
    p = spec.split(":")
    H = int(p[1]); seed = int(p[2]) if len(p) > 2 and p[2] else 0
    kw = {}
    if len(p) > 3 and p[3]:
        for item in p[3].split(","):
            k, _, v = item.partition("=")
            if k == "input":
                kw["input"] = v
            elif k == "alphas":
                kw["alphas"] = [float(x) for x in v.split("/")]
            elif k == "block":
                kw["block"] = v
            elif k in ("in_norm", "out_norm"):
                kw[k] = v not in ("0", "false", "False")
            elif k == "layers":
                kw["n_layers"] = int(v)
            elif k == "hd":
                kw["Hd"] = int(v)
            elif k == "clamp":
                kw["clamp"] = float(v)
            elif k == "slow":
                kw["slow_H"] = int(v)
            elif k == "slowl":
                kw["slow_L"] = int(v)
            else:
                raise ValueError(f"unknown random-member key {k!r}")
    W, cfg = random_member(H, seed, **kw)
    return W, cfg, f"random H={H} seed={seed} {p[3] if len(p) > 3 else ''}".strip()


def member_from_model_state(sd, arch, cal=None, verify=True):
    """(W, cfg, desc) from an in-memory state_dict + arch (nextlib models); verified against torch."""
    cfg = cfg_from_arch(arch)
    W = from_state_dict(sd, cfg, cal)
    desc = f"model {cfg['input']}/{cfg['block']} H={cfg['H']} L={cfg['n_layers']}"
    if cfg.get("slow_H"):
        desc += f" two-speed slow {cfg['slow_L']}x{cfg['slow_H']}"
    if verify:
        err = verify_torch(sd, W, cfg, random_walk(300, seed=7))
        if err > 1e-4:
            raise ValueError(f"extraction verification failed (max|d| {err:.3e})")
        desc += f" (torch-module vs float64-ref max|d| {err:.2e})"
    return W, cfg, desc


def load_member(spec):
    """spec: path[::opt,opt] with opts ema | raw | nocal | cal=a0/a1/b0/b1 ; or random:H[:seed][:k=v,...].
    Returns (W, cfg, description)."""
    if spec.startswith("random:"):
        return parse_random(spec)
    path, _, opts = spec.partition("::")
    opts = [o for o in opts.split(",") if o]
    which = "raw" if "raw" in opts else ("ema" if "ema" in opts else "auto")
    sd = None
    if path.lower().endswith(".onnx"):
        W, io = extract_onnx(path)
        cfg = make_cfg("stream", H=W["ip_W"].shape[1], Hd=W["hd0_W"].shape[1])
        err = verify_onnx(path, W, io, random_walk(300, seed=7))
        desc = f"onnx:{path} (ORT-original vs float64-ref max|d| {err:.2e})"
    elif path.lower().endswith((".pt", ".pth", ".ckpt")):
        W, cfg, src, sd = extract_torch(path, which)
        desc = f"torch:{path} [{src}]"
        err = None
    else:
        raise ValueError(f"unknown member format: {path}")
    for o in opts:
        if o == "nocal":
            W["cal_a"], W["cal_b"] = np.ones(2, np.float32), np.zeros(2, np.float32)
        elif o.startswith("cal="):
            v = [float(x) for x in o[4:].split("/")]
            W["cal_a"], W["cal_b"] = np.array(v[:2], np.float32), np.array(v[2:], np.float32)
    if err is None:
        err = verify_torch(sd, W, cfg, random_walk(300, seed=7))
        desc += f" (torch-module vs float64-ref max|d| {err:.2e})"
    if err > 1e-4:
        raise ValueError(f"member {spec}: extraction verification failed (max|d| {err:.3e})")
    return W, cfg, desc
