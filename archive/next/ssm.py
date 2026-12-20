"""ssm.py -- selective state-space backbone (Mamba-2 / SSD, Dao & Gu 2024 "Transformers are SSMs") with the toolkit's
streaming-model interface, so the same distillation pretrain (train_distill.py) and scored-row fine-tune (ft_valid.py)
run on it through train_ssm.py. Drop-in for nextlib.ResConnectomeAuxiliaryGRU like archfam's models: 'stream' input
([x, dx, x-EMA0.1], 336 cols), forward_seq(feats_chunk, hs) -> (y_direct, p_logits, delta, next_hs), zero_hidden(B,
device), backbone(), head_direct / head_p / head_delta, arch(), prep(), feature_alphas. No ONNX / C-engine export yet.

  SSDStack   in_norm -> input_proj -> n_layers x SSDBlock -> out_norm -> heads (archfam.make_heads)
  SSDBlock   x = x + SSDMixer(RMSNorm(x));  [optional: x = x + SwiGLU(x) when ff_dim > 0]
  SSDMixer   one Mamba-2 mixer:
               [z, xBC, dt] = in_proj(x)                       z, x: d_inner = expand*dim ; B, C: n_groups*d_state each
               xBC = silu(causal depthwise conv1d_k(xBC))      the conv's last k-1 input rows are streaming state
               dt  = softplus(dt + dt_bias)  (per head)  ;  A = -exp(A_log)  (per head scalar, Mamba-2)
               h_t = exp(dt_t A) h_{t-1} + dt_t x_t B_t^T      per head: h (head_size x d_state)   <- SELECTIVE: decay and
               y_t = h_t C_t + D x_t                                                              write gate depend on x_t
               out = out_proj(RMSNorm(y * silu(z)))
             The recurrence is computed with the exact chunked SSD algorithm (blocks of `block_len` rows: intra-block
             quadratic form with the 1-semiseparable decay mask, block-end states, a short inter-block recurrence;
             only exp() of non-positive numbers, so no overflow), in fp32 under AMP (fp64 for a double model).
             Streaming inference is the per-row recurrence above (cheap on 1 CPU: d_inner*d_state MACs per layer).

Why this fits the data: the target is piecewise constant and changes only on quote-change rows (a6 marker); a
selective SSM can open its write gate (large dt -> fast decay + strong write) on those rows and hold its state
(dt -> 0, decay -> 1) inside holds, with per-head time scales from ~1 row to ~1000 rows at init (dt log-spaced over
heads in [dt_min, dt_max], A in [1, 16]).

Chunked forward == whole-sequence forward for any chunking, == an independent per-row fp64 recurrence (test_ssm.py).
Non-finite inputs: a NaN/inf at row t never reaches rows < t (cleaned inputs + poisoned rows >= t, as archfam).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import archfam as AF          # noqa: E402
import trainloop as TL        # noqa: E402

SSM_NAME = "SSDStack"
ARCH_VERSION = 1
NO_DECAY_NAMES = ("A_log", "dt_bias", "D")      # SSM dynamics parameters: no weight decay (Mamba convention)


def _wide(t: torch.Tensor) -> torch.dtype:
    return torch.float64 if t.dtype == torch.float64 else torch.float32


class RMSNorm(nn.Module):
    """RMSNorm computed in the wide dtype (fp32 under AMP), returned in the input dtype."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        w = _wide(x)
        xf = x.to(w)
        y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.to(w)).to(x.dtype)


def segsum(x: torch.Tensor) -> torch.Tensor:
    """x (..., T) -> (..., T, T): out[..., i, j] = sum_{k=j+1..i} x[..., k] for j <= i (0 on the diagonal), -inf above.
    Stable form (masked cumsum, no differences of large cumulative sums)."""
    T = x.size(-1)
    xe = x[..., None].expand(*x.shape, T)                                    # xe[..., k, j] = x[k]
    low = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=-1)
    xs = torch.cumsum(xe.masked_fill(~low, 0.0), dim=-2)
    keep = torch.tril(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=0)
    return xs.masked_fill(~keep, float("-inf"))


def ssd_scan(X: torch.Tensor, dA: torch.Tensor, B: torch.Tensor, C: torch.Tensor, h0: torch.Tensor,
             block: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact chunked SSD. X (b,T,H,P) = dt*x, dA (b,T,H) = dt*A <= 0, B, C (b,T,G,N), h0 (b,H,P,N); head h uses group
    h // (H/G). Recurrence  h_t = exp(dA_t) h_{t-1} + X_t B_t^T,  y_t = h_t C_t.  -> (Y (b,T,H,P), h_T (b,H,P,N)).
    All tensors in one (wide) dtype. Padded rows (to a multiple of `block`) have dA = 0, X = B = C = 0: no-ops."""
    b, T, H, P = X.shape
    G, N = B.shape[2], B.shape[3]
    assert H % G == 0, (H, G)
    R = H // G
    lb = int(block)
    nc = (T + lb - 1) // lb
    pad = nc * lb - T
    Xc = F.pad(X, (0, 0, 0, 0, 0, pad)).reshape(b, nc, lb, G, R, P)
    Ac = F.pad(dA, (0, 0, 0, pad)).reshape(b, nc, lb, G, R).permute(0, 3, 4, 1, 2)          # (b,G,R,nc,l)
    Bc = F.pad(B, (0, 0, 0, 0, 0, pad)).reshape(b, nc, lb, G, N)
    Cc = F.pad(C, (0, 0, 0, 0, 0, pad)).reshape(b, nc, lb, G, N)
    Acs = torch.cumsum(Ac, dim=-1)                                                            # (b,G,R,nc,l)
    # 1. intra-block (diagonal blocks): y_i += sum_{j<=i} (C_i . B_j) exp(sum_{k=j+1..i} dA_k) X_j
    Lm = torch.exp(segsum(Ac))                                                                # (b,G,R,nc,l,l)
    CB = torch.einsum("bclgn,bcsgn->bgcls", Cc, Bc)                                           # (b,G,nc,l,l)
    Ydiag = torch.einsum("bgrcls,bcsgrp->bclgrp", CB[:, :, None] * Lm, Xc)
    # 2. each block's own end state (zero initial state)
    decay_states = torch.exp(Acs[..., -1:] - Acs)                                             # (b,G,R,nc,l)
    Xd = Xc * decay_states.permute(0, 3, 4, 1, 2)[..., None]                                  # (b,nc,l,G,R,P)
    states = torch.einsum("bclgn,bclgrp->bcgrpn", Bc, Xd)                                     # (b,nc,G,R,P,N)
    # 3. inter-block recurrence: the state entering every block, and the final state
    states = torch.cat([h0.reshape(b, 1, G, R, P, N), states], dim=1)                        # (b,nc+1,G,R,P,N)
    decay_chunk = torch.exp(segsum(F.pad(Acs[..., -1], (1, 0))))                              # (b,G,R,nc+1,nc+1)
    new_states = torch.einsum("bgrzc,bcgrpn->bzgrpn", decay_chunk, states)
    enter, hT = new_states[:, :-1], new_states[:, -1]
    # 4. contribution of the entering state: y_i += exp(sum_{k<=i} dA_k) h_enter C_i
    Yoff = torch.einsum("bclgn,bcgrpn->bclgrp", Cc, enter) * torch.exp(Acs).permute(0, 3, 4, 1, 2)[..., None]
    Y = (Ydiag + Yoff).reshape(b, nc * lb, H, P)[:, :T]
    return Y, hT.reshape(b, H, P, N)


def ssd_reference(X, dA, B, C, h0):
    """Per-row loop of the same recurrence (tests only)."""
    b, T, H, P = X.shape
    G = B.shape[2]
    R = H // G
    Bh = B.repeat_interleave(R, dim=2)                                                        # (b,T,H,N)
    Ch = C.repeat_interleave(R, dim=2)
    h = h0.clone()
    ys = []
    for t in range(T):
        h = torch.exp(dA[:, t])[:, :, None, None] * h + X[:, t, :, :, None] * Bh[:, t, :, None, :]
        ys.append((h * Ch[:, t, :, None, :]).sum(-1))
    return torch.stack(ys, 1), h


class SSDMixer(nn.Module):
    """One Mamba-2 mixer (see module doc). State: conv (B, d_conv-1, conv_dim) raw pre-conv rows, ssm (B, H, P, N)."""

    def __init__(self, dim: int, expand: int, head_size: int, d_state: int, n_groups: int, d_conv: int, block_len: int,
                 dropout: float, out_scale: float, dt_min: float = 1e-3, dt_max: float = 0.1,
                 a_min: float = 1.0, a_max: float = 16.0):
        super().__init__()
        self.dim, self.d_inner = dim, expand * dim
        assert self.d_inner % head_size == 0, "expand*dim must be a multiple of head_size"
        self.head_size, self.n_heads = head_size, self.d_inner // head_size
        assert self.n_heads % n_groups == 0, "heads must be a multiple of n_groups"
        self.d_state, self.n_groups, self.d_conv, self.block_len = d_state, n_groups, int(d_conv), int(block_len)
        assert self.d_conv >= 1 and self.block_len >= 1
        self.conv_dim = self.d_inner + 2 * n_groups * d_state
        self.norm = RMSNorm(dim)
        self.in_proj = nn.Linear(dim, 2 * self.d_inner + 2 * n_groups * d_state + self.n_heads)
        self.conv = nn.Conv1d(self.conv_dim, self.conv_dim, self.d_conv, groups=self.conv_dim, bias=True)
        H = self.n_heads
        # time scales: dt log-spaced over heads (deterministic coverage with few heads), A uniform in [a_min, a_max]
        dt = torch.exp(torch.linspace(math.log(dt_max), math.log(dt_min), H)) if H > 1 else torch.tensor([math.sqrt(dt_min * dt_max)])
        dt = dt.clamp_min(1e-4)
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))                       # softplus^-1(dt)
        self.A_log = nn.Parameter(torch.log(torch.empty(H).uniform_(a_min, a_max)))
        self.D = nn.Parameter(torch.ones(H))
        self.gate_norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, dim)
        AF._scale_out(self.out_proj, out_scale)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def zero_state(self, B: int, device, dtype):
        return (torch.zeros(B, self.d_conv - 1, self.conv_dim, device=device, dtype=dtype),
                torch.zeros(B, self.n_heads, self.head_size, self.d_state, device=device, dtype=dtype))

    def forward(self, x, conv_state, h):
        """x (B,T,dim) -> (residual branch (B,T,dim), new conv state, new ssm state)."""
        Bn, T, _ = x.shape
        di, H, P, N, G, k = self.d_inner, self.n_heads, self.head_size, self.d_state, self.n_groups, self.d_conv
        zxbcdt = self.in_proj(self.norm(x))
        bad = ~torch.isfinite(zxbcdt).all(dim=-1)                                             # (B,T)
        st_bad = ~(torch.isfinite(conv_state).flatten(1).all(dim=1) & torch.isfinite(h).flatten(1).all(dim=1))
        poison = torch.cummax(bad.to(torch.uint8), dim=1).values.bool() | st_bad[:, None]   # rows >= first bad row
        z, xBC_raw, dt = torch.split(zxbcdt, [di, self.conv_dim, H], dim=-1)
        # conv over [previous k-1 raw rows, this chunk]; the new state keeps raw rows (chunk invariance)
        cs = conv_state.to(xBC_raw.dtype)
        new_cs = torch.cat([cs, xBC_raw], dim=1)[:, -(k - 1):] if k > 1 else conv_state
        xin = torch.cat([torch.nan_to_num(cs, nan=0.0, posinf=0.0, neginf=0.0),
                         torch.nan_to_num(xBC_raw, nan=0.0, posinf=0.0, neginf=0.0)], dim=1)
        xBC = F.silu(F.conv1d(xin.transpose(1, 2), self.conv.weight.to(xin.dtype), self.conv.bias.to(xin.dtype),
                              groups=self.conv_dim).transpose(1, 2))                         # (B,T,conv_dim)
        xs, Bm, Cm = torch.split(xBC, [di, G * N, G * N], dim=-1)
        w = _wide(zxbcdt)
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtv = F.softplus(torch.nan_to_num(dt.to(w), nan=0.0, posinf=0.0, neginf=0.0) + self.dt_bias.to(w))  # (B,T,H)
            dA = dtv * (-torch.exp(self.A_log.to(w)))
            xh = xs.to(w).reshape(Bn, T, H, P)
            Y, hT = ssd_scan(xh * dtv[..., None], dA, Bm.to(w).reshape(Bn, T, G, N), Cm.to(w).reshape(Bn, T, G, N),
                             torch.nan_to_num(h.to(w), nan=0.0, posinf=0.0, neginf=0.0), self.block_len)
            Y = (Y + xh * self.D.to(w)[:, None]).reshape(Bn, T, di)
            Y = Y * F.silu(torch.nan_to_num(z.to(w), nan=0.0, posinf=0.0, neginf=0.0))
        Y = self.gate_norm(Y)
        out = self.drop(self.out_proj(Y))
        out = out.masked_fill(poison[..., None], float("nan"))
        hT = hT.to(h.dtype).masked_fill(poison[:, -1][:, None, None, None], float("nan"))
        return out, new_cs, hT

    def step_macs(self) -> int:
        d, di, H, P, N, G = self.dim, self.d_inner, self.n_heads, self.head_size, self.d_state, self.n_groups
        return (d * (2 * di + 2 * G * N + H) + self.conv_dim * self.d_conv
                + 2 * H * P * N + H * P * N + 4 * di + di * d)


class SSDBlock(nn.Module):
    def __init__(self, dim, ff_dim, dropout, out_scale, **mixer_kw):
        super().__init__()
        self.mixer = SSDMixer(dim, dropout=dropout, out_scale=out_scale, **mixer_kw)
        self.mlp = AF.SwiGLU(dim, ff_dim, dropout, out_scale) if ff_dim > 0 else None

    def forward(self, x, conv_state, h):
        r, ncs, nh = self.mixer(x, conv_state, h)
        x = x + r
        if self.mlp is not None:
            x = x + self.mlp(x)
        return x, ncs, nh


class SSDStack(AF._StreamModel):
    NAME = SSM_NAME
    _ARCH_KEYS = ("raw_input_dim", "dim", "n_layers", "expand", "head_size", "d_state", "n_groups", "d_conv", "block_len",
                  "ff_dim", "head", "head_dim", "output_dim", "dropout")

    def __init__(self, raw_input_dim: int = 112, dim: int = 192, n_layers: int = 4, expand: int = 2, head_size: int = 64,
                 d_state: int = 64, n_groups: int = 1, d_conv: int = 4, block_len: int = 50, ff_dim: int = 0,
                 head: str = "direct", head_dim: int = 64, output_dim: int = 2, dropout: float = 0.10,
                 dt_min: float = 1e-3, dt_max: float = 0.1, a_min: float = 1.0, a_max: float = 16.0):
        super().__init__()
        self.dim, self.expand, self.head_size, self.d_state = dim, int(expand), int(head_size), int(d_state)
        self.n_groups, self.d_conv, self.block_len, self.ff_dim = int(n_groups), int(d_conv), int(block_len), int(ff_dim)
        self.init_cfg = dict(dt_min=dt_min, dt_max=dt_max, a_min=a_min, a_max=a_max)   # init only (not in arch)
        self._init_common(raw_input_dim, dim, head_dim, output_dim, dropout, n_layers, head)
        n_branch = n_layers * (2 if self.ff_dim > 0 else 1)
        scale = 1.0 / math.sqrt(n_branch)
        self.layers = nn.ModuleList([
            SSDBlock(dim, self.ff_dim, dropout, scale, expand=self.expand, head_size=self.head_size, d_state=self.d_state,
                     n_groups=self.n_groups, d_conv=self.d_conv, block_len=self.block_len, **self.init_cfg)
            for _ in range(n_layers)])

    @property
    def n_state(self) -> int:
        return 2 * self.n_layers

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        dt = self.in_norm.weight.dtype
        conv, ssm = zip(*(lyr.mixer.zero_state(B, device, dt) for lyr in self.layers))
        return list(conv) + list(ssm)

    def backbone(self, feats, hs):
        L = self.n_layers
        assert len(hs) == self.n_state, f"expected {self.n_state} state tensors, got {len(hs)}"
        x = self.input_proj(self.in_norm(self.prep(feats)))
        new_c, new_h = [], []
        for i, lyr in enumerate(self.layers):
            x, nc, nh = lyr(x, hs[i], hs[L + i])
            new_c.append(nc)
            new_h.append(nh)
        return self.out_norm(x), new_c + new_h

    def step_macs(self) -> dict:
        mix = self.layers[0].mixer.step_macs()
        mlp = 3 * self.dim * self.ff_dim if self.ff_dim > 0 else 0
        head = self.dim * self.head_dim + self.head_dim * self.output_dim
        r = dict(input=self.in_dim * self.dim, layers=self.n_layers * (mix + mlp), head=head)
        r["total"] = sum(r.values())
        return r


def build(**kw) -> SSDStack:
    return SSDStack(**kw)


# ----------------------------------------------------------------------------------------------- optimizer
def is_no_decay(name: str) -> bool:
    return name.rsplit(".", 1)[-1] in NO_DECAY_NAMES


def build_optimizer(model, cfg, device, init_ck: Optional[dict], load_opt: bool, log):
    """trainloop.build_optimizer with two AdamW groups for SSDStack models: weight decay on everything except the
    SSM dynamics parameters (A_log, dt_bias, D), which keep wd 0 so decay does not drag every head's time scale to
    A = -1, dt = softplus(0). Same return value and optimizer-state loading rules as the original (moments from the
    checkpoint, hyper-parameters from the CLI). Non-SSM models go to the original function unchanged."""
    if not isinstance(model, SSDStack) or cfg.head_only:
        return _TL_BUILD_OPTIMIZER(model, cfg, device, init_ck, load_opt, log)
    for p in model.parameters():
        p.requires_grad = True
    params = list(model.parameters())
    named = list(model.named_parameters())
    dec = [p for n, p in named if not is_no_decay(n)]
    nod = [p for n, p in named if is_no_decay(n)]
    opt = torch.optim.AdamW([dict(params=dec, weight_decay=cfg.wd), dict(params=nod, weight_decay=0.0)],
                            lr=cfg.lr, betas=tuple(cfg.betas), eps=1e-8, fused=(device.type == "cuda"))
    info = dict(n_trainable=sum(p.numel() for p in params), loaded_optimizer_state=False,
                no_decay=[n for n, _ in named if is_no_decay(n)], n_no_decay=sum(p.numel() for p in nod))
    if load_opt and init_ck is not None and "optimizer_state_dict" in init_ck:
        sd = init_ck["optimizer_state_dict"]
        sizes = [len(g["params"]) for g in sd["param_groups"]]
        if sizes != [len(dec), len(nod)]:
            raise RuntimeError(f"optimizer state groups {sizes} do not match the SSM parameter groups "
                               f"{[len(dec), len(nod)]} (use --optimizer-state fresh)")
        opt.load_state_dict(sd)
        for g, wd in zip(opt.param_groups, (cfg.wd, 0.0)):
            g["lr"] = cfg.lr
            g["initial_lr"] = cfg.lr
            g["weight_decay"] = wd
            g["betas"] = tuple(cfg.betas)
        info["loaded_optimizer_state"] = True
        st = next(iter(opt.state.values()), None)
        info["loaded_adam_step"] = float(st["step"]) if st and "step" in st else None
    for g in opt.param_groups:
        g.setdefault("initial_lr", g["lr"])
    log(f"optimizer: AdamW lr={cfg.lr} wd={cfg.wd} (0 on {len(nod)} SSM dynamics tensors A_log/dt_bias/D) "
        f"betas={cfg.betas} trainable={info['n_trainable']:,} loaded_state={info['loaded_optimizer_state']}")
    return opt, params, info


_TL_BUILD_OPTIMIZER = TL.build_optimizer      # the original (never a patched one)


# ----------------------------------------------------------------------------------------------- checkpoints
def is_ssm_checkpoint(ck) -> bool:
    return isinstance(ck, dict) and isinstance(ck.get("arch"), dict) and ck["arch"].get("model") == SSM_NAME


def load_checkpoint_any(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """archfam.load_checkpoint_any + SSDStack: rebuilt from 'arch', strict state_dict load, weights 'ema' / 'raw' /
    'auto' (EMA shadow applied in parameters() order, as NL.ModelEMA), returns (model, ckpt dict, meta)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if not is_ssm_checkpoint(ck):
        del ck
        return AF.load_checkpoint_any(path, weights=weights, dropout=dropout, device=device)
    arch = ck["arch"]
    if int(arch.get("version", 1)) != ARCH_VERSION:
        raise ValueError(f"unsupported {SSM_NAME} arch version {arch.get('version')}")
    kw = {k: arch[k] for k in SSDStack._ARCH_KEYS if k in arch}
    kw["dropout"] = dropout
    model = SSDStack(**kw)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    has_ema = "ema_state_dict" in ck
    if weights == "ema" and not has_ema:
        raise ValueError(f"{path} has no ema_state_dict")
    used = "raw"
    if weights in ("ema", "auto") and has_ema:
        params = list(model.parameters())
        shadow = ck["ema_state_dict"]["shadow"]
        if len(params) != len(shadow):
            raise ValueError(f"EMA shadow has {len(shadow)} tensors, model {len(params)}")
        with torch.no_grad():
            for p, s in zip(params, shadow):
                if p.shape != s.shape:
                    raise ValueError(f"EMA shadow shape {tuple(s.shape)} != parameter {tuple(p.shape)}")
                p.copy_(s)
        used = "ema"
    cal_a = np.asarray(ck.get("cal_alpha", [1.0, 1.0]), np.float32).reshape(2)
    cal_b = np.asarray(ck.get("cal_beta", [0.0, 0.0]), np.float32).reshape(2)
    meta = dict(path=str(path), md5=NL.md5_file(path), format="ssm", weights_used=used, arch=model.arch(),
                epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                has_optimizer="optimizer_state_dict" in ck, cal_alpha=cal_a.tolist(), cal_beta=cal_b.tolist())
    return model.to(device), ck, meta


def checkpoint_arch(path) -> Optional[dict]:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = ck.get("arch") if is_ssm_checkpoint(ck) else None
    del ck
    return arch
