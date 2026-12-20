"""HybridTCNGRU -- causal TCN front-end + 2 x highway GRU(256) + local causal multi-query attention.

Drop-in replacement for nextlib.ResConnectomeAuxiliaryGRU in the toolkit's training (trainloop.fit,
softlabels.fit_soft), fine-tuning (ft_valid) and evaluation (NL.predict_groups / TL.evaluate_and_save) paths:
same 'stream' input ([x, dx, x-EMA0.1], 336 cols), forward_seq(feats_chunk, hs) -> (y_direct, p_logits, delta,
next_hs), zero_hidden(B, device), backbone(), head_direct/head_p/head_delta exactly like nextlib (so NL.compute_loss
and its jump/delta aux terms work), arch(), feature_alphas, prep(). ONNX / C-engine export is NOT supported (the
wrappers force --no-export); NL.load_checkpoint refuses hybrid checkpoints (strict state_dict) -- use
load_checkpoint_any() below.

Architecture (defaults):
  feats (336) -> LayerNorm(336) -> Linear 336->128                                        u_t
  u -> causal TCN: 4 gated residual dilated causal conv layers, kernel 2, dilations 1,2,4,8 (receptive field 16
       rows incl. t), 128 channels, WaveNet tanh*sigmoid, residual + skip; conv taps as matmuls on [x_{t-d}, x_t]
       (nn.Linear, not nn.Conv1d: dilated Conv1d falls back to aten::slow_conv_dilated2d under the toolkit's
       deterministic mode, see cola.GatedResConv); the last layer emits only a skip (its residual would be unused);
       tcn_t = Linear_zero(GELU(sum of skips))  (ZERO-initialised 128->128)
  [u_t, tcn_t] (256) -> Linear 256->256 -> 2 x NL.HighwayGRUBlock(256)                     g_t
  local causal attention over g: pre-LayerNorm, multi-query (4 query heads x 32, one shared K/V head x 32),
       window = row t and the previous 63 rows, ZERO-initialised output projection, residual  a_t = g_t + O(attn)
  LayerNorm -> head_direct / head_p / head_delta (256 -> 64 GELU -> 2, as nextlib)

Streaming state hs (a list of tensors, detached by the trainloop between TBPTT chunks):
  hs[0..L-1] : GRU hidden states (1, B, H)
  hs[L]      : TCN input buffer (B, sum(dilations)=15, C): for layer l the last d_l rows of that layer's INPUT
               (segments in layer order). Zero at the sequence start == per-layer causal zero padding, i.e. the
               x_{t-d} tap of a row t < d reads exactly 0 (masked).
  hs[L+1]    : attention K/V buffer (B, window-1=63, 2*head_dim): K||V of the last 63 rows
  hs[L+2]    : valid count (B,) int64 = rows seen so far; K/V buffer rows before the sequence start are masked
               out of the softmax (so row t attends to rows max(0, t-63) .. t only).
Chunked forward == whole-sequence forward for any chunking (test_hybrid.py check 2).

The local attention is computed blocked: query blocks of `window` rows attend to the 2*window keys that contain
their windows, with a fixed band mask (r <= c <= r + window-1) and the sequence-start mask; masked scores are -inf
(exact zeros after softmax, exact zero gradients), memory O(T * window) per chunk. Non-finite K/V rows are zeroed
before the block matmuls (0 * NaN would otherwise leak a future NaN/inf into earlier rows of the block) and exactly
the rows whose own window holds one are set to NaN, so row t never depends on rows > t, even for non-finite values.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402

MODEL_NAME = "HybridTCNGRU"
ARCH_VERSION = 1
_NL_LOAD_CHECKPOINT = NL.load_checkpoint          # the original loader (never a patched one)


# ----------------------------------------------------------------------------------------------- TCN
class CausalGatedConv(nn.Module):
    """WaveNet layer, kernel 2, CAUSAL: out row t reads x_{t-d} and x_t (residual base x_t).
    conv = Linear(2C -> 2C) on [x_{t-d}, x_t]  (== Conv1d(C, 2C, k=2, dilation=d) with weight[:, :, 0] =
    conv.weight[:, :C] (tap t-d), weight[:, :, 1] = conv.weight[:, C:] (tap t)); out = Linear(C -> 2C) (Conv1x1,
    residual || skip) or Linear(C -> C) (skip only, last layer)."""

    def __init__(self, C: int, d: int, residual: bool = True):
        super().__init__()
        self.C, self.d, self.residual = C, int(d), residual
        self.conv = nn.Linear(2 * C, 2 * C)
        self.out = nn.Linear(C, 2 * C if residual else C)

    def forward(self, x, buf):
        """x (B, T, C) chunk rows of this layer's input; buf (B, d, C) the d input rows before the chunk
        (zeros before the sequence start). -> (x_next (B,T,C) or None, skip (B,T,C), new buf (B,d,C))"""
        T = x.shape[1]
        xx = torch.cat([buf.to(x.dtype), x], dim=1)                       # (B, d+T, C): rows t-d .. t
        a, b = self.conv(torch.cat([xx[:, :T], x], dim=-1)).chunk(2, dim=-1)
        z = self.out(torch.tanh(a) * torch.sigmoid(b))
        new_buf = xx[:, T:]                                               # last d rows of this layer's input
        if self.residual:
            r, s = z.chunk(2, dim=-1)
            return x + r, s, new_buf
        return None, z, new_buf


class CausalTCN(nn.Module):
    """Stack of CausalGatedConv on u (B,T,in_dim); output Linear_zero(GELU(sum of skips)) (B,T,out_dim)."""

    def __init__(self, in_dim: int = 128, C: int = 128, dilations: Sequence[int] = (1, 2, 4, 8), out_dim: int = 128):
        super().__init__()
        self.dilations = tuple(int(d) for d in dilations)
        assert len(self.dilations) >= 1 and all(d >= 1 for d in self.dilations), self.dilations
        self.C = C
        self.buf_len = sum(self.dilations)
        self.receptive_field = 1 + sum(self.dilations)
        self.inp = nn.Identity() if in_dim == C else nn.Linear(in_dim, C)
        n = len(self.dilations)
        self.layers = nn.ModuleList([CausalGatedConv(C, d, residual=(i < n - 1)) for i, d in enumerate(self.dilations)])
        self.proj = nn.Linear(C, out_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, u, buf):
        x = self.inp(u)
        skip = None
        new = []
        o = 0
        for lyr in self.layers:
            x_next, s, nb = lyr(x, buf[:, o:o + lyr.d])
            o += lyr.d
            skip = s if skip is None else skip + s
            new.append(nb)
            x = x_next
        return self.proj(F.gelu(skip)), torch.cat(new, dim=1)


# ----------------------------------------------------------------------------------------------- attention
class LocalMQAttention(nn.Module):
    """Pre-LN local causal multi-query attention with a residual and a ZERO-initialised output projection.
    Row t attends to rows max(0, t-window+1) .. t (the current row and the previous window-1 rows)."""

    def __init__(self, dim: int = 256, n_heads: int = 4, head_dim: int = 32, window: int = 64):
        super().__init__()
        assert window >= 1
        self.dim, self.n_heads, self.head_dim, self.window = dim, n_heads, head_dim, int(window)
        self.P = self.window - 1                    # rows carried in the K/V buffer
        self.Bq = self.window                       # query block; keys of a block span 2*Bq >= Bq + P rows
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, n_heads * head_dim)
        self.kv = nn.Linear(dim, 2 * head_dim)      # one shared K head and one shared V head
        self.o = nn.Linear(n_heads * head_dim, dim)
        nn.init.zeros_(self.o.weight)
        nn.init.zeros_(self.o.bias)
        Bq = self.Bq
        r = torch.arange(Bq)[:, None]
        c = torch.arange(2 * Bq)[None, :]
        self.register_buffer("band", (c >= r) & (c <= r + self.P), persistent=False)       # (Bq, 2Bq)

    def attend(self, g, kv_buf, n_seen):
        """g (B,T,dim) -> attention output before the residual (B,T,dim), new K/V buffer."""
        B, T, _ = g.shape
        H, dh, P, Bq = self.n_heads, self.head_dim, self.P, self.Bq
        n = self.norm(g)
        q = self.q(n) * (dh ** -0.5)
        kv = self.kv(n)
        kv_all = torch.cat([kv_buf.to(kv.dtype), kv], dim=1) if P > 0 else kv     # (B, P+T, 2dh)
        new_buf = kv_all[:, T:] if P > 0 else kv_buf      # raw (possibly non-finite) K/V: chunk invariance under NaN
        nb = (T + Bq - 1) // Bq
        Tq, Lk = nb * Bq, (nb + 1) * Bq
        # K/V position p (0..Lk) in [buffer(P) | chunk(T) | pad]; the buffer holds min(n_seen, P) real rows
        s0 = P - torch.clamp(n_seen.to(torch.long), max=P)                                 # (B,)
        # Non-finite K/V: a masked (future / out-of-window) key gets p = 0 exactly, but 0 * NaN = NaN in p @ v (and
        # in dq = dS @ K), which would leak a NaN/inf at row t into the earlier rows of its query block. So attend on
        # cleaned K/V and re-poison (NaN) exactly the rows whose own window holds a non-finite key: chunk row i
        # attends to positions i .. P+i (>= s0), so its bad-key count is a difference of a prefix sum.
        bad = ~torch.isfinite(kv_all).all(dim=-1)                                          # (B, P+T)
        bad = bad & (torch.arange(P + T, device=g.device)[None, :] >= s0[:, None])
        nbad = F.pad(bad.to(torch.int32).cumsum(dim=1), (1, 0))                           # (B, P+T+1)
        hit = (nbad[:, P + 1:] - nbad[:, :T]) > 0                                          # (B, T)
        kv_all = torch.nan_to_num(kv_all, nan=0.0, posinf=0.0, neginf=0.0)
        qb = F.pad(q, (0, 0, 0, Tq - T)).reshape(B, nb, Bq, H, dh).permute(0, 1, 3, 2, 4)  # (B,nb,H,Bq,dh)
        kvp = F.pad(kv_all, (0, 0, 0, Lk - (P + T))).reshape(B, nb + 1, Bq, 2 * dh)
        kvw = torch.cat([kvp[:, :-1], kvp[:, 1:]], dim=2)                                 # (B,nb,2Bq,2dh)
        k, v = kvw[..., :dh], kvw[..., dh:]
        s = torch.matmul(qb, k.unsqueeze(2).transpose(-1, -2))                             # (B,nb,H,Bq,2Bq)
        pos = (torch.arange(nb, device=g.device)[:, None] * Bq + torch.arange(2 * Bq, device=g.device)[None, :])
        start_ok = pos[None] >= s0[:, None, None]                                          # (B,nb,2Bq)
        mask = self.band[None, None, None] & start_ok[:, :, None, None, :]                # (B,nb,1,Bq,2Bq)
        if s.dtype in (torch.float16, torch.bfloat16):          # AMP: softmax in fp32 (fp64 stays fp64)
            s = s.float()
        s = s.masked_fill(~mask, float("-inf"))
        p = torch.softmax(s, dim=-1).to(v.dtype)
        o = torch.matmul(p, v.unsqueeze(2))                                                # (B,nb,H,Bq,dh)
        o = o.permute(0, 1, 3, 2, 4).reshape(B, Tq, H * dh)[:, :T]
        o = o.masked_fill(hit[..., None], float("nan"))
        return self.o(o), new_buf

    def forward(self, g, kv_buf, n_seen):
        a, new_buf = self.attend(g, kv_buf, n_seen)
        return g + a, new_buf


# ----------------------------------------------------------------------------------------------- model
class HybridTCNGRU(nn.Module):
    _ARCH_KEYS = ("raw_input_dim", "u_dim", "hidden_dim", "head_dim", "output_dim", "dropout", "n_layers",
                  "tcn_channels", "tcn_dilations", "attn_heads", "attn_head_dim", "attn_window")

    def __init__(self, raw_input_dim: int = 112, u_dim: int = 128, hidden_dim: int = 256, head_dim: int = 64,
                 output_dim: int = 2, dropout: float = 0.10, n_layers: int = 2, tcn_channels: int = 128,
                 tcn_dilations: Sequence[int] = (1, 2, 4, 8), attn_heads: int = 4, attn_head_dim: int = 32,
                 attn_window: int = 64):
        super().__init__()
        # nextlib-compatible attributes (input path == 'stream')
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3
        self.in_dim = self.stream_input_dim
        self.input_variant = "stream"
        self.ema_alphas = None
        self.use_in_norm = True
        self.use_out_norm = True
        self.block = "hybrid"                       # not 'highway': legacy C-engine checks refuse it
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_layers = n_layers
        # hybrid config
        self.u_dim = u_dim
        self.tcn_channels = tcn_channels
        self.tcn_dilations = tuple(int(d) for d in tcn_dilations)
        self.attn_heads, self.attn_head_dim, self.attn_window = attn_heads, attn_head_dim, int(attn_window)

        self.in_norm = nn.LayerNorm(self.in_dim)
        self.input_proj = nn.Linear(self.in_dim, u_dim)
        self.tcn = CausalTCN(u_dim, tcn_channels, self.tcn_dilations, out_dim=u_dim)
        self.gru_in = nn.Linear(2 * u_dim, hidden_dim)
        self.blocks = nn.ModuleList([NL.HighwayGRUBlock(hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.attn = LocalMQAttention(hidden_dim, attn_heads, attn_head_dim, self.attn_window)
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head_direct = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(),
                                         nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                         nn.Linear(head_dim, output_dim))
        self.head_p = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        self.head_delta = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)

    # ---- nextlib interface
    def arch(self) -> dict:
        return dict(model=MODEL_NAME, version=ARCH_VERSION, raw_input_dim=self.raw_input_dim, u_dim=self.u_dim,
                    hidden_dim=self.hidden_dim, head_dim=self.head_dim, output_dim=self.output_dim,
                    dropout=self.dropout, n_layers=self.n_layers, input_variant="stream", use_in_norm=True,
                    tcn_channels=self.tcn_channels, tcn_dilations=list(self.tcn_dilations),
                    attn_heads=self.attn_heads, attn_head_dim=self.attn_head_dim, attn_window=self.attn_window)

    @classmethod
    def from_arch(cls, arch: dict, dropout: Optional[float] = None) -> "HybridTCNGRU":
        if arch.get("model") != MODEL_NAME:
            raise ValueError(f"not a {MODEL_NAME} arch: {arch}")
        if int(arch.get("version", 1)) != ARCH_VERSION:
            raise ValueError(f"unsupported {MODEL_NAME} arch version {arch.get('version')}")
        kw = {k: arch[k] for k in cls._ARCH_KEYS if k in arch}
        if dropout is not None:
            kw["dropout"] = dropout
        return cls(**kw)

    @property
    def feature_alphas(self) -> Tuple[float, ...]:
        return (NL.EMA_ALPHA_FEAT,)

    @property
    def export_in_dim(self) -> int:
        return self.stream_input_dim

    def prep(self, feats):
        return feats

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        dt = self.in_norm.weight.dtype              # float32 in the toolkit (AMP casts inside autocast)
        hs = [torch.zeros(1, B, self.hidden_dim, device=device, dtype=dt) for _ in range(self.n_layers)]
        hs.append(torch.zeros(B, self.tcn.buf_len, self.tcn_channels, device=device, dtype=dt))
        hs.append(torch.zeros(B, self.attn.P, 2 * self.attn_head_dim, device=device, dtype=dt))
        hs.append(torch.zeros(B, dtype=torch.long, device=device))
        return hs

    def split_state(self, hs):
        L = self.n_layers
        assert len(hs) == L + 3, f"expected {L + 3} state tensors, got {len(hs)}"
        return list(hs[:L]), hs[L], hs[L + 1], hs[L + 2]

    def backbone(self, feats, hs, return_parts: bool = False):
        """(B,T,336) chunk + state -> (out_norm(a) (B,T,H), next state list). return_parts: also a dict with the
        intermediate tensors (u, tcn, gru_input, gru_out, attn_delta) for the tests."""
        g_hs, tbuf, kvbuf, n_seen = self.split_state(hs)
        T = feats.shape[1]
        u = self.input_proj(self.in_norm(self.prep(feats)))
        tcn, ntbuf = self.tcn(u, tbuf)
        z = self.gru_in(torch.cat([u, tcn], dim=-1))
        z_in = z
        nhs = []
        for blk, h in zip(self.blocks, g_hs):
            z, nh = blk(z, h)
            nhs.append(nh)
        a_delta, nkv = self.attn.attend(z, kvbuf, n_seen)
        a = z + a_delta
        out = self.out_norm(a)
        state = nhs + [ntbuf, nkv, n_seen + T]
        if return_parts:
            return out, state, dict(u=u, tcn=tcn, gru_input=z_in, gru_out=z, attn_delta=a_delta, attn_out=a)
        return out, state

    def forward_seq(self, feats, hs):
        """(B,T,336) -> y_direct (B,T,2), p_logits (B,T,2), delta (B,T,2; None in eval), next state list."""
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        return y, p, d, nhs

    def param_breakdown(self) -> dict:
        groups = dict(input=["in_norm", "input_proj"], tcn=["tcn"], gru_in=["gru_in"], gru_blocks=["blocks"],
                      attention=["attn"], out_norm=["out_norm"], heads=["head_direct", "head_p", "head_delta"])
        out = {}
        for g, prefixes in groups.items():
            out[g] = sum(p.numel() for n, p in self.named_parameters() if n.split(".")[0] in prefixes)
        out["gru_cells_only"] = sum(p.numel() for n, p in self.named_parameters() if ".gru." in n)
        out["total"] = sum(p.numel() for p in self.parameters())
        return out

    def step_macs(self) -> dict:
        """multiply-accumulates per row in streaming (one-row) inference, matmuls only (head_direct only)."""
        u, C, H, dh, nh, W = self.u_dim, self.tcn_channels, self.hidden_dim, self.attn_head_dim, self.attn_heads, self.attn_window
        n = len(self.tcn_dilations)
        tcn = (0 if u == C else u * C) + n * (2 * C * 2 * C) + (n - 1) * (C * 2 * C) + C * C + C * u
        gru = self.n_layers * (3 * H * H * 2 + 2 * H * H)
        attn = H * nh * dh + H * 2 * dh + nh * dh * H + 2 * nh * dh * W
        d = dict(input=self.in_dim * u, tcn=tcn, gru_in=2 * u * H, gru_blocks=gru, attention=attn,
                 head=H * self.head_dim + self.head_dim * self.output_dim)
        d["total"] = sum(d.values())
        return d


# ----------------------------------------------------------------------------------------------- checkpoints
def is_hybrid_checkpoint(ck) -> bool:
    return isinstance(ck, dict) and isinstance(ck.get("arch"), dict) and ck["arch"].get("model") == MODEL_NAME


def load_checkpoint_any(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """NL.load_checkpoint with HybridTCNGRU support. Hybrid checkpoints (TL.save_ckpt payloads whose 'arch' has
    model == 'HybridTCNGRU') are rebuilt from their arch with a strict state_dict load; weights 'ema' / 'raw' /
    'auto' and the returned (model on device, ckpt dict, meta) are exactly as NL.load_checkpoint's. Any other
    checkpoint is passed to the original NL.load_checkpoint unchanged."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if not is_hybrid_checkpoint(ck):
        del ck
        return _NL_LOAD_CHECKPOINT(path, weights=weights, dropout=dropout, device=device)
    if "model_state_dict" not in ck:
        raise ValueError(f"{path}: hybrid checkpoint without model_state_dict")
    model = HybridTCNGRU.from_arch(ck["arch"], dropout=dropout)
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
    meta = dict(path=str(path), md5=NL.md5_file(path), format="hybrid", weights_used=used, arch=model.arch(),
                epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                has_optimizer="optimizer_state_dict" in ck, cal_alpha=cal_a.tolist(), cal_beta=cal_b.tolist())
    return model.to(device), ck, meta


def _norm_arch_value(v):
    return [_norm_arch_value(x) for x in v] if isinstance(v, (list, tuple)) else v


def arch_diff(a: dict, b: dict, ignore: Sequence[str] = ("dropout",)) -> dict:
    """{key: (a[key], b[key])} for every arch key whose value differs (lists == tuples; `ignore` skipped)."""
    keys = (set(a) | set(b)) - set(ignore)
    return {k: (a.get(k), b.get(k)) for k in sorted(keys)
            if _norm_arch_value(a.get(k)) != _norm_arch_value(b.get(k))}


def checkpoint_arch(path) -> Tuple[Optional[dict], bool]:
    """(the checkpoint's 'arch' dict or None, is it a hybrid checkpoint)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = ck.get("arch") if isinstance(ck, dict) and isinstance(ck.get("arch"), dict) else None
    hyb = is_hybrid_checkpoint(ck)
    del ck
    return arch, hyb


def require_same_arch(resume_path, expected_arch: dict, what: str) -> dict:
    """Refuse a --resume checkpoint whose arch differs (dropout ignored) from `expected_arch`. tcn_dilations and
    attn_window change no parameter shape, so the strict load_state_dict of the resume path would silently accept
    a checkpoint of a different function. Raises SystemExit (before any run dir is created)."""
    arch, hyb = checkpoint_arch(resume_path)
    if not hyb:
        raise SystemExit(f"--resume {resume_path}: not a {MODEL_NAME} checkpoint (arch {arch}); {what} is")
    d = arch_diff(arch, expected_arch)
    if d:
        raise SystemExit(f"--resume {resume_path}: arch differs from {what}: "
                         + "; ".join(f"{k}: checkpoint {v[0]} vs {v[1]}" for k, v in d.items()))
    return arch


def run_dir_with_record(record: dict):
    """NL.RunDir factory that writes `record` as hybrid.json into the new run dir right after creating it (the
    wrapped scripts' config.json cannot hold the wrapper's own argv / --hy-* flags)."""
    def make(name, root=None):
        run = NL.RunDir(name, root)
        run.save_json("hybrid.json", record)
        return run
    return make


# ----------------------------------------------------------------------------------------------- scoped nextlib proxy
import types  # noqa: E402


class NLProxy(types.ModuleType):
    """A module object that forwards every attribute to nextlib except the given overrides. Assigned as the `NL`
    global of ONE importing module (train_distill / ft_valid) so the swap is scoped to that module's own calls --
    nextlib itself, trainloop and softlabels are never patched."""

    def __init__(self, overrides: dict):
        super().__init__("nextlib_hybrid_proxy")
        self.__dict__.update(overrides)

    def __getattr__(self, name):
        return getattr(NL, name)
