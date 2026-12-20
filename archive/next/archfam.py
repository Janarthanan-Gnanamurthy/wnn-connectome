"""archfam.py -- non-GRU streaming backbones with the toolkit's model interface, so the SAME distillation recipe
(train_distill.py pretrain on train with soft labels, then the ft_valid.py scored-row fine-tune on R, evaluated on H
through NL.predict_groups) can be run on them. Drop-in for nextlib.ResConnectomeAuxiliaryGRU: 'stream' input
([x, dx, x-EMA0.1], 336 cols), forward_seq(feats_chunk, hs) -> (y_direct, p_logits, delta, next_hs), zero_hidden(B,
device), backbone(), head_direct / head_p / head_delta (NL.compute_loss and its aux terms work), arch(), prep(),
feature_alphas. No ONNX / C-engine export (the wrappers force --no-export).

  StreamTransformer  pure causal sliding-window Transformer, n_layers x [pre-LN multi-query attention over the
                     current row and the previous window-1 rows of that layer's input (+ one learned "sink" slot,
                     learned relative-position bias per head initialised as ALiBi slopes), residual; pre-LN SwiGLU
                     MLP, residual] -> LayerNorm -> heads. Receptive field n_layers*(window-1)+1 rows (4 x 128 ->
                     509 rows). Streaming state: per layer the K/V of the last window-1 rows, plus rows seen.
                     TARGET-AWARE OPTIONS (round 4):
                       event_slots E > 0 : every layer also attends to an EVENT memory, the K/V (own projection) of the
                          last E quote-change rows (a6 marker rows = exactly the rows where the target changed; the newest
                          one is the current hold's start). Bias by events-back rank; one softmax over window rows +
                          events + sink. The context horizon then adapts to activity (median 10 events per 128 rows,
                          5th percentile 1.7). State: per layer the last E event K/Vs, plus events seen.
                       head 'spread'     : structured readout t0 = (d - s)/2, t1 = -(d + s)/2 with s = u_hat * E_p[ticks],
                          p over {1,2,3,4} spread ticks, u_hat = softplus(.) the per-row tick-unit estimate, d = 2(F-mid)
                          estimate. Enforces the target identity t0 + t1 = -spread < 0 while keeping a posterior-mean
                          readout (the WP-optimal output). Trained only through the composed t0, t1.
  MinGRUStack        linear-recurrence (SSM-family) stack: n_layers x [pre-LN -> minGRU (h_t = (1-z_t) h_{t-1} +
                     z_t g_t with z_t, g_t functions of the INPUT only, Feng et al. 2024 "Were RNNs all we needed?")
                     -> out proj -> residual; pre-LN SwiGLU, residual], a Griffin/Hawk-style block. The recurrence
                     is an exact blocked scan (blocks of `sub` rows, two cumsums); no Triton, no per-row loop.

Chunked forward == whole-sequence forward for any chunking (test_archfam.py). Non-finite inputs: a NaN/inf at row t
never reaches rows < t (attention: cleaned K/V + re-poisoned rows whose window / event set holds row t; scan: cleaned
inputs + poisoned rows >= t), as hybrid.py.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import hybrid as HY           # noqa: E402
import lbf                    # noqa: E402  (A6_COL, MARKER_VALUE, MARKER_TOL: the quote-change marker)

TFM_NAME = "StreamTransformer"
MGU_NAME = "MinGRUStack"
ARCH_VERSION = 1
KINDS = {"tfm": TFM_NAME, "mingru": MGU_NAME}
HEADS = ("direct", "spread")
_NL_LOAD_CHECKPOINT = NL.load_checkpoint          # the original loader (never a patched one)


def _scale_out(lin: nn.Linear, scale: float):
    with torch.no_grad():
        lin.weight.mul_(scale)
        lin.bias.zero_()


def marker_from_feats(feats: torch.Tensor) -> torch.Tensor:
    """(B,T,336) stream features (raw x in the first 112 columns) -> (B,T) bool: a target changed at this row."""
    return (feats[..., lbf.A6_COL] - lbf.MARKER_VALUE).abs() < lbf.MARKER_TOL


class RankBias(torch.autograd.Function):
    """bias[b,t,h,p] = rel[h, rank[b,t,p]] for a small table rel (H,E) and a huge index with massive duplicates. The
    forward is a plain gather; the backward reduces the gradient per (h, rank) with bincount (shared-memory histogram)
    instead of index_put/scatter atomics, which contend on the few distinct ranks (measured 15x slower)."""

    @staticmethod
    def forward(ctx, rel, rank):
        ctx.save_for_backward(rank)
        ctx.shape = tuple(rel.shape)
        return rel.t()[rank].movedim(-1, 2)                           # rank (B,X,...,K) -> (B,X,H,...,K)

    @staticmethod
    def backward(ctx, go):
        (rank,) = ctx.saved_tensors
        H, E = ctx.shape
        g = go.movedim(2, -1).reshape(-1, H)                             # (N,H)
        idx = rank.reshape(-1)
        wide = torch.float64 if g.dtype == torch.float64 else torch.float32
        gr = torch.stack([torch.bincount(idx, weights=g[:, h].to(wide), minlength=E) for h in range(H)], 0)
        return gr.to(go.dtype), None


# ----------------------------------------------------------------------------------------------- shared pieces
class SwiGLU(nn.Module):
    """pre-LN gated MLP: x -> LN -> [a, b] = W12 x -> W3 (silu(a) * b) -> dropout (residual added by the caller)."""

    def __init__(self, dim: int, ff: int, dropout: float, out_scale: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, 2 * ff)
        self.w3 = nn.Linear(ff, dim)
        _scale_out(self.w3, out_scale)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


class SpreadHead(nn.Module):
    """Structured readout (see module doc): (B,T,dim) -> (B,T,2) = [t0, t1] with t0 + t1 = -u_hat * E_p[ticks] < 0."""
    TICKS = (1.0, 2.0, 3.0, 4.0)

    def __init__(self, dim: int, head_dim: int, dropout: float):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(dim, head_dim), nn.GELU(), nn.Dropout(dropout) if dropout > 0 else nn.Identity())
        self.sc = nn.Linear(head_dim, len(self.TICKS))      # spread class logits
        self.u = nn.Linear(head_dim, 1)                      # tick unit (softplus)
        self.d = nn.Linear(head_dim, 1)                      # 2 (F - mid)
        self.register_buffer("ticks", torch.tensor(self.TICKS), persistent=False)
        with torch.no_grad():
            self.sc.bias.copy_(torch.tensor([1.0, 0.0, -1.0, -2.0]))           # 1 tick most likely at init
            self.u.bias.fill_(math.log(math.exp(0.4) - 1.0))                    # softplus -> 0.4 (mid of the 4 units)
            nn.init.zeros_(self.d.weight)
            nn.init.zeros_(self.d.bias)

    def parts(self, h):
        """(p over ticks (..,4), u_hat (..,1), d (..,1)) in the wide dtype (fp32 under AMP, fp64 for a double model)."""
        z = self.trunk(h)
        d = self.d(z)
        wide = torch.float64 if d.dtype == torch.float64 else torch.float32
        p = torch.softmax(self.sc(z).to(wide), dim=-1)
        return p, F.softplus(self.u(z).to(wide)), d.to(wide), d.dtype

    def forward(self, h):
        p, u, d, dt = self.parts(h)
        s = u * (p * self.ticks.to(p.dtype)).sum(dim=-1, keepdim=True)
        return torch.cat([(d - s) * 0.5, (-d - s) * 0.5], dim=-1).to(dt)


def make_heads(hidden: int, head_dim: int, output_dim: int, dropout: float, head: str = "direct"):
    assert head in HEADS, head
    if head == "spread":
        assert output_dim == 2
        head_direct = SpreadHead(hidden, head_dim, dropout)
    else:
        head_direct = nn.Sequential(nn.Linear(hidden, head_dim), nn.GELU(),
                                    nn.Dropout(dropout) if dropout > 0 else nn.Identity(), nn.Linear(head_dim, output_dim))
    head_p = nn.Sequential(nn.Linear(hidden, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
    head_delta = nn.Sequential(nn.Linear(hidden, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
    nn.init.constant_(head_p[-1].bias, -2.5)
    nn.init.zeros_(head_delta[-1].weight)
    nn.init.zeros_(head_delta[-1].bias)
    return head_direct, head_p, head_delta


class _StreamModel(nn.Module):
    """nextlib-compatible attributes and the forward_seq / arch plumbing shared by both backbones."""
    NAME = ""
    _ARCH_KEYS: Tuple[str, ...] = ()

    def _init_common(self, raw_input_dim, dim, head_dim, output_dim, dropout, n_layers, head="direct"):
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3
        self.in_dim = self.stream_input_dim
        self.input_variant = "stream"
        self.ema_alphas = None
        self.use_in_norm = True
        self.use_out_norm = True
        self.block = self.NAME.lower()              # not 'highway': legacy C-engine checks refuse it
        self.hidden_dim = dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_layers = n_layers
        self.head = head
        self.in_norm = nn.LayerNorm(self.in_dim)
        self.input_proj = nn.Linear(self.in_dim, dim)
        self.out_norm = nn.LayerNorm(dim)
        self.head_direct, self.head_p, self.head_delta = make_heads(dim, head_dim, output_dim, dropout, head)

    def arch(self) -> dict:
        d = dict(model=self.NAME, version=ARCH_VERSION, input_variant="stream", use_in_norm=True)
        d.update({k: getattr(self, k) for k in self._ARCH_KEYS})
        return d

    @classmethod
    def from_arch(cls, arch: dict, dropout: Optional[float] = None):
        if arch.get("model") != cls.NAME:
            raise ValueError(f"not a {cls.NAME} arch: {arch}")
        if int(arch.get("version", 1)) != ARCH_VERSION:
            raise ValueError(f"unsupported {cls.NAME} arch version {arch.get('version')}")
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

    def forward_seq(self, feats, hs):
        """(B,T,336) -> y_direct (B,T,2), p_logits (B,T,2), delta (B,T,2; None in eval), next state list."""
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        return y, p, d, nhs

    def param_breakdown(self) -> dict:
        out = {}
        for n, p in self.named_parameters():
            g = n.split(".")[0]
            out[g] = out.get(g, 0) + p.numel()
        out["total"] = sum(p.numel() for p in self.parameters())
        return out


# ----------------------------------------------------------------------------------------------- Transformer
class SlidingAttention(nn.Module):
    """Pre-LN causal sliding-window multi-query attention: row t attends to rows max(0, t-window+1) .. t of this
    layer's input plus one learned sink slot. Score = q.k / sqrt(dh) + rel[h, t - j]. K/V of the last window-1 rows
    are the streaming state; the computation is blocked (query blocks of `window` rows against 2*window keys).
    With events E > 0, row t also attends to the K/V (own projection kv_ev) of the last E marker rows at or before t,
    score = q.k_e / sqrt(dh) + rel_ev[h, rank] (rank 0 = newest = the current hold's start row); one softmax over
    window + events + sink. Event state: the last E event K/Vs (oldest .. newest) and the number of events seen."""

    def __init__(self, dim: int, n_heads: int, head_dim: int, window: int, dropout: float, out_scale: float, events: int = 0):
        super().__init__()
        assert window >= 1 and n_heads >= 1 and events >= 0
        self.dim, self.n_heads, self.head_dim, self.window, self.E = dim, n_heads, head_dim, int(window), int(events)
        self.P = self.window - 1
        self.Bq = self.window
        self.norm = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, n_heads * head_dim)
        self.kv = nn.Linear(dim, 2 * head_dim)
        self.o = nn.Linear(n_heads * head_dim, dim)
        _scale_out(self.o, out_scale)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        slopes = 2.0 ** (-8.0 * torch.arange(1, n_heads + 1, dtype=torch.float32) / n_heads)     # ALiBi
        self.rel = nn.Parameter(-slopes[:, None] * torch.arange(self.window, dtype=torch.float32)[None, :])
        self.sink_k = nn.Parameter(torch.randn(head_dim) * 0.02)
        self.sink_v = nn.Parameter(torch.zeros(head_dim))
        self.sink_b = nn.Parameter(torch.zeros(n_heads))
        if self.E > 0:
            self.kv_ev = nn.Linear(dim, 2 * head_dim)
            self.rel_ev = nn.Parameter(-slopes[:, None] * torch.arange(self.E, dtype=torch.float32)[None, :])
        Bq, P = self.Bq, self.P
        r = torch.arange(Bq)[:, None]
        c = torch.arange(2 * Bq)[None, :]
        self.register_buffer("band", (c >= r) & (c <= r + P), persistent=False)              # (Bq, 2Bq)
        self.register_buffer("dist", (P + r - c).clamp(0, P), persistent=False)               # key age, (Bq, 2Bq)

    def attend(self, g, kv_buf, n_seen, ev_buf=None, n_ev=None, marker=None):
        """g (B,T,dim) -> (attention output after the out projection + dropout (B,T,dim), new K/V buffer,
        new event buffer or None)."""
        B, T, _ = g.shape
        H, dh, P, Bq, E = self.n_heads, self.head_dim, self.P, self.Bq, self.E
        n = self.norm(g)
        q = self.q(n) * (dh ** -0.5)
        kv = self.kv(n)
        kv_all = torch.cat([kv_buf.to(kv.dtype), kv], dim=1) if P > 0 else kv                 # (B, P+T, 2dh)
        new_buf = kv_all[:, T:] if P > 0 else kv_buf                 # raw (possibly non-finite): chunk invariance
        nb = (T + Bq - 1) // Bq
        Tq, Lk = nb * Bq, (nb + 1) * Bq
        dev = g.device
        s0 = P - torch.clamp(n_seen.to(torch.long), max=P)                                    # (B,)
        bad = ~torch.isfinite(kv_all).all(dim=-1)
        bad = bad & (torch.arange(P + T, device=dev)[None, :] >= s0[:, None])
        nbad = F.pad(bad.to(torch.int32).cumsum(dim=1), (1, 0))
        hit = (nbad[:, P + 1:] - nbad[:, :T]) > 0                                             # (B, T)
        kv_all = torch.nan_to_num(kv_all, nan=0.0, posinf=0.0, neginf=0.0)
        qb = F.pad(q, (0, 0, 0, Tq - T)).reshape(B, nb, Bq, H, dh).permute(0, 1, 3, 2, 4)     # (B,nb,H,Bq,dh)
        kvp = F.pad(kv_all, (0, 0, 0, Lk - (P + T))).reshape(B, nb + 1, Bq, 2 * dh)
        kvw = torch.cat([kvp[:, :-1], kvp[:, 1:]], dim=2)                                    # (B,nb,2Bq,2dh)
        k, v = kvw[..., :dh], kvw[..., dh:]
        s = torch.matmul(qb, k.unsqueeze(2).transpose(-1, -2))                                # (B,nb,H,Bq,2Bq)
        sk = torch.matmul(qb, self.sink_k.to(qb.dtype)[None, None, None, :, None])            # (B,nb,H,Bq,1)
        if s.dtype in (torch.float16, torch.bfloat16):          # AMP: scores + softmax in fp32 (fp64 stays fp64)
            s, sk = s.float(), sk.float()
        s = s + self.rel[:, self.dist].to(s.dtype)[None, None]
        sk = sk + self.sink_b.to(sk.dtype)[None, None, :, None, None]
        pos = torch.arange(nb, device=dev)[:, None] * Bq + torch.arange(2 * Bq, device=dev)[None, :]
        start_ok = pos[None] >= s0[:, None, None]                                             # (B,nb,2Bq)
        mask = self.band[None, None, None] & start_ok[:, :, None, None, :]
        s = s.masked_fill(~mask, float("-inf"))
        if E == 0:
            p = torch.softmax(torch.cat([s, sk], dim=-1), dim=-1).to(v.dtype)
            o = torch.matmul(p[..., :2 * Bq], v.unsqueeze(2)) + p[..., 2 * Bq:] * self.sink_v.to(v.dtype)
            o = o.permute(0, 1, 3, 2, 4).reshape(B, Tq, H * dh)[:, :T]
            o = o.masked_fill(hit[..., None], float("nan"))
            return self.drop(self.o(o)), new_buf, None
        # ---- event memory, blocked like the window: query block i (rows i*Bq ..) can only need the K = E + Bq comb
        # positions starting at c0_i = chunk events strictly before the block's first row, because a row t sees
        # positions cnt[t] .. E + cnt[t] - 1 and c0_i <= cnt[t] <= c0_i + Bq. ----
        m = marker.bool()                                                                     # (B,T)
        ml = m.to(torch.long)
        cnt = ml.cumsum(dim=1)                                                                # chunk events up to and incl. t
        total = cnt[:, -1]                                                                    # (B,)
        Mmax = max(int(total.max()), 1)
        kv_e = self.kv_ev(n)                                                                  # (B,T,2dh)
        key = (~m).to(torch.long) * T + torch.arange(T, device=dev)[None, :]
        order = torch.argsort(key, dim=1, stable=True)[:, :Mmax]                              # marker rows in order (then junk)
        evc = kv_e.gather(1, order[..., None].expand(-1, -1, 2 * dh))                         # (B,Mmax,2dh)
        comb = torch.cat([ev_buf.to(kv_e.dtype), evc], dim=1)                                 # (B,Pk,2dh) oldest..newest
        Pk = E + Mmax
        K = E + Bq
        nvalid = torch.clamp(n_ev.to(torch.long), max=E)                                      # valid entries of ev_buf (its last nvalid)
        cnt_b = F.pad(cnt, (0, Tq - T)).reshape(B, nb, Bq)                                    # (B,nb,Bq); pad rows are discarded
        c0 = F.pad(cnt - ml, (0, Tq - T)).reshape(B, nb, Bq)[:, :, 0]                         # (B,nb) events before the block
        kpos = c0[:, :, None] + torch.arange(K, device=dev)[None, None, :]                    # (B,nb,K) comb positions
        kw = comb.gather(1, kpos.clamp(max=Pk - 1).reshape(B, nb * K, 1).expand(-1, -1, 2 * dh)).reshape(B, nb, K, 2 * dh)
        rank = (E + cnt_b[..., None] - 1) - kpos[:, :, None, :]                               # (B,nb,Bq,K) events-back rank
        valid = ((rank >= 0) & (rank < E) & (kpos[:, :, None, :] >= (E - nvalid)[:, None, None, None])
                 & (kpos[:, :, None, :] < Pk))
        bad_w = ~torch.isfinite(kw).all(dim=-1)                                               # (B,nb,K)
        hit = hit | (valid & bad_w[:, :, None, :]).any(dim=-1).reshape(B, Tq)[:, :T]
        kw = torch.nan_to_num(kw, nan=0.0, posinf=0.0, neginf=0.0)
        ke, ve = kw[..., :dh], kw[..., dh:]
        se = torch.matmul(qb, ke.unsqueeze(2).transpose(-1, -2))                              # (B,nb,H,Bq,K)
        if se.dtype in (torch.float16, torch.bfloat16):
            se = se.float()
        se = se + RankBias.apply(self.rel_ev.to(se.dtype), rank.clamp(0, E - 1))               # (B,nb,H,Bq,K)
        se = se.masked_fill(~valid[:, :, None], float("-inf"))
        p = torch.softmax(torch.cat([s, se, sk], dim=-1), dim=-1).to(v.dtype)                 # (B,nb,H,Bq,2Bq+K+1)
        o = (torch.matmul(p[..., :2 * Bq], v.unsqueeze(2)) + torch.matmul(p[..., 2 * Bq:2 * Bq + K], ve.unsqueeze(2))
             + p[..., -1:] * self.sink_v.to(v.dtype))                                         # (B,nb,H,Bq,dh)
        o = o.permute(0, 1, 3, 2, 4).reshape(B, Tq, H * dh)[:, :T]
        o = o.masked_fill(hit[..., None], float("nan"))
        idx2 = total[:, None] + torch.arange(E, device=dev)[None, :]                          # (B,E): the last E events
        new_ev = comb.gather(1, idx2[..., None].expand(-1, -1, 2 * dh))
        return self.drop(self.o(o)), new_buf, new_ev


class TransformerLayer(nn.Module):
    def __init__(self, dim, n_heads, head_dim, window, ff, dropout, out_scale, events=0):
        super().__init__()
        self.attn = SlidingAttention(dim, n_heads, head_dim, window, dropout, out_scale, events)
        self.mlp = SwiGLU(dim, ff, dropout, out_scale)

    def forward(self, x, kv_buf, n_seen, ev_buf=None, n_ev=None, marker=None):
        a, nkv, nev = self.attn.attend(x, kv_buf, n_seen, ev_buf, n_ev, marker)
        x = x + a
        x = x + self.mlp(x)
        return x, nkv, nev


class StreamTransformer(_StreamModel):
    NAME = TFM_NAME
    _ARCH_KEYS = ("raw_input_dim", "dim", "n_layers", "attn_heads", "attn_head_dim", "attn_window", "ff_dim",
                  "event_slots", "head", "head_dim", "output_dim", "dropout")

    def __init__(self, raw_input_dim: int = 112, dim: int = 256, n_layers: int = 4, attn_heads: int = 4,
                 attn_head_dim: int = 64, attn_window: int = 128, ff_dim: int = 512, event_slots: int = 0,
                 head: str = "direct", head_dim: int = 64, output_dim: int = 2, dropout: float = 0.10):
        super().__init__()
        self.dim, self.attn_heads, self.attn_head_dim = dim, attn_heads, attn_head_dim
        self.attn_window, self.ff_dim, self.event_slots = int(attn_window), ff_dim, int(event_slots)
        self._init_common(raw_input_dim, dim, head_dim, output_dim, dropout, n_layers, head)
        scale = 1.0 / math.sqrt(2 * n_layers)
        self.layers = nn.ModuleList([TransformerLayer(dim, attn_heads, attn_head_dim, self.attn_window, ff_dim, dropout, scale,
                                                      self.event_slots) for _ in range(n_layers)])

    @property
    def n_state(self) -> int:
        return 2 * self.n_layers + 2 if self.event_slots > 0 else self.n_layers + 1

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        dt = self.in_norm.weight.dtype
        L, E, dh2 = self.n_layers, self.event_slots, 2 * self.attn_head_dim
        hs = [torch.zeros(B, self.attn_window - 1, dh2, device=device, dtype=dt) for _ in range(L)]
        if E > 0:
            hs += [torch.zeros(B, E, dh2, device=device, dtype=dt) for _ in range(L)]
        hs.append(torch.zeros(B, dtype=torch.long, device=device))                    # rows seen
        if E > 0:
            hs.append(torch.zeros(B, dtype=torch.long, device=device))                # events seen
        return hs

    def backbone(self, feats, hs):
        L, E = self.n_layers, self.event_slots
        assert len(hs) == self.n_state, f"expected {self.n_state} state tensors, got {len(hs)}"
        T = feats.shape[1]
        x = self.input_proj(self.in_norm(self.prep(feats)))
        if E == 0:
            n_seen = hs[L]
            new = []
            for lyr, kv in zip(self.layers, hs[:L]):
                x, nkv, _ = lyr(x, kv, n_seen)
                new.append(nkv)
            return self.out_norm(x), new + [n_seen + T]
        n_seen, n_ev = hs[2 * L], hs[2 * L + 1]
        marker = marker_from_feats(feats)
        new_kv, new_ev = [], []
        for li, lyr in enumerate(self.layers):
            x, nkv, nev = lyr(x, hs[li], n_seen, hs[L + li], n_ev, marker)
            new_kv.append(nkv)
            new_ev.append(nev)
        return self.out_norm(x), new_kv + new_ev + [n_seen + T, n_ev + marker.to(torch.long).sum(dim=1)]

    def step_macs(self) -> dict:
        d, H, dh, W, ff, E = self.dim, self.attn_heads, self.attn_head_dim, self.attn_window, self.ff_dim, self.event_slots
        layer = d * H * dh + d * 2 * dh + H * dh * d + 2 * H * dh * (W + 1) + 3 * d * ff
        if E > 0:
            layer += d * 2 * dh + 2 * H * dh * E
        head = d * self.head_dim + self.head_dim * (self.output_dim if self.head == "direct" else 6)
        r = dict(input=self.in_dim * d, layers=self.n_layers * layer, head=head)
        r["total"] = sum(r.values())
        return r


# ----------------------------------------------------------------------------------------------- minGRU stack
LOGA_MIN = -4.0          # a_t = exp(loga_t) >= e^-4 = 0.018: the state can forget at most 98 % per row


def mingru_scan(loga, b, h0, sub: int):
    """h_t = a_t * h_{t-1} + b_t with a_t = exp(loga_t), loga in [LOGA_MIN, 0]; loga (B,T,D) fp32/fp64, b (B,T,D),
    h0 (B,D) -> (h (B,T,D) in b's dtype, h_T). Exact blocked scan: inside blocks of `sub` rows, with L = cumsum(loga)
    from the block start, h_t = exp(L_t) * (h_in + sum_{s<=t} exp(-L_s) b_s) -- two cumsums in the wide dtype
    (exp(-L_s) <= exp(-LOGA_MIN * sub), no overflow); then a short sequential carry of h_in across the blocks.
    No per-row loop, no (n x n) decay matrices."""
    B, T, D = b.shape
    wide = loga.dtype
    n = int(sub)
    nb = (T + n - 1) // n
    pad = nb * n - T
    la = F.pad(loga, (0, 0, 0, pad)).reshape(B, nb, n, D)                  # padded rows: a = 1, b = 0 (no-ops)
    bb = F.pad(b.to(wide), (0, 0, 0, pad)).reshape(B, nb, n, D)
    Lb = torch.cumsum(la, dim=2)
    eL = torch.exp(Lb)
    local = eL * torch.cumsum(torch.exp(-Lb) * bb, dim=2)                   # h within the block with h_in = 0
    A_end, c_end = eL[:, :, -1], local[:, :, -1]                            # (B,nb,D)
    hp = [h0.to(wide)]
    for k in range(nb - 1):
        hp.append(A_end[:, k] * hp[-1] + c_end[:, k])
    H0 = torch.stack(hp, dim=1)                                              # h entering each block
    out = (local + eL * H0.unsqueeze(2)).reshape(B, nb * n, D)[:, :T]
    hT = A_end[:, -1] * hp[-1] + c_end[:, -1]
    return out.to(b.dtype), hT.to(b.dtype)


class MinGRULayer(nn.Module):
    """pre-LN -> [z logits, candidate g] = W x -> a_t = max(1 - sigmoid(z_t), e^-4), h_t = a_t h_{t-1} + (1 - a_t) g_t
    -> out proj -> dropout."""

    def __init__(self, dim: int, inner: int, dropout: float, out_scale: float, sub: int):
        super().__init__()
        self.dim, self.inner, self.sub = dim, inner, int(sub)
        assert 1 <= self.sub and self.sub * (-LOGA_MIN) <= 80.0, "sub too large for fp32 exp(-L) in the blocked scan"
        self.norm = nn.LayerNorm(dim)
        self.zg = nn.Linear(dim, 2 * inner)
        self.o = nn.Linear(inner, dim)
        _scale_out(self.o, out_scale)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        with torch.no_grad():                        # multi-timescale init: z in sigmoid([-4, -0.5]) -> a in [0.62, 0.98]
            self.zg.bias[:inner].copy_(torch.linspace(-4.0, -0.5, inner))
            self.zg.bias[inner:].zero_()

    def forward(self, x, h):
        """x (B,T,dim), h (B,inner) -> (residual branch (B,T,dim), h_T (B,inner))."""
        zl, g = self.zg(self.norm(x)).chunk(2, dim=-1)
        wide = torch.float64 if zl.dtype == torch.float64 else torch.float32          # AMP fp16 -> fp32 gates
        loga = torch.clamp(F.logsigmoid(-zl.to(wide)), min=LOGA_MIN)   # log a_t = log(1 - z_t), floored
        b = (1.0 - torch.exp(loga)).to(g.dtype) * g
        bad = ~(torch.isfinite(loga).all(dim=-1) & torch.isfinite(b).all(dim=-1))             # (B,T)
        poison = torch.cummax(bad.to(torch.uint8), dim=1).values.bool()                       # rows >= first bad row
        loga = torch.nan_to_num(loga, nan=0.0, posinf=0.0, neginf=0.0)
        b = torch.nan_to_num(b, nan=0.0, posinf=0.0, neginf=0.0)
        hs, hT = mingru_scan(loga, b, h, self.sub)
        hs = hs.masked_fill(poison[..., None], float("nan"))
        hT = hT.masked_fill(poison[:, -1:], float("nan"))
        return self.drop(self.o(hs)), hT


class MinGRUBlock(nn.Module):
    def __init__(self, dim, inner, ff, dropout, out_scale, sub):
        super().__init__()
        self.rnn = MinGRULayer(dim, inner, dropout, out_scale, sub)
        self.mlp = SwiGLU(dim, ff, dropout, out_scale)

    def forward(self, x, h):
        r, nh = self.rnn(x, h)
        x = x + r
        x = x + self.mlp(x)
        return x, nh


class MinGRUStack(_StreamModel):
    NAME = MGU_NAME
    _ARCH_KEYS = ("raw_input_dim", "dim", "n_layers", "expand", "ff_dim", "sub", "head", "head_dim", "output_dim", "dropout")

    def __init__(self, raw_input_dim: int = 112, dim: int = 256, n_layers: int = 4, expand: int = 1, ff_dim: int = 512,
                 sub: int = 16, head: str = "direct", head_dim: int = 64, output_dim: int = 2, dropout: float = 0.10):
        super().__init__()
        self.dim, self.expand, self.ff_dim, self.sub = dim, int(expand), ff_dim, int(sub)
        self.inner = dim * self.expand
        self._init_common(raw_input_dim, dim, head_dim, output_dim, dropout, n_layers, head)
        scale = 1.0 / math.sqrt(2 * n_layers)
        self.layers = nn.ModuleList([MinGRUBlock(dim, self.inner, ff_dim, dropout, scale, self.sub) for _ in range(n_layers)])

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        dt = self.in_norm.weight.dtype
        return [torch.zeros(B, self.inner, device=device, dtype=dt) for _ in range(self.n_layers)]

    def backbone(self, feats, hs):
        assert len(hs) == self.n_layers, f"expected {self.n_layers} state tensors, got {len(hs)}"
        x = self.input_proj(self.in_norm(self.prep(feats)))
        new = []
        for lyr, h in zip(self.layers, hs):
            x, nh = lyr(x, h)
            new.append(nh)
        return self.out_norm(x), new

    def step_macs(self) -> dict:
        d, i, ff = self.dim, self.inner, self.ff_dim
        layer = d * 2 * i + 4 * i + i * d + 3 * d * ff
        r = dict(input=self.in_dim * d, layers=self.n_layers * layer, head=d * self.head_dim + self.head_dim * self.output_dim)
        r["total"] = sum(r.values())
        return r


MODELS = {TFM_NAME: StreamTransformer, MGU_NAME: MinGRUStack}


def build(kind: str, **kw):
    """kind 'tfm' | 'mingru' (or a model NAME) -> model."""
    name = KINDS.get(kind, kind)
    if name not in MODELS:
        raise ValueError(f"unknown arch kind {kind!r}; known: {sorted(KINDS)}")
    return MODELS[name](**kw)


# ----------------------------------------------------------------------------------------------- checkpoints
def checkpoint_kind(ck) -> str:
    """'tfm' | 'mingru' | 'hybrid' | 'gru' (anything else)."""
    if isinstance(ck, dict) and isinstance(ck.get("arch"), dict):
        m = ck["arch"].get("model")
        if m == TFM_NAME:
            return "tfm"
        if m == MGU_NAME:
            return "mingru"
        if m == HY.MODEL_NAME:
            return "hybrid"
    return "gru"


def load_checkpoint_any(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """NL.load_checkpoint with StreamTransformer / MinGRUStack / HybridTCNGRU support (rebuilt from 'arch', strict
    state_dict load, weights 'ema' / 'raw' / 'auto', returns (model on device, ckpt dict, meta) as NL.load_checkpoint).
    GRU checkpoints go to the original NL.load_checkpoint unchanged."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    kind = checkpoint_kind(ck)
    if kind == "gru":
        del ck
        return _NL_LOAD_CHECKPOINT(path, weights=weights, dropout=dropout, device=device)
    if kind == "hybrid":
        del ck
        return HY.load_checkpoint_any(path, weights=weights, dropout=dropout, device=device)
    if "model_state_dict" not in ck:
        raise ValueError(f"{path}: {kind} checkpoint without model_state_dict")
    model = MODELS[ck["arch"]["model"]].from_arch(ck["arch"], dropout=dropout)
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
    meta = dict(path=str(path), md5=NL.md5_file(path), format=kind, weights_used=used, arch=model.arch(),
                epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                has_optimizer="optimizer_state_dict" in ck, cal_alpha=cal_a.tolist(), cal_beta=cal_b.tolist())
    return model.to(device), ck, meta


def checkpoint_arch(path) -> Tuple[Optional[dict], str]:
    """(the checkpoint's 'arch' dict or None, its kind)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = ck.get("arch") if isinstance(ck, dict) and isinstance(ck.get("arch"), dict) else None
    kind = checkpoint_kind(ck)
    del ck
    return arch, kind


arch_diff = HY.arch_diff
NLProxy = HY.NLProxy


def require_same_arch(resume_path, expected_arch: dict, what: str) -> dict:
    """Refuse a --resume checkpoint whose arch differs (dropout ignored) from `expected_arch`: attn_window / sub / event
    slots change no parameter shape or a strict load would accept a different function. SystemExit before any run dir."""
    arch, kind = checkpoint_arch(resume_path)
    if arch is None or arch.get("model") != expected_arch.get("model"):
        raise SystemExit(f"--resume {resume_path}: not a {expected_arch.get('model')} checkpoint (arch {arch}); {what} is")
    d = arch_diff(arch, expected_arch)
    if d:
        raise SystemExit(f"--resume {resume_path}: arch differs from {what}: "
                         + "; ".join(f"{k}: checkpoint {v[0]} vs {v[1]}" for k, v in d.items()))
    return arch


def run_dir_with_record(record: dict, fname: str = "arch.json"):
    """NL.RunDir factory that writes `record` as `fname` into the new run dir right after creating it."""
    def make(name, root=None):
        run = NL.RunDir(name, root)
        run.save_json(fname, record)
        return run
    return make
