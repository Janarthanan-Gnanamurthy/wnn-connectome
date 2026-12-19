"""CoLA -- co-trained look-ahead teacher (TRAINING ONLY; dropped at export).

The deployed student is the unchanged nextlib.ResConnectomeAuxiliaryGRU (identical state_dict keys), so the
existing export / engine2 / C-engine path is untouched. Spec: research/arch2/final/plan.md sections 2-3 and
judged.md "What to pilot first"; lifted from research/arch2/design_conv/cola_tcn.py with one fix: the sketch's
window ended at row c1+K-2 (slice end c1+K-1), so the last row of every chunk lost its 25th future row (it was
zero-padded with valid=0 even mid-sequence). Here chunk [c0,c1) reads rows c0+1 .. c1+K-1 = tx[:, c0+1 : c1+K].

  student : z_t = backbone(...) (out_norm output), p_t = head_direct(z_t); aux heads as in nextlib
  teacher : m_t = head_T( G(z_t) + Up(R_t) )
            R_t = FutureReader([x, dx, valid] of rows t+1 .. t+K)   (K = 25: Conv1x1 225->64, 5 gated residual
                  ANTI-causal convs k=2 d=1,2,4,8,9 (tanh*sigmoid, WaveNet res/skip), GELU(sum skips), Up 64->H zero-init)
            head_T = Linear H->64, GELU, Linear 64->2. No dropout / random ops anywhere in the teacher.
            G = stop-gradient (gamma == 0, arm A1) | GradScale(gamma) (identity fwd, gamma*grad bwd; arm A2)
            reader_off: Up(R_t) := 0 (arm A0, pure self-distillation control)
  loss    : per chunk, yc = clip(y, +-2), s = NL.row_multiplier
            student target  yt = alpha*yc + (1-alpha)*clip(sg(m), +-2)   (alpha ramps 1 -> alpha_final)
            L_S = NL.compute_loss with yt ONLY as the level-MSE target and the Pearson target; every weight
                  ((|yc|+floor)*s, |yc|*s) and the jump-BCE / delta-Huber aux terms stay on the hard label.
            L_T = level + 0.15*corr of NL.compute_loss for m vs the hard y (no aux heads)
            L   = L_S + L_T   (one backward per chunk)
The teacher is stateless across chunks; rows past the sequence end are zero rows with valid = 0.

Speed notes (RTX 4060 laptop, Windows): nn.Conv1d with dilation falls back to aten::slow_conv_dilated2d under the
toolkit's deterministic mode (~33 s per 32x20k batch), so the reader is computed as matmuls in (B, L, C) layout with
Linear parameters (same function and init distribution as the sketch's Conv1d; checked against F.conv1d in
test_cola). The eager teacher is launch-bound (~300 small kernels per chunk), so training replays it from CUDA graphs
(TeacherGraphRunner, verified against the eager teacher at capture: bitwise-equal outputs, gradients within fp16 GEMM
rounding; --no-graph-teacher disables it).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL


# ------------------------------------------------------------------------------------------------ config
@dataclass
class ColaCfg:
    alpha_final: float = 0.5          # alpha after the ramp (1 = hard labels only)
    alpha_ramp_epochs: float = 1.0    # linear ramp 1 -> alpha_final over this many epochs of optimizer steps
    gamma: float = 0.0                # 0: stop-gradient into the trunk (A1); >0: GradScale(gamma) (A2)
    reader_off: bool = False          # A0: Up(R_t) = 0
    teacher_lr: float = 1e-3
    K: int = 25                       # look-ahead rows t+1 .. t+K
    channels: int = 64
    teacher_head_dim: int = 64
    teacher_lambda_corr: float = 0.15
    teacher_seed_offset: int = 7777   # teacher init seed = seed + offset (inside fork_rng: student RNG untouched)
    graph_teacher: bool = True        # CUDA-graph replay of the teacher in training (verified vs eager at capture)
    teacher_lambda_rank: float = 0.0  # quantile-map teacher: + lambda * NL.rank_loss(m, y) in L_T (teacher runs eagerly)
    learn_beta: float = 0.0           # "learnable teacher": + beta * s-weighted MSE(m, sg(student pred)) in L_T
                                      # (pulls the teacher toward the part of its output a causal model can predict;
                                      # beta > 0 runs the teacher eagerly, the CUDA graph has no student input)

    @property
    def arm(self) -> str:
        if self.reader_off:
            return "A0"
        return "A2" if self.gamma > 0 else "A1"


def dilations_for_K(K: int) -> Tuple[int, ...]:
    """Kernel-2 dilations whose receptive field is exactly K rows (1 + sum(d) = K): doubling, last one = remainder.
    K=25 -> (1, 2, 4, 8, 9)."""
    if K < 2:
        raise ValueError("K must be >= 2")
    out, d, rem = [], 1, K - 1
    while rem > 0:
        step = min(d, rem)
        out.append(step)
        rem -= step
        d *= 2
    return tuple(out)


# ------------------------------------------------------------------------------------------------ gradient routing
class GradScale(torch.autograd.Function):
    """identity forward, gamma * grad backward"""

    @staticmethod
    def forward(ctx, x, gamma: float):
        ctx.gamma = float(gamma)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.gamma, None


def route_trunk(z: torch.Tensor, gamma: float) -> torch.Tensor:
    """G(z): stop-gradient for gamma == 0, GradScale(gamma) otherwise."""
    if gamma == 0:
        return z.detach()
    return GradScale.apply(z, gamma)


# ------------------------------------------------------------------------------------------------ teacher modules
class GatedResConv(nn.Module):
    """WaveNet layer, kernel 2, 'valid' mode, ANTI-causal: out row i reads rows i and i+d (residual base x[i]).
    Computed in (B, L, C) layout as matmuls: conv = Linear(2C -> 2C) on [x_i, x_{i+d}] (== Conv1d(C, 2C, k=2,
    dilation=d) with weight[:, :, 0] = conv.weight[:, :C], weight[:, :, 1] = conv.weight[:, C:]; same default init,
    fan_in 2C) and out = Linear(C -> 2C) (== Conv1x1). Why not nn.Conv1d: under the toolkit's deterministic mode
    (cudnn.deterministic / use_deterministic_algorithms, set by NL.seed_everything) PyTorch routes every DILATED conv
    to aten::slow_conv_dilated2d -- measured ~300 ms per call on the RTX 4060, ~33 s per 32x20k batch.
    test_cola check 4 compares this formulation with F.conv1d."""

    def __init__(self, C: int, d: int):
        super().__init__()
        self.d = d
        self.conv = nn.Linear(2 * C, 2 * C)
        self.out = nn.Linear(C, 2 * C)

    def forward(self, x):
        """x (B, L, C) -> residual (B, L-d, C), skip (B, L-d, C)"""
        L = x.shape[1] - self.d
        a, b = self.conv(torch.cat([x[:, :L], x[:, self.d:]], dim=-1)).chunk(2, dim=-1)
        r, s = self.out(torch.tanh(a) * torch.sigmoid(b)).chunk(2, dim=-1)
        return x[:, :L] + r, s


class FutureReader(nn.Module):
    """U (B, T+K-1, in_dim): rows c0+1 .. c1+K-1 -> (B, T, out_dim) for rows c0 .. c1-1;
    output row t depends on exactly U rows t+1 .. t+K.
    inp = Conv1x1 in_dim -> C (as Linear), 5 gated residual anti-causal layers, GELU(sum of skips), Up zero-init."""

    def __init__(self, in_dim: int = 225, C: int = 64, dilations: Sequence[int] = (1, 2, 4, 8, 9), out_dim: int = 128):
        super().__init__()
        self.dilations = tuple(int(d) for d in dilations)
        self.K = 1 + sum(self.dilations)
        self.C = C
        self.inp = nn.Linear(in_dim, C)
        self.layers = nn.ModuleList([GatedResConv(C, d) for d in self.dilations])
        self.up = nn.Linear(C, out_dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, U):
        x = self.inp(U)
        T = x.shape[1] - (self.K - 1)
        assert T >= 1, "window shorter than K"
        skip = 0.0
        for lyr in self.layers:
            x, s = lyr(x)
            skip = skip + s[:, :T]
        return self.up(F.gelu(skip))

    def forward_conv_reference(self, U):
        """The same function with F.conv1d in (B, C, L) layout (the sketch's formulation) -- tests only."""
        C = self.C
        x = F.conv1d(U.transpose(1, 2), self.inp.weight[:, :, None], self.inp.bias)
        T = x.shape[-1] - (self.K - 1)
        skip = 0.0
        for lyr in self.layers:
            w = torch.stack([lyr.conv.weight[:, :C], lyr.conv.weight[:, C:]], dim=-1)          # (2C, C, 2)
            a, b = F.conv1d(x, w, lyr.conv.bias, dilation=lyr.d).chunk(2, dim=1)
            r, s = F.conv1d(torch.tanh(a) * torch.sigmoid(b), lyr.out.weight[:, :, None], lyr.out.bias).chunk(2, dim=1)
            x = x[..., : x.shape[-1] - lyr.d] + r
            skip = skip + s[..., :T]
        return self.up(F.gelu(skip).transpose(1, 2))


class _TeacherCore(nn.Module):
    """(h, U, y, s) -> (m, L_T, L_T level, L_T corr): the teacher head on h + Up(R(U)) and its loss on the hard y.
    Shares the reader/head modules (parameters) of a CoTeacher; the unit that TeacherGraphRunner CUDA-graphs.
    Only L_T carries gradient (m and the parts are returned detached: the student uses sg(m))."""

    def __init__(self, reader: Optional[FutureReader], head: nn.Module, cfg_T: "NL.LossCfg",
                 level_head: Optional[nn.Module] = None, lambda_level: float = 0.0):
        super().__init__()
        self.reader = reader                     # None: reader off (A0)
        self.head = head
        self.cfg_T = cfg_T
        self.level_head = level_head             # teacher level head (level.py lattice): CE of the true level
        self.lambda_level = lambda_level

    def forward(self, h, U, y, s, p_ref=None, beta: float = 0.0):
        if self.reader is not None:
            h = h + self.reader(U)
        m = self.head(h)
        lt, parts = NL.compute_loss(m, None, None, y, s, self.cfg_T)
        if self.level_head is not None and self.lambda_level > 0:
            import level as LV
            lt = lt + self.lambda_level * LV.level_ce(y, s, logits=self.level_head(h))
        if beta > 0 and p_ref is not None:
            lt = lt + beta * learnability_penalty(m, p_ref, s)
        return m.detach(), lt, parts["level"].detach(), parts["corr"].detach()


def learnability_penalty(m: torch.Tensor, p_ref: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """s-weighted mean squared gap between the teacher output m (B,T,2) and the detached causal student prediction
    p_ref (B,T,2), both clipped to +-2 like the metric; s (B,T) = NL.row_multiplier (0 on warm-up rows)."""
    w = s.float().unsqueeze(-1).expand_as(m)
    d = (m.float().clamp(-2, 2) - p_ref.detach().float().clamp(-2, 2)) ** 2
    return (w * d).sum() / w.sum().clamp_min(1e-6)


class TeacherGraphRunner:
    """Optional CUDA-graph replay of _TeacherCore (forward + backward). The eager teacher is ~300 small kernel
    launches per chunk and CPU/launch-bound on this machine (~50-65 ms per 32x1000 chunk, ~10 ms of GPU work).
    One graph per (shapes, dtypes, requires_grad of h, autocast state), captured with torch.cuda.make_graphed_callables under
    autocast(cache_enabled=False) by precapture() BEFORE any eager teacher forward/backward: a capture taken while an
    eager autograd graph that uses the teacher parameters is still alive fails (its AccumulateGrad nodes record the
    legacy stream: "operation would make the legacy stream depend on a capturing blocking stream"), so there is no
    capture at call time; inputs without a graph (other shapes, no_grad, CPU) run the eager core.
    Each graph is verified once right after capture against the eager core on the capture inputs: forward outputs
    and the gradients of L_T w.r.t. h and every teacher parameter must agree to REL_TOL (in practice the outputs
    are bitwise equal and only isolated gradient elements differ by 1 fp16 ulp), else graphs are disabled for the
    run and the eager path is used (logged).
    The key includes the dtypes of h, U, y and s: a graph's static inputs have the capture dtypes and
    make_graphed_callables would silently copy_-cast another dtype into them (e.g. an fp16 z from a model without
    out_norm into an fp32 buffer), so such inputs run the eager core instead; precapture(h_dtype=...) captures for
    the dtype the backbone actually produces (probe_z_dtype). Grad-enabled CUDA calls that found no graph are
    recorded in miss_keys (fit_cola logs them).
    Caveat (make_graphed_callables): outputs alias static buffers that the next replay overwrites; cola_chunk_loss
    consumes them within the chunk."""

    def __init__(self, teacher: "CoTeacher", cfg_T: "NL.LossCfg", log=None, verify: bool = True):
        self.teacher, self.cfg_T, self.log = teacher, cfg_T, (log or (lambda *a: None))
        self.verify = verify
        self.graphs: Dict[tuple, object] = {}
        self.disabled = False
        self.calls = dict(graphed=0, eager=0)
        self.verified: List[dict] = []
        self.miss_keys: set = set()

    def _core(self):
        return _TeacherCore(None if self.teacher.reader_off else self.teacher.reader, self.teacher.head, self.cfg_T)

    @staticmethod
    def key_for(h, U, y, s, amp: bool, dtype) -> tuple:
        return (tuple(h.shape), tuple(U.shape), tuple(y.shape), tuple(s.shape),
                str(h.dtype), str(U.dtype), str(y.dtype), str(s.dtype), bool(h.requires_grad), bool(amp),
                dtype if amp else None)

    def __call__(self, h, U, y, s):
        g = None
        if not self.disabled and torch.is_grad_enabled() and h.is_cuda:
            key = self.key_for(h, U, y, s, torch.is_autocast_enabled("cuda"), torch.get_autocast_dtype("cuda"))
            g = self.graphs.get(key)
            if g is None and self.graphs:
                self.miss_keys.add(str(key))
        if g is None:
            self.calls["eager"] += 1
            return self._core()(h, U, y, s)
        self.calls["graphed"] += 1
        return g(h, U, y, s)

    def precapture(self, batch_sizes: Sequence[int], T: int, device, amp: bool = True,
                   dtype=torch.float16, seed: int = 0, h_dtype=torch.float32) -> bool:
        """Capture (and verify) the graphs for chunks of T rows at the given batch sizes, with h of dtype h_dtype
        (the backbone output dtype under autocast, see probe_z_dtype) requiring grad iff gamma > 0 (as route_trunk
        produces it); U, y, s float32 (as the trainer builds them). Random inputs from a private generator (global
        RNG untouched). Call before the first eager teacher forward. Returns False if graphs got disabled."""
        t = self.teacher
        gen = torch.Generator(device=device).manual_seed(int(seed))
        for B in sorted(set(int(b) for b in batch_sizes if b > 0), reverse=True):
            h = torch.randn(B, T, t.hidden, device=device, generator=gen).to(h_dtype).requires_grad_(t.gamma > 0)
            U = torch.randn(B, T + t.K - 1, t.in_dim + 1, device=device, generator=gen)
            y = torch.randn(B, T, 2, device=device, generator=gen)
            s = torch.ones(B, T, device=device)
            key = self.key_for(h, U, y, s, amp, dtype)
            if key in self.graphs:
                continue
            g = self._capture(key, h, U, y, s, amp, dtype)
            if g is None:
                return False
            self.graphs[key] = g
        return not self.disabled

    def _capture(self, key, h, U, y, s, amp, dt):
        sample = (h.detach().clone().requires_grad_(h.requires_grad), U.detach().clone(), y.detach().clone(),
                  s.detach().clone())
        t0 = time.time()
        with torch.autocast("cuda", dtype=dt, enabled=amp, cache_enabled=False):
            g = torch.cuda.make_graphed_callables(self._core(), sample, num_warmup_iters=3)
        rec = dict(key=str(key), capture_seconds=round(time.time() - t0, 2))
        if self.verify:
            ok, info = self._verify(g, h, U, y, s, amp, dt)
            rec.update(info, passed=ok)
            if not ok:
                self.disabled = True
                self.verified.append(rec)
                self.log(f"WARNING: CUDA-graphed teacher differs from eager ({info}); graphs DISABLED, eager teacher used")
                return None
        self.verified.append(rec)
        self.log(f"teacher CUDA graph captured + verified: {rec}")
        return g

    def _verify(self, g, h, U, y, s, amp, dt):
        """graph vs eager on the same inputs: forward outputs and dL_T/d(h, teacher params). Pass criterion: every
        tensor within REL_TOL (max-abs difference relative to the tensor's max-abs). Measured: forward outputs are
        bitwise equal; a few weight-gradient elements can differ by 1 fp16 ulp (cuBLAS may pick a different GEMM
        reduction order inside a capture), e.g. 7.6e-6 absolute on head.0.weight in one of three A0 chunks."""
        params = list(self._core().parameters())
        hv = h.detach().clone().requires_grad_(h.requires_grad)
        outs = {}
        for name, fn in (("eager", self._core()), ("graph", g)):
            with torch.autocast("cuda", dtype=dt, enabled=amp, cache_enabled=False):
                o = fn(hv, U, y, s)
            wrt = ([hv] if hv.requires_grad else []) + params
            gr = torch.autograd.grad(o[1], wrt, allow_unused=True)
            outs[name] = ([t.detach().clone() for t in o], [None if t is None else t.detach().clone() for t in gr])
        (oe, ge), (og, gg) = outs["eager"], outs["graph"]
        info = compare_tensors(oe + ge, og + gg)
        info["outputs_bitwise_equal"] = all(torch.equal(a, b) for a, b in zip(oe, og))
        return info["max_rel_diff"] <= self.REL_TOL and info["none_mismatch"] == 0, info

    REL_TOL = 1e-3


def compare_tensors(A: Sequence[Optional[torch.Tensor]], B: Sequence[Optional[torch.Tensor]]) -> dict:
    """max over pairs of max|a-b| / max|b| (0 for bitwise-equal pairs), #bitwise-equal pairs, #None mismatches."""
    worst, n_eq, n_none, n = 0.0, 0, 0, 0
    for a, b in zip(A, B):
        if a is None or b is None:
            n_none += int((a is None) != (b is None))
            continue
        n += 1
        if torch.equal(a, b):
            n_eq += 1
            continue
        d = float((a.float() - b.float()).abs().max())
        worst = max(worst, d / max(float(b.float().abs().max()), 1e-30))
    return dict(max_rel_diff=worst, n_bitwise_equal=n_eq, n_compared=n, none_mismatch=n_none)


class CoTeacher(nn.Module):
    """m_t = head_T( G(z_t) + Up(R_t) ). Stateless across chunks; tx is the FULL-sequence teacher input
    (B, N, >= in_dim) whose first in_dim columns are [x, dx] (stream / multiscale feats qualify as is)."""

    def __init__(self, hidden: int = 128, in_dim: int = 224, C: int = 64, K: int = 25, head_dim: int = 64,
                 gamma: float = 0.0, reader_off: bool = False):
        super().__init__()
        self.hidden, self.in_dim, self.C, self.K_cfg, self.head_dim = hidden, in_dim, C, K, head_dim
        self.gamma = float(gamma)
        self.reader_off = bool(reader_off)
        self.reader = FutureReader(in_dim + 1, C, dilations_for_K(K), hidden)
        self.K = self.reader.K
        assert self.K == K
        self.head = nn.Sequential(nn.Linear(hidden, head_dim), nn.GELU(), nn.Linear(head_dim, 2))
        self.graph_runner: Optional[TeacherGraphRunner] = None      # set by enable_graphs (training on CUDA)
        self.level_head: Optional[nn.Module] = None                 # enable_level_head(): look-ahead level head
        self.lambda_level = 0.0

    def enable_level_head(self, mid: int = 128, lambda_level: float = 1.0):
        """a level head on the teacher's h (past + future rows): softmax over level.py's 72-state lattice per target"""
        import level as LV
        self.level_head = nn.Sequential(nn.Linear(self.hidden, mid), nn.GELU(), nn.Linear(mid, 2 * LV.S))
        nn.init.normal_(self.level_head[-1].weight, std=0.01)
        nn.init.zeros_(self.level_head[-1].bias)
        self.lambda_level = float(lambda_level)
        return self.level_head

    def level_logits(self, z: torch.Tensor, tx: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
        """teacher level logits (B, T, 2*S) for rows c0..c1-1 (eager; evaluation)"""
        h = route_trunk(z, self.gamma).contiguous()
        if not self.reader_off:
            h = h + self.future(tx, c0, c1)
        return self.level_head(h)

    def arch(self) -> dict:
        return dict(hidden=self.hidden, in_dim=self.in_dim, C=self.C, K=self.K, head_dim=self.head_dim,
                    dilations=list(self.reader.dilations), gamma=self.gamma, reader_off=self.reader_off)

    def enable_graphs(self, cfg: "NL.LossCfg", lambda_corr: float = 0.15, log=None) -> TeacherGraphRunner:
        """attach a TeacherGraphRunner (call its precapture() before the first training forward)"""
        self.graph_runner = TeacherGraphRunner(self, teacher_loss_cfg(cfg, lambda_corr), log=log)
        return self.graph_runner

    def window(self, tx: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
        """[x, dx, valid] of rows c0+1 .. c1+K-1 (T+K-1 rows); rows >= N are zero rows with valid = 0."""
        B, N, _ = tx.shape
        T = c1 - c0
        hi = min(c1 + self.K, N)
        U = tx[:, c0 + 1: hi, : self.in_dim]
        U = torch.cat([U, U.new_ones(B, U.shape[1], 1)], dim=-1)
        need = T + self.K - 1 - U.shape[1]
        if need > 0:
            U = F.pad(U, (0, 0, 0, need))
        return U

    def future(self, tx: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
        """Up(R_t) for rows c0 .. c1-1."""
        return self.reader(self.window(tx, c0, c1))

    def forward(self, z: torch.Tensor, tx: torch.Tensor, c0: int, c1: int) -> torch.Tensor:
        """teacher output m (eager; evaluation and tests)"""
        assert z.shape[1] == c1 - c0, (z.shape, c0, c1)
        h = route_trunk(z, self.gamma).contiguous()      # no-op for the default arch (LayerNorm z); a time-major
        # GRU z (--no-out-norm) would otherwise give the eager GEMMs another layout than the graph's static buffer
        if not self.reader_off:
            h = h + self.future(tx, c0, c1)
        return self.head(h)

    def forward_with_loss(self, z, tx, c0: int, c1: int, y, s, cfg: "NL.LossCfg", lambda_corr: float = 0.15,
                          p_ref=None, learn_beta: float = 0.0):
        """training path: (m [detached], L_T, L_T level, L_T corr) for chunk [c0, c1); y, s = the chunk's hard
        targets and row multipliers. CUDA-graph runner when enabled and applicable, else the eager core.
        learn_beta > 0 adds the learnability penalty against p_ref (eager only)."""
        assert z.shape[1] == c1 - c0, (z.shape, c0, c1)
        h = route_trunk(z, self.gamma).contiguous()      # no-op for the default arch (LayerNorm z); a time-major
        # GRU z (--no-out-norm) would otherwise give the eager GEMMs another layout than the graph's static buffer
        U = self.window(tx, c0, c1)
        lam_rank = float(getattr(self, "lambda_rank", 0.0))
        if self.graph_runner is not None and learn_beta <= 0 and lam_rank <= 0 and self.level_head is None:
            return self.graph_runner(h, U, y, s)
        return _TeacherCore(None if self.reader_off else self.reader, self.head,
                            teacher_loss_cfg(cfg, lambda_corr, lam_rank), self.level_head,
                            self.lambda_level)(h, U, y, s, p_ref, learn_beta)


def build_teacher(model: "NL.ResConnectomeAuxiliaryGRU", ccfg: ColaCfg, seed: int) -> CoTeacher:
    """Teacher init from its own seed inside fork_rng(devices=[]): the global CPU RNG is restored afterwards and
    the CUDA generators are never touched (default_generator.manual_seed, NOT torch.manual_seed, which would also
    reseed CUDA), so the student's init, dropout masks and data order equal a train_member.py run with the same seed."""
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed) + int(ccfg.teacher_seed_offset))
        t = CoTeacher(hidden=model.hidden_dim, in_dim=2 * model.raw_input_dim, C=ccfg.channels, K=ccfg.K,
                      head_dim=ccfg.teacher_head_dim, gamma=ccfg.gamma, reader_off=ccfg.reader_off)
    return t


def probe_z_dtype(model: "NL.ResConnectomeAuxiliaryGRU", device, amp: bool = True, dtype=torch.float16) -> torch.dtype:
    """dtype of the backbone output z under the training autocast (float32 when out_norm's LayerNorm ends the
    backbone; float16 e.g. with --no-out-norm), for TeacherGraphRunner.precapture(h_dtype=...). A 2-row eval-mode
    no_grad forward inside fork_rng (CPU + the current CUDA device): no dropout draw, RNG states restored, the
    model's train/eval mode restored, no parameter or buffer touched."""
    device = torch.device(device)
    devs = [torch.cuda.current_device()] if device.type == "cuda" else []
    was = model.training
    try:
        with torch.random.fork_rng(devices=devs), torch.no_grad():
            model.eval()
            feats = NL.model_inputs_for(model, torch.zeros(1, 2, model.raw_input_dim, device=device))
            with torch.autocast(device.type, dtype=dtype, enabled=bool(amp)):
                z, _ = model.backbone(feats, model.zero_hidden(1, device))
    finally:
        model.train(was)
    return z.dtype


def teacher_inputs(model: "NL.ResConnectomeAuxiliaryGRU", X: torch.Tensor, feats: torch.Tensor) -> torch.Tensor:
    """Full-sequence teacher input whose first 224 columns are [x, dx]: the model feats for 'stream' and
    'multiscale' (both start with [x, dx]); built from X for 'raw_std' (feats == X there)."""
    if model.input_variant in ("stream", "multiscale"):
        return feats
    return xdx(X)


def xdx(X: torch.Tensor) -> torch.Tensor:
    dx = torch.zeros_like(X)
    dx[:, 1:] = X[:, 1:] - X[:, :-1]
    return torch.cat([X, dx], dim=-1)


# ------------------------------------------------------------------------------------------------ schedule
def alpha_at(step: int, ramp_steps: int, alpha_final: float) -> float:
    """1 at step 0, linear to alpha_final at step ramp_steps, held afterwards."""
    if ramp_steps <= 0 or step >= ramp_steps:
        return float(alpha_final)
    f = max(0, step) / float(ramp_steps)
    return 1.0 - (1.0 - float(alpha_final)) * f


# ------------------------------------------------------------------------------------------------ losses
def _wpearson_loss_vec(pred, tgt, w, eps):
    """0.5 * sum_j (1 - weighted Pearson(pred_j, tgt_j; w_j)), both targets at once (logging only)."""
    W = w.sum(dim=(0, 1)).clamp_min(eps)
    a = tgt - (w * tgt).sum(dim=(0, 1)) / W
    b = pred - (w * pred).sum(dim=(0, 1)) / W
    cov = (w * a * b).sum(dim=(0, 1))
    vp = (w * b * b).sum(dim=(0, 1))
    vy = (w * a * a).sum(dim=(0, 1))
    return (1.0 - cov / (torch.sqrt(vp * vy + eps) + eps)).mean()


def compute_loss_soft(pred, p_logits, delta, y, y_tgt, s, cfg: "NL.LossCfg", aux_mask=None, want_hard: bool = True):
    """NL.compute_loss with y_tgt as the level-MSE target and the Pearson target; all weights ((|yc|+floor)*s for
    the level, |yc|*s for the Pearson term) and the jump/delta aux terms use the HARD label y (the aux terms come
    from NL.compute_loss itself). Same op order as NL.compute_loss, so y_tgt = None (hard target) or
    y_tgt == clip(y) reproduces it bit for bit. Per-chunk normalisation only.
    Returns (total, parts): level/corr (soft: the terms that carry the gradient), jump/delta (hard);
    hard_total / hard_level / hard_corr = NL.compute_loss's total / level / corr on the hard label (detached; for
    logging, comparable with the control's train loss; the Pearson part is computed vectorised under no_grad when
    the target is soft)."""
    assert cfg.norm == "chunk", "CoLA supports norm='chunk' only"
    eps = cfg.eps
    yc = y.clamp(-2.0, 2.0)
    hard = y_tgt is None
    yt = yc if hard else y_tgt.clamp(-2.0, 2.0)
    m = s.unsqueeze(-1).to(pred.dtype)
    err = (pred - yt).square()
    w_mse = (yc.abs() + cfg.w_floor) * m
    den = w_mse.sum(dim=(0, 1)).clamp_min(eps)
    loss_level = 0.5 * ((w_mse[..., 0] * err[..., 0]).sum() / den[0] + (w_mse[..., 1] * err[..., 1]).sum() / den[1])
    _, hparts = NL.compute_loss(pred, p_logits, delta, y, s, replace(cfg, lambda_corr=0.0), None, aux_mask)
    loss_jump, loss_delta = hparts["jump"], hparts["delta"]
    zero = torch.zeros((), device=pred.device, dtype=torch.float32)
    loss_corr = zero
    if cfg.lambda_corr > 0:
        w_corr = yc.abs() * m
        cl = []
        for j in range(2):
            w = w_corr[..., j]
            W = w.sum().clamp_min(eps)
            yj, pj = yt[..., j], pred[..., j]
            ym = (w * yj).sum() / W
            pm = (w * pj).sum() / W
            yc_, pc_ = yj - ym, pj - pm
            cov = (w * pc_ * yc_).sum()
            vp = (w * pc_.square()).sum()
            vy = (w * yc_.square()).sum()
            cl.append(1.0 - cov / (torch.sqrt(vp * vy + eps) + eps))
        loss_corr = 0.5 * (cl[0] + cl[1])
    total = loss_level + cfg.lambda_jump * loss_jump + cfg.lambda_delta * loss_delta + cfg.lambda_corr * loss_corr
    parts = dict(level=loss_level, jump=loss_jump, delta=loss_delta, corr=loss_corr)
    if want_hard:
        if hard:
            parts.update(hard_total=total.detach(), hard_level=loss_level.detach(), hard_corr=loss_corr.detach())
        else:
            with torch.no_grad():
                hc = _wpearson_loss_vec(pred, yc, yc.abs() * m, eps) if cfg.lambda_corr > 0 else zero
                parts["hard_total"] = (hparts["level"] + cfg.lambda_jump * loss_jump + cfg.lambda_delta * loss_delta
                                       + cfg.lambda_corr * hc).detach()
                parts.update(hard_level=hparts["level"].detach(), hard_corr=hc.detach())
    return total, parts


def teacher_loss_cfg(cfg: "NL.LossCfg", lambda_corr: float = 0.15, lambda_rank: float = 0.0) -> "NL.LossCfg":
    """the teacher's loss: the student's cfg without aux heads; lambda_rank > 0 = quantile-map teacher (NL.rank_loss
    of its output m vs the hard y, the ordering the quantile map uses)."""
    assert cfg.norm == "chunk", "CoLA supports norm='chunk' only"
    return replace(cfg, lambda_jump=0.0, lambda_delta=0.0, lambda_corr=lambda_corr, lambda_rank=lambda_rank)


def teacher_loss(m, y, s, cfg: "NL.LossCfg", lambda_corr: float = 0.15):
    """level + lambda_corr * corr of NL.compute_loss for the teacher output m vs the HARD y (no aux heads)."""
    return NL.compute_loss(m, None, None, y, s, teacher_loss_cfg(cfg, lambda_corr))


def student_targets(Y_chunk: torch.Tensor, m: torch.Tensor, alpha: float) -> torch.Tensor:
    """yt = alpha*clip(y) + (1-alpha)*clip(sg(m)); alpha >= 1 returns clip(y) itself (the hard target)."""
    yc = Y_chunk.clamp(-2.0, 2.0)
    if alpha >= 1.0:
        return yc
    return alpha * yc + (1.0 - alpha) * m.detach().float().clamp(-2.0, 2.0)


def student_forward(model, feats_chunk, hs):
    """== model.forward_seq (same ops, same order, same dropout RNG use), plus z (out_norm output)."""
    z, nhs = model.backbone(feats_chunk, hs)
    y = model.head_direct(z)
    p = model.head_p(z)
    d = model.head_delta(z) if model.training else None
    return y, p, d, nhs, z


def cola_chunk_loss(model, teacher: CoTeacher, feats, tx, Y, s, aux_mask, c0: int, c1: int, hs, alpha: float,
                    cfg: "NL.LossCfg", teacher_lambda_corr: float = 0.15, learn_beta: float = 0.0):
    """One TBPTT chunk [c0, c1): student forward (hidden hs carried), teacher on the look-ahead window, L_S + L_T.
    feats / tx / Y / s / aux_mask are full-sequence tensors. Returns (loss, parts, next_hidden, outs).
    alpha >= 1: the student target is the hard label (L_S == NL.compute_loss bit for bit).
    learn_beta > 0: L_T += learn_beta * learnability_penalty(m, sg(student prediction))."""
    sl = slice(c0, c1)
    y, p_log, dlt, nhs, z = student_forward(model, feats[:, sl], hs)
    m, lt, lt_level, lt_corr = teacher.forward_with_loss(z, tx, c0, c1, Y[:, sl], s[:, sl], cfg, teacher_lambda_corr,
                                                         p_ref=y.detach() if learn_beta > 0 else None,
                                                         learn_beta=learn_beta)
    yt = None if alpha >= 1.0 else student_targets(Y[:, sl], m, alpha)
    ls, parts = compute_loss_soft(y, p_log, dlt, Y[:, sl], yt, s[:, sl], cfg,
                                  aux_mask[:, sl] if aux_mask is not None else None)
    parts = dict(parts, student=ls.detach(), teacher=lt.detach(), teacher_level=lt_level, teacher_corr=lt_corr)
    return ls + lt, parts, nhs, dict(y=y, m=m, z=z, ls=ls, lt=lt)


# ------------------------------------------------------------------------------------------------ evaluation
@torch.no_grad()
def predict_teacher_groups(model, teacher: CoTeacher, reader: "NL.SeqReader", groups: Sequence[int],
                           kind: str = "valid", batch: int = 32, chunk: int = 1000, device="cuda", log=None):
    """fp32 eval: stream the student backbone over `chunk`-row chunks (hidden carried; features with the exact
    solution arithmetic as NL.predict_groups), compute the teacher on each look-ahead window.
    Returns (PT teacher preds, PS raw-student preds from the same pass, Y, M)."""
    was_m, was_t = model.training, teacher.training
    model.eval()
    teacher.eval()
    n = len(groups)
    N = NL.SEQ_LEN
    PT = np.zeros((n, N, 2), np.float32)
    PS = np.zeros((n, N, 2), np.float32)
    Y = np.zeros((n, N, 2), np.float32)
    M = np.zeros((n, N), bool)
    loader = NL.BatchLoader(reader, [(kind, int(g)) for g in groups], batch, shuffle_seed=None, prefetch=1)
    prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    i0 = 0
    t0 = time.time()
    try:
        for b in loader:
            X = b["X"]
            B = X.shape[0]
            Xt = torch.from_numpy(X).to(device)
            v = model.input_variant
            ms_state = None
            if v == "stream":
                feats = NL.model_inputs(Xt, v, exact_ema=NL.ema_exact_np(X))
                tx = feats
            elif v == "raw_std":
                feats = NL.model_inputs(Xt, v)
                tx = xdx(Xt)
            else:                                  # multiscale: exact float64 features chunk by chunk
                feats = None
                tx = xdx(Xt)
            hs = model.zero_hidden(B, device)
            ot, os_ = [], []
            for c0 in range(0, N, chunk):
                c1 = min(c0 + chunk, N)
                if feats is None:
                    fc, ms_state = NL.multiscale_exact_np(X[:, c0:c1], model.ema_alphas, ms_state, return_state=True)
                    fc = torch.from_numpy(fc).to(device)
                else:
                    fc = feats[:, c0:c1]
                z, hs = model.backbone(fc, hs)
                os_.append(model.head_direct(z).float().cpu().numpy())
                ot.append(teacher(z, tx, c0, c1).float().cpu().numpy())
            PT[i0:i0 + B] = np.concatenate(ot, 1)
            PS[i0:i0 + B] = np.concatenate(os_, 1)
            Y[i0:i0 + B] = b["Y"]
            M[i0:i0 + B] = b["S"]
            i0 += B
            if log and (i0 == n or (i0 // B) % 10 == 0):
                log(f"  teacher predicted {i0}/{n} seqs ({time.time() - t0:.0f}s)")
            del Xt, feats, tx
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32
        model.train(was_m)
        teacher.train(was_t)
    return PT, PS, Y, M


def teacher_eval(model, teacher, reader, groups, batch: int, chunk: int, device, log=None) -> Tuple[dict, np.ndarray]:
    """Official WP of the teacher and of the raw (non-EMA) student from the same streaming pass."""
    t0 = time.time()
    PT, PS, Y, M = predict_teacher_groups(model, teacher, reader, groups, batch=batch, chunk=chunk, device=device, log=log)
    rt = NL.wp_official(Y, PT, M)
    rs = NL.wp_official(Y, PS, M)
    rec = dict(teacher_wp=rt["wp"], teacher_t0=rt["t0"], teacher_t1=rt["t1"], student_raw_wp=rs["wp"],
               student_raw_t0=rs["t0"], student_raw_t1=rs["t1"], teacher_eval_seconds=round(time.time() - t0, 1))
    return rec, PT


def n_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())
