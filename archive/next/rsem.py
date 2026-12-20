"""Regime-switching event model (RSEM): a discrete hidden regime that switches sharply, plus event heads for the
timing and the size of target jumps, on top of the highway-ResGRU backbone.

Facts it is built on (all verified on the 1873 valid sequences):
  * t0, t1 are integer ticks x a per-sequence unit (NL.UNITS), piecewise constant, and change ONLY on rows where
    a6 == -5.19934 (the "marker": an i0 quote change); on a marker row each target changes with p ~0.5-0.7.
  * The metric is, per target, a global Pearson correlation weighted by |clip(y)|. For a model with predictive
    distribution pi over tick values v, the prediction that maximises it is the |y|-tilted mean
        p* = E[|y| y | x] / E[|y| | x] = sum_s pi_s |v_s| v_s / sum_s pi_s |v_s|
    which is also the minimiser of the |y|-weighted MSE the toolkit trains with (NL.compute_loss).

Per row t (h_t = GRU output, m_t = marker, a_t = rows since the last marker):

  Regime filter (R states, exact forward algorithm of a sticky-switch HMM):
      prior_t = (1 - s_t) alpha_{t-1} + s_t q_t        s_t = sigmoid(w_s.[h_t, m_t] + b_s)  switch probability
      alpha_t = prior_t * exp(e_t) / Z_t               q_t = softmax(W_q [h_t, m_t])       where a switch lands
                                                       e_t = c tanh(W_e [h_t, m_t] / c)    bounded log-evidence
    alpha_t stays put (s_t ~ 0) until the evidence flips it, so the regime is a discrete memory that switches
    sharply instead of drifting. Unnormalised it is linear, beta_t = M_t beta_{t-1} with
    M_t = diag(exp e_t) [(1 - s_t) I + s_t q_t 1^T], and a chunk is filtered with a two-level scan (products inside
    blocks of L rows, sequential carry over the blocks): about L + T/L sequential steps instead of T.

  Heads on u_t = GELU(W [h_t, m_t, age_t]) modulated by the regime (FiLM: u_t (1 + alpha_t G) + alpha_t B):
      level   : logits over the 72-state (unit class, tick) lattice per target -> pi_t -> p_lat = tilted mean
      direct  : p_dir (plain regression on the same features)
      output  : p = sigmoid(kappa) p_lat + (1 - sigmoid(kappa)) p_dir   (kappa learned per target, starts at 0)
      change  : on marker rows, P(target k changes here)
      hazard  : P(the next change of target k comes within 10 / 50 / 250 rows)
      jump    : on change rows, the size of the jump in ticks (-6 .. +6, clamped)
Only p is used at inference (change / hazard / jump heads are training signals and are dropped at export).
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL
import lbf

S = lbf.S
HAZ_H = (10, 50, 250)
JUMP_K = 6                                   # jump classes -6..+6
NJ = 2 * JUMP_K + 1
AGE_NORM = math.log1p(5000.0)


# ----------------------------------------------------------------------------------------------- regime filter
class RegimeFilter(nn.Module):
    def __init__(self, in_dim: int, R: int = 6, block: int = 50, cap: float = 4.0, switch_bias: float = -4.0):
        super().__init__()
        self.R, self.block, self.cap = R, block, cap
        self.proj = nn.Linear(in_dim, 2 * R + 1)
        nn.init.normal_(self.proj.weight, std=0.02)
        nn.init.zeros_(self.proj.bias)
        with torch.no_grad():
            self.proj.bias[2 * R] = switch_bias                         # sticky start: P(switch) ~ 0.018 per row

    def zero_state(self, B: int, device) -> torch.Tensor:
        return torch.full((B, self.R), 1.0 / self.R, device=device)

    def params_of(self, x: torch.Tensor):
        z = self.proj(x)
        R = self.R
        e = self.cap * torch.tanh(z[..., :R] / self.cap)
        q = torch.softmax(z[..., R:2 * R], -1)
        s = torch.sigmoid(z[..., 2 * R])
        return e, q, s

    def forward(self, x: torch.Tensor, a0: torch.Tensor):
        """x (B,T,in) float32, a0 (B,R) normalised -> alpha (B,T,R), alpha_T (B,R), s (B,T)."""
        e, q, s = self.params_of(x)
        return scan_regime(e, q, s, a0, self.block) + (s,)


def scan_regime(e, q, s, a0, L: int = 50):
    """Two-level scan of alpha_t = norm(diag(exp e_t) [(1-s_t) alpha_{t-1} + s_t q_t]).  e,q (B,T,R), s (B,T)."""
    B, T, R = e.shape
    nb = (T + L - 1) // L
    pad = nb * L - T
    E = torch.exp(e - e.amax(-1, keepdim=True))                          # per-step scale is irrelevant (normalised)
    if pad:                                                              # identity steps: E = 1, s = 0
        E = F.pad(E, (0, 0, 0, pad), value=1.0)
        q = F.pad(q, (0, 0, 0, pad), value=1.0 / R)
        s = F.pad(s, (0, pad), value=0.0)
    E = E.reshape(B, nb, L, R)
    q = q.reshape(B, nb, L, R)
    s = s.reshape(B, nb, L)
    P = torch.eye(R, device=e.device, dtype=e.dtype).expand(B, nb, R, R)
    Ps = []
    for i in range(L):
        si = s[:, :, i, None, None]
        col = P.sum(-2, keepdim=True)                                    # 1^T P   (B,nb,1,R)
        Pn = (1.0 - si) * P + si * q[:, :, i, :, None] * col             # [(1-s)I + s q 1^T] P
        Pn = E[:, :, i, :, None] * Pn                                    # diag(exp e) ...
        Pn = Pn / Pn.sum((-2, -1), keepdim=True).clamp_min(1e-30)
        Ps.append(Pn)
        P = Pn
    Pst = torch.stack(Ps, 2)                                             # (B,nb,L,R,R): block-local products
    a = a0
    starts = []
    for n in range(nb):
        starts.append(a)
        a = torch.einsum("bij,bj->bi", Pst[:, n, -1], a)
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
    A0 = torch.stack(starts, 1)                                          # (B,nb,R) state entering each block
    alpha = torch.einsum("bnlij,bnj->bnli", Pst, A0)
    alpha = alpha / alpha.sum(-1, keepdim=True).clamp_min(1e-30)
    alpha = alpha.reshape(B, nb * L, R)[:, :T]
    return alpha, alpha[:, -1]


def scan_regime_ref(e, q, s, a0):
    """Sequential reference (tests only)."""
    a = a0
    out = []
    for t in range(e.shape[1]):
        pr = (1.0 - s[:, t, None]) * a + s[:, t, None] * q[:, t]
        a = pr * torch.exp(e[:, t])
        a = a / a.sum(-1, keepdim=True)
        out.append(a)
    return torch.stack(out, 1), a


# ----------------------------------------------------------------------------------------------- heads
class EventHeads(nn.Module):
    def __init__(self, in_dim: int, R: int, mid: int = 192, n_targets: int = 2):
        super().__init__()
        self.R, self.C, self.mid = R, n_targets, mid
        self.trunk = nn.Linear(in_dim, mid)
        if R > 0:
            self.film_g = nn.Parameter(torch.zeros(R, mid))
            self.film_b = nn.Parameter(torch.zeros(R, mid))
        self.level = nn.Linear(mid, n_targets * S)
        self.direct = nn.Linear(mid, n_targets)
        self.change = nn.Linear(mid, n_targets)
        self.hazard = nn.Linear(mid, n_targets * len(HAZ_H))
        self.jump = nn.Linear(mid, n_targets * NJ)
        self.kappa = nn.Parameter(torch.zeros(n_targets))
        nn.init.normal_(self.level.weight, std=0.01)
        nn.init.zeros_(self.level.bias)
        v = torch.from_numpy(lbf.STATE_V)
        self.register_buffer("absv_v", v.abs() * v)
        self.register_buffer("absv", v.abs())

    def forward(self, x: torch.Tensor, alpha: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        B, T = x.shape[:2]
        u = F.gelu(self.trunk(x))
        if self.R > 0:
            u = u * (1.0 + alpha @ self.film_g) + alpha @ self.film_b
        lg = self.level(u).view(B, T, self.C, S)
        logb = torch.log_softmax(lg, -1)
        b = logb.exp()
        p_lat = (b * self.absv_v).sum(-1) / ((b * self.absv).sum(-1) + 1e-6)
        p_dir = self.direct(u)
        k = torch.sigmoid(self.kappa)
        return dict(p=k * p_lat + (1.0 - k) * p_dir, p_lat=p_lat, p_dir=p_dir, logb=logb, change=self.change(u),
                    hazard=self.hazard(u).view(B, T, self.C, len(HAZ_H)), jump=self.jump(u).view(B, T, self.C, NJ))


# ----------------------------------------------------------------------------------------------- model
class RSEM(nn.Module):
    def __init__(self, hidden: int = 256, n_layers: int = 2, regimes: int = 6, head_mid: int = 192, block: int = 50,
                 dropout: float = 0.10):
        super().__init__()
        self.cfg = dict(hidden=hidden, n_layers=n_layers, regimes=regimes, head_mid=head_mid, block=block, dropout=dropout)
        self.bb = NL.ResConnectomeAuxiliaryGRU(hidden_dim=hidden, n_layers=n_layers, dropout=dropout)
        self.R = regimes
        self.regime = RegimeFilter(hidden + 1, regimes, block) if regimes > 0 else None
        self.heads = EventHeads(hidden + 2 + max(regimes, 0), max(regimes, 0), head_mid)

    def arch(self) -> dict:
        return dict(self.cfg)

    def zero_state(self, B: int, device):
        a = self.regime.zero_state(B, device) if self.regime is not None else torch.zeros(B, 0, device=device)
        last = torch.full((B,), -1e9, device=device)                     # row of the last marker (none yet)
        return self.bb.zero_hidden(B, device), a, last

    def forward_seq(self, feats: torch.Tensor, marker: torch.Tensor, state, t0: int):
        """feats (B,T,336) rows t0..t0+T-1, marker (B,T) float -> out dict, new state."""
        hs, a0, last0 = state
        h, nhs = self.bb.backbone(feats, hs)
        B, T = marker.shape
        idx = torch.arange(t0, t0 + T, device=marker.device, dtype=torch.float32)[None].expand(B, T)
        lastm = torch.cummax(torch.where(marker > 0.5, idx, torch.full_like(idx, -1e9)), dim=1).values
        lastm = torch.maximum(lastm, last0[:, None])
        age = (torch.log1p((idx - lastm).clamp(0, 5000.0)) / AGE_NORM)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            hf = h.float()
            mk = marker[..., None].float()
            if self.regime is not None:
                alpha, aT, s = self.regime(torch.cat([hf, mk], -1), a0)
            else:
                alpha, aT, s = None, a0, None
            x = torch.cat([hf, mk, age[..., None]] + ([alpha] if alpha is not None else []), -1)
            out = self.heads(x, alpha)
        out["alpha"], out["switch"] = alpha, s
        return out, (nhs, aT, lastm[:, -1])


def detach_state(st):
    hs, a, last = st
    return [h.detach() for h in hs], a.detach(), last.detach()


# ----------------------------------------------------------------------------------------------- labels + losses
def event_labels(Y: np.ndarray, cls: np.ndarray) -> Dict[str, np.ndarray]:
    """Y (B,T,2) hard targets, cls (B,) unit class (-1 unknown) -> per-row training labels (numpy):
    chg (B,T,2) target changed at t; haz (B,T,2,3) next change within h rows; haz_ok (B,T,2,3) not censored;
    jmp (B,T,2) jump class 0..NJ-1 (-1 where no change or unknown unit)."""
    B, T, C = Y.shape
    chg = np.zeros((B, T, C), bool)
    chg[:, 1:] = Y[:, 1:] != Y[:, :-1]
    t = np.arange(T)
    BIG = 10 ** 9
    cidx = np.where(chg, t[None, :, None], BIG)
    nxt_incl = np.minimum.accumulate(cidx[:, ::-1], axis=1)[:, ::-1]                  # first change at row >= t
    nxt = np.concatenate([nxt_incl[:, 1:], np.full((B, 1, C), BIG)], 1)                # first change at row > t
    dist = nxt - t[None, :, None]
    hz = np.array(HAZ_H)
    haz = dist[..., None] <= hz
    haz_ok = haz | ((t[None, :, None, None] + hz) <= T - 1)
    u = np.where(cls >= 0, np.asarray(NL.UNITS)[np.maximum(cls, 0)], np.nan)[:, None, None]
    d = np.zeros((B, T, C))
    d[:, 1:] = (Y[:, 1:] - Y[:, :-1])
    k = np.clip(np.round(d / u), -JUMP_K, JUMP_K)
    jmp = np.where(chg & np.isfinite(k), k + JUMP_K, -1).astype(np.int64)
    return dict(chg=chg, haz=haz, haz_ok=haz_ok, jmp=jmp)


def soft_lattice_targets(center: torch.Tensor, cls: torch.Tensor, sigma: float) -> torch.Tensor:
    """Distillation target over the S states: a Gaussian of width sigma ticks around a CONTINUOUS value (the
    teacher's soft label), restricted to the sequence's unit block. center (B,T,C) in target units, cls (B,) long.
    Unlike lbf.lattice_targets the centre is not rounded to a tick, so the head learns the teacher's belief, not y."""
    units = torch.as_tensor(NL.UNITS, dtype=torch.float32, device=center.device)
    Kmax = torch.as_tensor(lbf.KMAX, dtype=torch.float32, device=center.device)
    u = units[cls][:, None, None]
    K = Kmax[cls][:, None, None]
    k = torch.maximum(torch.minimum(center.float().clamp(-2.0, 2.0) / u, K), -K)
    st_unit = torch.as_tensor(lbf.STATE_UNIT, device=center.device)
    st_k = torch.as_tensor(lbf.STATE_K, dtype=torch.float32, device=center.device)
    inblock = (st_unit[None, :] == cls[:, None]).float()
    d = st_k[None, None, None, :] - k[..., None]
    q = torch.exp(-0.5 * (d / sigma) ** 2) * inblock[:, None, None, :]
    return q / q.sum(-1, keepdim=True).clamp_min(1e-12)


def _wmean(x, w):
    return (x * w).sum() / w.sum().clamp_min(1e-6)


def aux_losses(out, Ysl, srow, marker, cls_t, cls_ok, lab, sigma: float,
               ce_center: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
    """Weighted losses of the event heads on one chunk (all float32). srow (B,T) row multiplier.
    ce_center: the teacher's soft label (B,T,C) -> lattice CE against soft_lattice_targets(ce_center); None -> hard y."""
    q = lbf.lattice_targets(Ysl, cls_t, sigma) if ce_center is None else soft_lattice_targets(ce_center, cls_t, sigma)
    wce = (Ysl.clamp(-2, 2).abs() + 0.1) * (srow * cls_ok[:, None].float())[..., None]
    ce = lbf.lattice_ce(out["logb"], q, wce)
    w2 = srow[..., None].expand_as(lab["chg"]).float()
    mk = marker[..., None].expand_as(w2)
    chg = _wmean(F.binary_cross_entropy_with_logits(out["change"], lab["chg"].float(), reduction="none"), w2 * mk)
    hw = (w2[..., None] * lab["haz_ok"].float())
    haz = _wmean(F.binary_cross_entropy_with_logits(out["hazard"], lab["haz"].float(), reduction="none"), hw)
    jm = lab["jmp"]
    jw = w2 * (jm >= 0).float()
    jl = F.cross_entropy(out["jump"].reshape(-1, NJ), jm.clamp_min(0).reshape(-1), reduction="none").view_as(jw)
    jmp = _wmean(jl, jw)
    zero = torch.zeros((), device=Ysl.device)
    ent, sw, bal = zero, zero, zero
    if out["alpha"] is not None:
        al = out["alpha"]
        ent = -(al * torch.log(al.clamp_min(1e-12))).sum(-1).mean()            # per row: sharp (discrete) regimes
        sw = (1.0 - (al[:, 1:] * al[:, :-1]).sum(-1)).mean()                  # few switches (sticky)
        use = al.mean((0, 1))                                                 # batch usage: all regimes in play
        bal = (use * torch.log(use.clamp_min(1e-12) * al.shape[-1])).sum()   # KL(usage || uniform)
    return dict(ce=ce, chg=chg, haz=haz, jmp=jmp, ent=ent, sw=sw, bal=bal)
