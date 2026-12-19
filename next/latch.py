"""Lattice Latch: a GRU whose own output is a tick staircase -- flat between change markers, exact tick jumps.

Architecture (per target, per row t; the latch state rides in the hidden-state list, carried across TBPTT chunks):
  backbone : the 2xH highway GRU (unchanged)                                   -> h_t
  heads    : mean head mu_t (the regular continuous output; its losses are unchanged)
             level head (level.LevelGRU): logits over the 72-state (tick class, tick level) lattice -> q_t
             jump head  J_t: log-probs of the tick change Delta in {-D..D} at a change-marker row (supervised)
             gate head  theta_t: log revision cost (+ a learned per-target offset theta0)
  class    : c_t = argmax of the CUMULATIVE level-head block mass (causal); a class change forces a re-commit
  decision : Bayes risk under the staircase loss's own weights w(v) = |v|^gamma + floor:
     m_t = sum_k q_t(k) w(v_k) v_k / W_t ,  W_t = sum_k q_t(k) w(v_k)      (weighted posterior mean)
     cand_t = the lattice level nearest m_t
     no marker, committed level k : revise to cand_t iff
          G_t(k) = [ log( W_t ((v_k - m_t)^2 - (v_cand - m_t)^2) + eps ) - theta_t ] / tau  >  0
          (the expected weighted loss saved by revising beats a learned cost)
     marker row (a6 sentinel: some target changed here) : posterior pi(i | k) ~ J_t(i - k) * q_t(i)^kappa_c over
          i in k-D..k+D; commit the level nearest its weighted mean (the step lands within D ticks of k)
     forced commit to cand_t : the first row of a sequence and rows where the class changes
  output   : yhat_t = v(k_t), exactly on the lattice and flat between commits (eval: model.output_mode = "stair")

Training, fully parallel over the chunk (no per-row python loop):
  hard pass : every row defines a map f_t: level -> level over the 33 padded levels; k_t = (f_t o ... o f_0)(k_in)
              by a Hillis-Steele prefix composition of the maps (ceil(log2 T) gathers), exact.
  soft pass : s_t = (1 - rho_t) s_{t-1} + rho_t mtil_t ; rho = 1 at forced/marker rows, elsewhere
              rho = hard_revise + sigmoid(G) - sigmoid(G).detach() with G at the HARD previous level (Skip-RNN-style
              straight-through gate); mtil = m_t, or the marker posterior's mean at the hard previous level.
              Two-level scalar scan (~2 sqrt(T) sequential steps).
  output    : yhat = hard + s - s.detach() : the forward value is exactly the staircase; gradients reach the level
              head (through every commit's continuous mean, over the whole dwell it governs), the jump head, kappa,
              and the gate (through the counterfactual "revise here" derivative m_t - s_{t-1}).
  loss      : (LossCfg.lambda_stair > 0 or lambda_jumpk > 0), added to the regular mean-head loss
     ramp * lambda_stair * [ sum (|y|+fl)(yhat - y)^2 / sum(|y|+fl) + stair_corr * (1 - wPearson(yhat, y; |y|)) ]
     + lambda_jumpk * CE(J_t, true tick change) on marker rows
     + ramp * lam_rev * (mean revision probability on rows without a marker)
     lam_rev is a Lagrange multiplier updated by dual ascent so the HARD revision rate on rows without a marker
     settles at latch_rate (default 0.02): flatness is a constraint, not a hand-tuned penalty.

Measured before building (2026-11-05, CPU, LB-best on H): rounding the mean to ticks keeps the score (0.674) but is only
70% flat and never reaches peaks (exact-peak 0.025); MAP-level decoders reach peaks (0.15-0.25) at target-like flatness
but score 0.45-0.64. Both decoders were bolted onto heads trained per row; here the staircase itself is trained.
"""
from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL
import level as LV
import lbf

NC = 4                                   # tick-unit classes
KPAD = LV.KPAD                           # 33 = 2 * max(KMAX) + 1 padded levels per class
KMAX = lbf.KMAX
BLOCK_START = LV.BLOCK_START
NEG = -1e4
EPS_R = 1e-4                             # floor inside log(risk saved)
THETA0 = 0.05                            # initial revision cost (risk units)
BAND = 4                                 # jump kernel half-width (ticks)
TAU_GAIN = 30.0                          # learned gate thresholds: parameter = logit(tau) / TAU_GAIN
LAM0 = 0.0                               # initial revision price (dual variable)
LAM_MAX = 100.0
START = NL.WARMUP + 1

_STATE = dict(lam=LAM0, step=0, mon=[])  # dual variable / step counter / monitor (one training process)


# ----------------------------------------------------------------------------------------------- tables
def _tables():
    idx = torch.zeros(NC, KPAD, dtype=torch.long)
    valid = torch.zeros(NC, KPAD, dtype=torch.bool)
    val = torch.zeros(NC, KPAD, dtype=torch.float32)
    for c in range(NC):
        n = 2 * KMAX[c] + 1
        st = BLOCK_START[c]
        idx[c, :n] = torch.arange(st, st + n)
        valid[c, :n] = True
        val[c, :n] = torch.from_numpy(np.asarray(lbf.STATE_V[st:st + n], np.float32))
    return idx, valid, val


def _jump_prior(band: int) -> torch.Tensor:
    """initial log-probs of the tick change at a marker row: stay 0.5, +-1 0.2 each, then x0.15 per tick."""
    d = torch.arange(-band, band + 1).abs().float()
    p = torch.where(d == 0, torch.tensor(0.5), 0.2 * 0.15 ** (d - 1).clamp_min(0))
    return torch.log(p / p.sum())


def marker_of(feats: torch.Tensor) -> torch.Tensor:
    """model input (B,T,F) -> (B,T) bool change marker (the first 112 input columns are the raw row for every variant)."""
    return (feats[..., lbf.A6_COL].float() - lbf.MARKER_VALUE).abs() < lbf.MARKER_TOL


# ----------------------------------------------------------------------------------------------- model
class LatchGRU(LV.LevelGRU):
    def __init__(self, *args, level_mid: int = 128, latch_mid: int = 64, band: int = BAND, gamma: float = 1.0,
                 w_floor: float = 0.1, tau: float = 0.5, **kw):
        super().__init__(*args, level_mid=level_mid, **kw)
        self.latch_mid, self.band = int(latch_mid), int(band)
        nd = 2 * self.band + 1
        Hd = self.hidden_dim
        self.head_jump = nn.Sequential(nn.Linear(Hd, latch_mid), nn.GELU(), nn.Linear(latch_mid, 2 * nd))
        self.head_gate = nn.Sequential(nn.Linear(Hd, latch_mid), nn.GELU(), nn.Linear(latch_mid, 2))
        nn.init.normal_(self.head_jump[-1].weight, std=0.01)
        with torch.no_grad():
            self.head_jump[-1].bias.copy_(_jump_prior(self.band).repeat(2))
        nn.init.normal_(self.head_gate[-1].weight, std=0.01)
        nn.init.zeros_(self.head_gate[-1].bias)
        self.theta0 = nn.Parameter(torch.full((2,), math.log(THETA0)))
        self.log_kappa_m = nn.Parameter(torch.zeros(NC))
        # learnable per-class confidence-gate threshold tau_c = sigmoid(TAU_GAIN * conf_tau_logit[c]) (used with conf_learn);
        # checkpoints from before it existed load with this default (load_latch_checkpoint / remap_optimizer_state)
        # stored divided by TAU_GAIN: the fine-tune's AdamW step (lr 1e-4) then moves the logit TAU_GAIN times faster,
        # enough for a threshold to travel within a few epochs (unscaled it moved ~0.015 per epoch)
        self.conf_tau_logit = nn.Parameter(torch.full((NC,), math.log(0.2 / 0.8) / TAU_GAIN))
        self.register_buffer("latch_cfg", torch.tensor([float(band), 1.0, 0.1, 0.5], dtype=torch.float32))
        idx, valid, val = _tables()
        self.register_buffer("lt_idx", idx, persistent=False)
        self.register_buffer("lt_valid", valid, persistent=False)
        self.register_buffer("lt_val", val, persistent=False)
        self.register_buffer("lt_w", torch.zeros(NC, KPAD), persistent=False)
        self.register_buffer("lt_unit", torch.tensor(np.asarray(NL.UNITS, np.float32)), persistent=False)
        self.output_mode = "mean"                          # eval output: "mean" (mu) or "stair" (the latch)
        self.detach_backbone = False                       # training: staircase gradients stop at the GRU (the
        self.set_latch_cfg(gamma=gamma, w_floor=w_floor, tau=tau)   # level/jump/gate heads still learn them)
        self.conf_tau, self.conf_keep, self.conf_big = None, None, 1.0   # confidence-gated big commits (decoding;
        self.conf_train, self.conf_soft = False, 0.05                    # conf_train: also in training, soft gate)
        self.conf_learn, self.conf_keep_frac = False, None    # learned per-class tau (conf_tau_logit); keep = frac * tau
        self.conf_grad_head = False                           # False: the gate's gradient stops at the level head's
                                                              # probabilities (the head stays CE-calibrated)

    def conf_taus(self) -> torch.Tensor:
        """learned per-class gate thresholds tau_c (NC,)."""
        return torch.sigmoid(TAU_GAIN * self.conf_tau_logit.float())

    def gate_active(self) -> bool:
        return (self.conf_tau is not None or self.conf_learn) and (not self.training or self.conf_train)

    def set_latch_cfg(self, gamma: Optional[float] = None, w_floor: Optional[float] = None, tau: Optional[float] = None):
        """decision hyper-parameters (not learned); stored in the persistent buffer latch_cfg."""
        c = self.latch_cfg.detach().cpu().tolist()
        if gamma is not None:
            c[1] = float(gamma)
        if w_floor is not None:
            c[2] = float(w_floor)
        if tau is not None:
            c[3] = float(tau)
        assert c[3] > 0 and c[2] >= 0 and c[1] >= 0, c
        with torch.no_grad():
            self.latch_cfg.copy_(torch.tensor(c, dtype=torch.float32))
            w = self.lt_val.abs().pow(c[1]) + c[2]
            self.lt_w.copy_(torch.where(self.lt_valid, w, torch.zeros_like(w)))
        self.gamma, self.w_floor, self.tau = c[1], c[2], c[3]

    def _load_from_state_dict(self, state_dict, prefix, *args, **kw):
        super()._load_from_state_dict(state_dict, prefix, *args, **kw)
        if prefix + "latch_cfg" in state_dict:             # keep the python copies and lt_w in sync after a load
            c = state_dict[prefix + "latch_cfg"].detach().cpu().tolist()
            self.set_latch_cfg(gamma=c[1], w_floor=c[2], tau=c[3])

    def latch_config(self) -> dict:
        return dict(band=self.band, gamma=self.gamma, w_floor=self.w_floor, tau=self.tau, latch_mid=self.latch_mid,
                    level_mid=self.level_mid)

    def zero_latch(self, B: int, device):
        return [torch.full((B, 2), -1.0, device=device),       # committed level index (-1: nothing committed yet)
                torch.zeros(B, 2, device=device),              # soft value carry
                torch.zeros(B, NC, device=device)]             # cumulative class evidence

    def zero_hidden(self, B: int, device):
        return super().zero_hidden(B, device) + self.zero_latch(B, device)

    def forward_seq(self, feats, hs):
        nl = self.n_layers
        h, nhs = self.backbone(feats, hs[:nl])
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        logits = self.head_level(h)
        LV.LAST["logits"] = logits
        state = list(hs[nl:]) if len(hs) > nl else None
        if self.training or self.output_mode == "stair":
            if state is None:
                state = self.zero_latch(h.shape[0], h.device)
            if self.detach_backbone and self.training:     # same values; the staircase loss reaches only the heads
                hd = h.detach()
                out = latch_scan(self, self.head_level(hd), self.head_jump(hd), self.head_gate(hd), marker_of(feats), state)
            else:
                out = latch_scan(self, logits, self.head_jump(h), self.head_gate(h), marker_of(feats), state)
            LV.LAST["latch"] = out
            nhs = list(nhs) + out["state"]
            if not self.training:
                y = out["hard"].to(y.dtype)
        else:
            LV.LAST.pop("latch", None)
            if state is not None:
                nhs = list(nhs) + state
        return y, p, d, nhs


def latch_from_level(model: LV.LevelGRU, latch_mid: int = 64, band: int = BAND, gamma: float = 1.0,
                     w_floor: float = 0.1, tau: float = 0.5) -> LatchGRU:
    """Copy a loaded LevelGRU (base + level head) into a LatchGRU; the latch heads start fresh."""
    if type(model) is not LV.LevelGRU:
        raise SystemExit(f"the latch needs the softmax level head (level.LevelGRU), got {type(model).__name__}")
    m = LatchGRU(**model.arch(), level_mid=model.level_mid, latch_mid=latch_mid, band=band, gamma=gamma,
                 w_floor=w_floor, tau=tau)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    new = ("head_jump.", "head_gate.", "theta0", "log_kappa_m", "latch_cfg") + NEW_PARAMS
    assert not unexpected and all(k.startswith(new) for k in missing), (missing, unexpected)
    m.set_latch_cfg(gamma=gamma, w_floor=w_floor, tau=tau)    # load_state_dict(strict=False) left the defaults
    return m


def has_latch(path) -> bool:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", {}) if isinstance(ck, dict) else {}
    return "latch_cfg" in sd


def load_latch_checkpoint(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """-> (LatchGRU, ckpt, meta); EMA shadow applied in parameters() order (same class -> same order)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    arch = {k: v for k, v in ck["arch"].items() if k in NL._ARCH_KEYS}
    arch["dropout"] = dropout
    band, gamma, wfl, tau = sd["latch_cfg"].tolist()
    m = LatchGRU(**arch, level_mid=sd["head_level.0.weight"].shape[0], latch_mid=sd["head_gate.0.weight"].shape[0],
                 band=int(round(band)), gamma=gamma, w_floor=wfl, tau=tau)
    res = m.load_state_dict(sd, strict=False)
    new_params = [k for k in res.missing_keys if k in NEW_PARAMS]
    assert not res.unexpected_keys and sorted(new_params) == sorted(res.missing_keys), (res.missing_keys, res.unexpected_keys)
    used = "raw"
    if weights in ("ema", "auto") and "ema_state_dict" in ck:
        shadow = ck["ema_state_dict"]["shadow"]
        named = dict(m.named_parameters())
        saved = [n for n in named if n in sd]               # the saved model's parameter order (new params absent)
        assert len(saved) == len(shadow), (len(saved), len(shadow))
        with torch.no_grad():
            for n, s_ in zip(saved, shadow):
                named[n].copy_(s_)
        used = "ema"
    elif weights == "ema":
        raise ValueError(f"{path} has no ema_state_dict")
    meta = dict(path=str(path), md5=NL.md5_file(path), format="next+latch", weights_used=used, arch=arch,
                latch=m.latch_config(), epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                has_optimizer="optimizer_state_dict" in ck, cal_alpha=[1.0, 1.0], cal_beta=[0.0, 0.0],
                new_params=new_params)
    return m.to(device), ck, meta


NEW_PARAMS = ("conf_tau_logit",)                             # parameters added after the first latch checkpoints


def remap_optimizer_state(opt_sd: dict, model: nn.Module, saved_keys) -> dict:
    """AdamW state saved for a model without the NEW_PARAMS -> state for this model (new parameters start empty,
    every other parameter keeps its moments)."""
    names = [n for n, _ in model.named_parameters()]
    old = [n for n in names if n in saved_keys]
    if len(old) == len(names):
        return opt_sd
    assert len(opt_sd["param_groups"]) == 1 and len(opt_sd["param_groups"][0]["params"]) == len(old), \
        (len(opt_sd["param_groups"][0]["params"]), len(old))
    pos = {n: i for i, n in enumerate(names)}
    old_ids = opt_sd["param_groups"][0]["params"]
    state = {pos[n]: opt_sd["state"][old_ids[i]] for i, n in enumerate(old) if old_ids[i] in opt_sd["state"]}
    groups = [dict(opt_sd["param_groups"][0], params=list(range(len(names))))]
    return dict(state=state, param_groups=groups)


def strip_to_base(path, out_path, weights: str = "auto") -> Path:
    """Write the regular model (backbone + mean head, EMA applied) of a latch checkpoint as a plain toolkit
    checkpoint, loadable by NL.load_checkpoint / the packagers (only the mean output ships)."""
    m, ck, meta = load_latch_checkpoint(path, weights=weights)
    base = NL.ResConnectomeAuxiliaryGRU(**meta["arch"])
    bsd = base.state_dict()
    sd = {k: v for k, v in m.state_dict().items() if k in bsd}
    base.load_state_dict(sd, strict=True)
    out = NL.assert_safe_output(Path(out_path))
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model_state_dict={k: v.detach().cpu() for k, v in base.state_dict().items()}, arch=base.arch(),
                    epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                    source=dict(path=str(path), md5=meta["md5"], weights_used=meta["weights_used"],
                                note="latch heads stripped; EMA weights stored as the raw weights")), str(out))
    return out


# ----------------------------------------------------------------------------------------------- scans
def compose_prefix(f: torch.Tensor) -> torch.Tensor:
    """f (..., T, K) long: per-row maps level -> level. -> M with M[..., t, :] = f_t o f_{t-1} o ... o f_0
    (Hillis-Steele inclusive scan, ceil(log2 T) rounds)."""
    T = f.shape[-2]
    M = f
    d = 1
    while d < T:
        M = torch.cat([M[..., :d, :], torch.gather(M[..., d:, :], -1, M[..., :-d, :])], -2)
        d *= 2
    return M


def scalar_scan(a: torch.Tensor, b: torch.Tensor, x0: torch.Tensor, L: int = 32) -> torch.Tensor:
    """x_t = a_t x_{t-1} + b_t over dim 1. a, b (B,T,C), x0 (B,C) -> x (B,T,C). Two-level scan: L in-block steps
    batched over all blocks, then T/L carries; .unbind() keeps the backward cheap (no per-step slice grads)."""
    B, T, C = a.shape
    nb = -(-T // L)
    pad = nb * L - T
    if pad:
        a = torch.cat([a, a.new_ones(B, pad, C)], 1)
        b = torch.cat([b, b.new_zeros(B, pad, C)], 1)
    a4 = a.reshape(B, nb, L, C).unbind(2)
    b4 = b.reshape(B, nb, L, C).unbind(2)
    p = a.new_ones(B, nb, C)
    x = a.new_zeros(B, nb, C)
    Ps, Xs = [], []
    for aj, bj in zip(a4, b4):
        p = p * aj
        x = x * aj + bj
        Ps.append(p)
        Xs.append(x)
    P = torch.stack(Ps, 2)                                  # (B, nb, L, C)
    X = torch.stack(Xs, 2)
    carries = []
    c = x0
    for pl, xl in zip(P[:, :, -1].unbind(1), X[:, :, -1].unbind(1)):
        carries.append(c)
        c = pl * c + xl
    Cb = torch.stack(carries, 1)                            # (B, nb, C)
    out = X + P * Cb[:, :, None, :]
    return out.reshape(B, nb * L, C)[:, :T]


def marker_band(lq: torch.Tensor, lJ: torch.Tensor, kap: torch.Tensor, V: torch.Tensor, Wv: torch.Tensor,
                ok: torch.Tensor, k_src: torch.Tensor, band: int, want_mode: bool = False):
    """Marker-row posterior pi(i | k) ~ J(i - k) q(i)^kap over i in k-band..k+band (valid levels only).
    lq (N,2,K) within-class log-probs, lJ (N,2,ND) jump log-probs, kap (N,), V / Wv (N,K) level values / weights,
    ok (N,K) valid levels, k_src (N,2,P) long committed levels to evaluate.
    -> (new level (N,2,P) nearest the posterior's weighted mean, that mean (N,2,P))."""
    N, C, P = k_src.shape
    K = lq.shape[-1]
    off = torch.arange(-band, band + 1, device=lq.device)
    i = k_src[..., None] + off                                          # (N,2,P,ND)
    ic = i.clamp(0, K - 1)
    flat = ic.reshape(N, C, -1)
    okb = ok[:, None, :].expand(N, C, K)
    valid = (i >= 0) & (i < K) & okb.gather(-1, flat).reshape(i.shape)
    lq_g = lq.gather(-1, flat).reshape(i.shape)
    V_g = V[:, None, :].expand(N, C, K).gather(-1, flat).reshape(i.shape)
    W_g = Wv[:, None, :].expand(N, C, K).gather(-1, flat).reshape(i.shape)
    score = lJ[:, :, None, :] + kap[:, None, None, None] * lq_g
    score = score.masked_fill(~valid, NEG)
    pi = torch.softmax(score, -1)
    pw = pi * W_g
    mm = (pw * V_g).sum(-1) / pw.sum(-1).clamp_min(1e-8)                # (N,2,P)
    dist = (V[:, None, None, :] - mm[..., None]).abs()
    dist = dist.masked_fill(~ok[:, None, None, :], float("inf"))        # (N,2,P,K)
    if want_mode:                                                       # most likely level of the posterior + its mass
        pmax, j = pi.max(-1)
        return dist.argmin(-1), mm, ic.gather(-1, j[..., None]).squeeze(-1), pmax
    return dist.argmin(-1), mm


def latch_scan(model: LatchGRU, logits: torch.Tensor, jump_out: torch.Tensor, gate_out: torch.Tensor,
               mk: torch.Tensor, state, acc: Optional[dict] = None):
    """One chunk of the latch. logits (B,T,2*72), jump_out (B,T,2*ND), gate_out (B,T,2), mk (B,T) bool,
    state [k_in (B,2), s_in (B,2), cev_in (B,NC)]. Returns a dict (see the end) with 'state' for the next chunk.
    acc (decoding only, with model.conf_tau): {'rho': decay, 'state': (B,2,K) or None} -- the confidence gate then
    uses the hold-accumulated posterior softmax(sum_s rho^(t-s) log q_s) over the rows since the last marker / forced
    commit instead of the single row's q; the new accumulator is returned in out['acc_state']."""
    B, T, _ = logits.shape
    dev = logits.device
    K, band = KPAD, model.band
    nd = 2 * band + 1
    k_in, s_in, cev_in = state
    with torch.autocast(device_type=dev.type, enabled=False):
        lp = torch.log_softmax(logits.float().reshape(B, T, 2, LV.S), -1)
        # per-class blocks padded to K with NEG (slices + pad: a cheap backward; an index table with repeated padding
        # indices would scatter-add onto one element per row in the backward)
        blk = torch.stack([F.pad(lp[..., BLOCK_START[c]:BLOCK_START[c] + 2 * KMAX[c] + 1],
                                 (0, K - 2 * KMAX[c] - 1), value=NEG) for c in range(NC)], 3)   # (B,T,2,NC,K)
        lmass = torch.logsumexp(blk, -1)                                          # (B,T,2,NC)
        cev = cev_in.float()[:, None, :] + torch.cumsum(lmass.detach().sum(2), 1)  # (B,T,NC) causal class evidence
        cls = cev.argmax(-1)                                                      # (B,T)
        started = k_in[:, 0] >= 0
        cls0 = torch.where(started, cev_in.argmax(-1), torch.full_like(cls[:, 0], -1))
        forced = cls != torch.cat([cls0[:, None], cls[:, :-1]], 1)                # (B,T)
        lq_all = blk - lmass[..., None]
        lq = lq_all.gather(3, cls[:, :, None, None, None].expand(B, T, 2, 1, K)).squeeze(3)   # (B,T,2,K)
        Vb, Wb, okb = model.lt_val[cls], model.lt_w[cls], model.lt_valid[cls]     # (B,T,K)
        V4, W4, ok4 = Vb[:, :, None, :], Wb[:, :, None, :], okb[:, :, None, :]
        q = lq.exp() * ok4
        qw = q * W4
        Wq = qw.sum(-1).clamp_min(1e-8)                                           # (B,T,2)
        m = (qw * V4).sum(-1) / Wq                                                # (B,T,2) weighted posterior mean
        Vx = V4.expand(B, T, 2, K)
        cand = (Vx - m[..., None]).abs().masked_fill(~ok4, float("inf")).argmin(-1)   # (B,T,2)
        vc = Vx.gather(-1, cand[..., None]).squeeze(-1)
        theta = model.theta0.float() + gate_out.float().reshape(B, T, 2)
        lJ = torch.log_softmax(jump_out.float().reshape(B, T, 2, nd), -1)
        kap = model.log_kappa_m.float().exp()[cls]                                # (B,T)
        # confidence gate threshold per row: learned per class (conf_learn, with gradient) or fixed (conf_tau)
        tau_row = None
        if model.gate_active():
            if model.conf_learn:
                tau_row = model.conf_taus()[cls][..., None]                                   # (B,T,1)
            else:
                tau_row = torch.full((B, T, 1), float(model.conf_tau), device=dev)
        # ---------------------------------------------------------------- hard pass: maps + prefix composition
        with torch.no_grad():
            dR = Wq[..., None] * ((Vx - m[..., None]) ** 2 - (vc - m)[..., None] ** 2)
            G = (torch.log(dR.clamp_min(0) + EPS_R) - theta[..., None]) / model.tau
            kk = torch.arange(K, device=dev).expand(B, T, 2, K)
            # confidence-gated commit to big levels (decoding only; off unless model.conf_tau is set, never in training):
            # a row whose most likely level carries >= conf_tau of the head's mass, is big (|v| >= conf_big) and lies
            # further out than the weighted-mean level commits to that level; with conf_keep, a big committed level is
            # held while the head still gives it >= conf_keep. Marker rows gate on the jump posterior's most likely level.
            conf = tau_row.detach() if tau_row is not None else None                 # (B,T,1)
            big = float(model.conf_big)
            keep = None
            if conf is not None:
                keep = conf * model.conf_keep_frac if model.conf_keep_frac is not None else model.conf_keep
            gate = None
            acc_state = None
            if conf is not None:
                qd = q.detach()
                if acc is not None:                                               # evidence summed over the hold so far
                    a_ = (float(acc["rho"]) * (~(mk | forced)).float())[:, :, None].expand(B, T, 2 * K)
                    lqv = lq.detach().masked_fill(~ok4, NEG).reshape(B, T, 2 * K)
                    x0 = acc.get("state")
                    x0 = torch.zeros(B, 2 * K, device=dev) if x0 is None else x0.reshape(B, 2 * K)
                    Acc = scalar_scan(a_.contiguous(), lqv, x0).reshape(B, T, 2, K)
                    acc_state = Acc[:, -1]
                    qd = torch.softmax(Acc.masked_fill(~ok4, -float("inf")), -1)
                pmax, kmap = qd.max(-1)                                           # (B,T,2)
                vmap = Vx.gather(-1, kmap[..., None]).squeeze(-1)
                gate = (pmax >= conf) & (vmap.abs() >= big) & (vmap.abs() > vc.abs())
                cand_h = torch.where(gate, kmap, cand)
            else:
                cand_h = cand
            cx = cand_h[..., None].expand(B, T, 2, K)
            revise = (G > 0) & ok4
            if gate is not None:
                revise = revise | gate[..., None]                                 # confident big level: commit now
                if keep is not None:                                              # hold a big level the head still backs
                    hold = (Vx.abs() >= big) & (qd >= (keep[..., None] if torch.is_tensor(keep) else keep))
                    revise = revise & ~(hold & ~gate[..., None])
            f = torch.where(revise, cx, kk)
            f = torch.where(ok4, f, cx)                                           # invalid states -> cand
            rows = mk.reshape(-1).nonzero(as_tuple=True)[0]
            if rows.numel():
                ff = f.reshape(B * T, 2, K).clone()
                ksrc = torch.arange(K, device=dev).expand(rows.numel(), 2, K)
                mb = marker_band(lq.detach().reshape(B * T, 2, K)[rows], lJ.detach().reshape(B * T, 2, nd)[rows],
                                 kap.detach().reshape(-1)[rows], Vb.reshape(B * T, K)[rows],
                                 Wb.reshape(B * T, K)[rows], okb.reshape(B * T, K)[rows], ksrc, band, want_mode=gate is not None)
                knew = mb[0]
                if gate is not None:
                    Vr = Vb.reshape(B * T, K)[rows][:, None, :].expand(-1, 2, K)
                    vmode, vnew = Vr.gather(-1, mb[2]), Vr.gather(-1, knew)
                    tau_m = conf.reshape(B * T)[rows][:, None, None]
                    knew = torch.where((mb[3] >= tau_m) & (vmode.abs() >= big) & (vmode.abs() > vnew.abs()), mb[2], knew)
                okr = okb.reshape(B * T, K)[rows][:, None, :].expand(-1, 2, K)
                candr = cand_h.reshape(B * T, 2)[rows][..., None].expand(-1, 2, K)
                ff[rows] = torch.where(okr, knew, candr)
                f = ff.reshape(B, T, 2, K)
            f = torch.where(forced[:, :, None, None], cx, f)
            Mp = compose_prefix(f.permute(0, 2, 1, 3).contiguous())               # (B,2,T,K)
            kin = k_in.long().clamp(0, K - 1)
            kt = Mp.gather(-1, kin[:, :, None, None].expand(B, 2, T, 1)).squeeze(-1).permute(0, 2, 1).contiguous()
            kprev = torch.cat([kin[:, None, :], kt[:, :-1]], 1)                   # (B,T,2)
        hard = Vx.gather(-1, kt[..., None]).squeeze(-1)                           # (B,T,2) staircase values
        # ---------------------------------------------------------------- soft pass (straight-through surrogate)
        vprev = Vx.gather(-1, kprev[..., None]).squeeze(-1)
        Gp = (torch.log((Wq * ((vprev - m) ** 2 - (vc - m) ** 2)).clamp_min(0) + EPS_R) - theta) / model.tau
        pg = torch.sigmoid(Gp)                                                    # revision probability
        r_hard = (kt != kprev).float()
        soft_gate = gate is not None and model.training                   # gate in the training loop (conf_train)
        mb = marker_band(lq.reshape(B * T, 2, K), lJ.reshape(B * T, 2, nd), kap.reshape(-1), Vb.reshape(B * T, K),
                         Wb.reshape(B * T, K), okb.reshape(B * T, K), kprev.reshape(B * T, 2, 1), band, want_mode=soft_gate)
        mm = mb[1].reshape(B, T, 2)
        vnew_s = Vx.gather(-1, mb[0].reshape(B, T, 2)[..., None]).squeeze(-1)  # marker level at the hard previous level
        mrow, pgc = m, pg
        gs = gm = vmap_s = vmode_s = None
        if soft_gate:
            # soft gate: g = sigmoid((p_mode - tau) / s) on rows where the mode is a big level beyond the mean level;
            # the commit value mixes the mode's value and the weighted mean. With conf_grad_head False (default) the
            # head's probability is detached: the staircase / hit losses train only the threshold tau (and the latch),
            # and the head stays calibrated by its cross-entropy.
            s_g = float(model.conf_soft)
            bigm = ((vmap.abs() >= big) & (vmap.abs() > vc.abs())).float()
            pm_row = q.gather(-1, kmap[..., None]).squeeze(-1)
            if not model.conf_grad_head:
                pm_row = pm_row.detach()
            gs = torch.sigmoid((pm_row - tau_row) / s_g) * bigm
            mrow = gs * vmap + (1.0 - gs) * m
            pgc = 1.0 - (1.0 - pg) * (1.0 - gs)                              # revise if the gate OR the risk rule fires
            kmode, pmode = mb[2].reshape(B, T, 2), mb[3].reshape(B, T, 2)
            if not model.conf_grad_head:
                pmode = pmode.detach()
            vmode_s = Vx.gather(-1, kmode[..., None]).squeeze(-1)
            gm = torch.sigmoid((pmode - tau_row) / s_g) * ((vmode_s.abs() >= big) & (vmode_s.abs() > vnew_s.abs())).float()
            mm = gm * vmode_s + (1.0 - gm) * mm
            vmap_s = vmap
        fz, mz = forced[..., None], mk[..., None]
        commit = fz | mz
        rho = torch.where(commit, torch.ones_like(pg), r_hard + pgc - pgc.detach())
        mtil = torch.where(fz, mrow, torch.where(mz, mm, mrow))
        s = scalar_scan(1.0 - rho, rho * mtil, s_in.float())
        stair = hard + (s - s.detach())
    rev_mask = ~commit.expand(B, T, 2)
    return dict(stair=stair, hard=hard, kt=kt, kprev=kprev, pg=pg, r_hard=r_hard, rev_mask=rev_mask, jump=lJ,
                marker=mk, forced=forced, cls=cls, m=m, cand=cand, theta=theta, Wq=Wq, kap=kap, lq=lq, gate=gate,
                acc_state=acc_state, rho=rho, gs=gs, gm=gm, vc=vc, vmap=vmap_s, vmode=vmode_s, vnew=vnew_s, Vb=Vb,
                u_row=model.lt_unit[cls], tau_row=tau_row,
                state=[kt[:, -1].float(), s[:, -1].detach(), cev[:, -1].detach()])


# ----------------------------------------------------------------------------------------------- loss
def _wpearson_loss(p: torch.Tensor, y: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    out = []
    for j in range(p.shape[-1]):
        wj, pj, yj = w[..., j], p[..., j], y[..., j]
        W = wj.sum().clamp_min(eps)
        pc = pj - (wj * pj).sum() / W
        yc_ = yj - (wj * yj).sum() / W
        cov = (wj * pc * yc_).sum()
        out.append(1.0 - cov / (torch.sqrt((wj * pc.square()).sum() * (wj * yc_.square()).sum() + eps) + eps))
    return torch.stack(out).mean()


def _hit_loss(out: dict, yc: torch.Tensor, mrow: torch.Tensor, big: float, eps: float) -> torch.Tensor:
    """|y|-weighted share of big target rows whose committed level misses the target's exact tick (straight-through).
    Soft hit of a commit row: gate-weighted mix of 'the mode level hits' and 'the mean level hits' (marker rows: the jump
    posterior's mode / mean level), carried over the dwell by the latch's own commit weights rho."""
    u = out["u_row"][..., None]                                            # (B,T,1) tick unit of the row's class

    def hit(v):
        return ((v - yc).abs() < 0.5 * u).float()

    h_row = hit(out["vc"])
    if out.get("gs") is not None:
        h_row = out["gs"] * hit(out["vmap"]) + (1.0 - out["gs"]) * h_row
    h_mk = hit(out["vnew"])
    if out.get("gm") is not None:
        h_mk = out["gm"] * hit(out["vmode"]) + (1.0 - out["gm"]) * h_mk
    fz, mz = out["forced"][..., None], out["marker"][..., None]
    h_til = torch.where(fz, h_row, torch.where(mz, h_mk, h_row))
    rho = out["rho"]
    v0 = out["Vb"][:, 0][:, None, :].expand(-1, 2, -1).gather(-1, out["kprev"][:, 0][..., None]).squeeze(-1)
    x0 = ((v0 - yc[:, 0]).abs() < 0.5 * out["u_row"][:, 0][:, None]).float()   # the carried level vs row 0's target
    h = scalar_scan(1.0 - rho, rho * h_til, x0)
    h_st = hit(out["hard"]) + (h - h.detach())
    w = (yc.abs() >= big).float() * yc.abs() * mrow[..., None]
    return ((w * (1.0 - h_st)).sum((0, 1)) / w.sum((0, 1)).clamp_min(eps)).mean()


def latch_loss(y: torch.Tensor, s: torch.Tensor, cfg) -> torch.Tensor:
    """Staircase + jump-kernel + revision-rate terms of the chunk whose forward left LV.LAST['latch'].
    y (B,T,2) HARD targets, s (B,T) row multiplier (0 on warm-up rows). Updates the dual variable when training."""
    out = LV.LAST.get("latch")
    if out is None:
        raise RuntimeError("latch loss requested but the forward pass did not run the latch (model is not a LatchGRU?)")
    training = torch.is_grad_enabled()
    eps = 1e-6
    with torch.autocast(device_type=y.device.type, enabled=False):
        yc = y.float().clamp(-2.0, 2.0)
        mrow = s.float()
        ys = out["stair"]
        lam_stair = float(getattr(cfg, "lambda_stair", 0.0))
        lam_j = float(getattr(cfg, "lambda_jumpk", 0.0))
        ramp_n = int(getattr(cfg, "latch_ramp", 0))
        ramp = 1.0 if ramp_n <= 0 else min(1.0, (_STATE["step"] + 1) / ramp_n)
        zero = yc.new_zeros(())
        mse = corr = zero
        if lam_stair > 0:
            w = (yc.abs() + float(getattr(cfg, "stair_floor", 0.1))) * mrow[..., None]
            mse = ((w * (ys - yc).square()).sum((0, 1)) / w.sum((0, 1)).clamp_min(eps)).mean()
            sc = float(getattr(cfg, "stair_corr", 0.15))
            if sc > 0:
                corr = _wpearson_loss(ys, yc, yc.abs() * mrow[..., None])
            stair_term = mse + sc * corr
        else:
            stair_term = zero
        # jump kernel: CE of the true tick change on marker rows (true class from the chunk's targets)
        jce, jacc, nj = zero, float("nan"), 0
        c = LV.chunk_classes(y)
        if lam_j > 0 and y.shape[1] > 1:
            band = (out["jump"].shape[-1] - 1) // 2
            st = torch.tensor(BLOCK_START, device=y.device)[c.clamp_min(0)]
            idx = LV.level_index(y, c) - st[:, None, None]                        # within-class level index
            dk = (idx[:, 1:] - idx[:, :-1]).clamp(-band, band) + band             # (B,T-1,2)
            okj = (out["marker"][:, 1:] & (mrow[:, 1:] > 0) & (c >= 0)[:, None])[..., None].expand_as(dk)
            lJ = out["jump"][:, 1:]
            ce = -lJ.gather(-1, dk[..., None]).squeeze(-1)
            nj = int(okj.sum())
            jce = (ce * okj).sum() / max(nj, 1)
            if nj:
                jacc = float(((lJ.argmax(-1) == dk) & okj).sum()) / nj
        # revision-rate constraint (rows without a commit, after warm-up); rows where the confidence gate fired are
        # exempt: the 2% budget is for the latch's own revisions, not for the gate's commits
        rm = out["rev_mask"] & (mrow > 0)[..., None]
        if out.get("gate") is not None:
            rm = rm & ~out["gate"]
        nrm = rm.sum().clamp_min(1)
        rate_soft = (out["pg"] * rm).sum() / nrm
        rate_hard = float((out["r_hard"] * rm).sum() / nrm)
        lam = _STATE["lam"]
        total = ramp * lam_stair * stair_term + lam_j * jce + ramp * lam * rate_soft
        # exact-level hits on big target rows (|y| >= latch_hit_big, |y|-weighted): the share of those rows whose
        # committed level is NOT the target's tick, as a soft (straight-through) quantity propagated over each dwell
        # with the same commit weights as the staircase; squared error pulls the latch toward the mean, this term
        # pulls its commits onto exact levels, lambda latch_hit sets the trade-off
        lam_hit = float(getattr(cfg, "latch_hit", 0.0))
        hit_l = zero
        if lam_hit > 0:
            hit_l = _hit_loss(out, yc, mrow, float(getattr(cfg, "latch_hit_big", 1.0)), eps)
            total = total + ramp * lam_hit * hit_l
    if training:
        target = float(getattr(cfg, "latch_rate", 0.02))
        lr = float(getattr(cfg, "latch_dual_lr", 1.0))
        _STATE["lam"] = float(min(LAM_MAX, max(0.0, lam + lr * ramp * (rate_hard - target))))
        _STATE["step"] += 1
        flat = float((out["hard"][:, 1:] == out["hard"][:, :-1]).float()[mrow[:, 1:] > 0].mean()) if (mrow[:, 1:] > 0).any() else float("nan")
        gfire = float(out["gate"].float().mean()) if out.get("gate") is not None else float("nan")
        _STATE["mon"].append((float(mse), float(corr), float(jce), jacc, rate_hard, _STATE["lam"], flat, ramp,
                              float(hit_l), gfire))
        if len(_STATE["mon"]) >= 200:
            a = np.nanmean(np.asarray(_STATE["mon"], np.float64), 0)
            tau_txt = ""
            if out.get("tau_row") is not None:
                tr, cl = out["tau_row"].detach()[..., 0], out["cls"]
                taus = " ".join(f"c{c}={float(tr[cl == c].mean()):.3f}" for c in range(NC) if bool((cl == c).any()))
                tau_txt = f" | gate fires {100 * a[9]:.2f}% of rows, tau {taus}"
            print(f"[latch] last 200 chunks: stair mse {a[0]:.4f} corr {a[1]:.4f} | jump CE {a[2]:.4f} acc {a[3]:.3f} | "
                  f"revisions/no-marker row {a[4]:.4f} (target {target}) price {a[5]:.3f} | flat {a[6]:.3f} | "
                  f"hit loss {a[8]:.4f}{tau_txt} | ramp {a[7]:.2f} step {_STATE['step']}", flush=True)
            _STATE["mon"].clear()
    return total


# ----------------------------------------------------------------------------------------------- evaluation
_MK_CACHE: dict = {}


def markers_for(reader: NL.SeqReader, groups) -> np.ndarray:
    key = tuple(int(g) for g in groups)
    if key not in _MK_CACHE:
        pf = reader.pf["valid"]
        _MK_CACHE[key] = np.stack([np.abs(pf.read_row_group(int(g), columns=["a6"])["a6"].to_numpy() - lbf.MARKER_VALUE)
                                   < lbf.MARKER_TOL for g in key])
    return _MK_CACHE[key]


def look_stats(P: np.ndarray, Y: np.ndarray, cls: np.ndarray, mk: np.ndarray) -> dict:
    """How the output MOVES vs the target (rows after warm-up, both targets), per tick class and overall:
    flat share, jumps per 1000 rows, jumps on rows without a change marker per 1000 rows, |y|-weighted share of
    rows on the target's exact tick level for big (|y| >= 1) and small (0 < |y| < 1) levels."""
    res = {}
    for key, sel in [(str(c), cls == c) for c in range(NC)] + [("all", np.ones(len(cls), bool))]:
        if not sel.any():
            continue
        a_ = dict(rows=0, flat=0, jumps=0, offmk=0, tflat=0, wbig=0.0, hbig=0.0, wsmall=0.0, hsmall=0.0)
        for i in np.flatnonzero(sel):
            u = float(NL.UNITS[cls[i]])
            for k in range(2):
                y = np.clip(Y[i, START:, k], -2, 2)
                a = np.clip(P[i, START:, k], -2, 2)
                hit = np.rint(a / u) == np.rint(y / u)
                w = np.abs(y)
                big, small = w >= 1.0, (w > 0) & (w < 1.0)
                ch = np.abs(np.diff(a)) > 1e-6
                a_["rows"] += len(ch)
                a_["flat"] += int((~ch).sum())
                a_["jumps"] += int(ch.sum())
                a_["offmk"] += int((ch & ~mk[i, START + 1:]).sum())
                a_["tflat"] += int((np.diff(y) == 0).sum())
                a_["wbig"] += float(w[big].sum())
                a_["hbig"] += float(w[big & hit].sum())
                a_["wsmall"] += float(w[small].sum())
                a_["hsmall"] += float(w[small & hit].sum())
        r = max(a_["rows"], 1)
        res[key] = dict(flat=a_["flat"] / r, target_flat=a_["tflat"] / r, jumps_per_1k=1000 * a_["jumps"] / r,
                        offmarker_jumps_per_1k=1000 * a_["offmk"] / r,
                        peak_exact=a_["hbig"] / max(a_["wbig"], 1e-9), small_exact=a_["hsmall"] / max(a_["wsmall"], 1e-9))
    return res


def evaluate_stair(run, model, ema, reader, eval_groups, epoch: int, cfg, device) -> dict:
    """EMA weights, output_mode 'stair': official WP of the staircase + look stats; saves oof/stair_epochXX_pred.npy."""
    t0 = time.time()
    m = copy.deepcopy(model)
    if ema is not None:
        ema.apply_to(m)
    m.to(device).eval()
    m.output_mode = "stair"
    P, Y, M = NL.predict_groups(m, reader, eval_groups, batch=cfg.eval_batch, chunk=cfg.chunk, device=device)
    res = NL.wp_official(Y, P, M)
    if cfg.save_oof:
        run.save_npy(f"oof/stair_epoch{epoch:02d}_pred.npy", P)
    look = look_stats(P, Y, NL.valid_classes()[np.asarray(eval_groups)], markers_for(reader, eval_groups))
    a = look["all"]
    rec = dict(wp=res["wp"], t0=res["t0"], t1=res["t1"], look=look, seconds=round(time.time() - t0, 1),
               latch=m.latch_config(), kappa_m=m.log_kappa_m.detach().exp().cpu().tolist(),
               theta0=m.theta0.detach().cpu().tolist(), price=_STATE["lam"])
    run.log(f"epoch {epoch} STAIRCASE eval ({len(eval_groups)} seqs, EMA): WP {res['wp']:.6f} (t0 {res['t0']:.6f} "
            f"t1 {res['t1']:.6f}) | flat {100 * a['flat']:.1f}% (target {100 * a['target_flat']:.1f}%) "
            f"jumps/1k {a['jumps_per_1k']:.1f} off-marker {a['offmarker_jumps_per_1k']:.1f} | "
            f"peak exact {a['peak_exact']:.3f} small exact {a['small_exact']:.3f} ({rec['seconds']:.0f}s)")
    del m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


_ORIG_EVAL = None


def install_eval_hook():
    """Wrap trainloop.evaluate_and_save (used by trainloop.fit and softlabels.fit_soft): after the regular (mean-head)
    evaluation of a LatchGRU, also evaluate its staircase output; the record gets a 'stair' entry."""
    global _ORIG_EVAL
    import trainloop as TL
    if _ORIG_EVAL is not None:
        return
    _ORIG_EVAL = TL.evaluate_and_save

    def evaluate_and_save(run, model, ema, reader, eval_groups, epoch, cfg, device, base_cache, tag="ema", flags=None):
        rec, P = _ORIG_EVAL(run, model, ema, reader, eval_groups, epoch, cfg, device, base_cache, tag=tag, flags=flags)
        if isinstance(model, LatchGRU) and tag == "ema":
            try:
                rec["stair"] = evaluate_stair(run, model, ema, reader, eval_groups, epoch, cfg, device)
            except Exception as e:  # noqa: BLE001 -- never lose the epoch's checkpoint over the extra evaluation
                rec["stair_error"] = repr(e)
                run.log(f"staircase evaluation FAILED: {e!r}")
        return rec, P

    TL.evaluate_and_save = evaluate_and_save
