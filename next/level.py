"""Level head trained INTO the model (plan: make the output move like the target).

Hybrid neural-network / HMM, as in hybrid speech recognisers:
  * training: the GRU gets a level head, a softmax per target over the 72-state (tick class, tick level) lattice of
    lbf.py (levels clipped to +-2), trained with cross-entropy against the TRUE target level on every row after warm-up,
    next to the usual regression loss (NL.compute_loss adds lambda_level * level_ce when LossCfg.lambda_level > 0);
  * decoding (level_eval.py): per-row level posteriors / level prior = scaled evidence, fed to a causal forward
    filter that moves with the target's own level transitions; output = most likely level (a staircase).

The subclass keeps forward_seq's return signature, so every trainer / predictor works unchanged; the level logits of
the last forward call are left in LAST (read by the loss right after the forward, single-threaded).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL
import lbf

S = lbf.S                                                   # 72 lattice states
KMAX = lbf.KMAX                                             # (16, 9, 5, 4)
BLOCK_START = [int(x) for x in lbf.BLOCK_START]
UNITS_T = torch.tensor(list(NL.UNITS), dtype=torch.float64)
LAST: dict = {}


class LevelGRU(NL.ResConnectomeAuxiliaryGRU):
    def __init__(self, *args, level_mid: int = 128, **kw):
        super().__init__(*args, **kw)
        self.level_mid = level_mid
        self.head_level = nn.Sequential(nn.Linear(self.hidden_dim, level_mid), nn.GELU(),
                                        nn.Linear(level_mid, 2 * S))
        nn.init.normal_(self.head_level[-1].weight, std=0.01)
        nn.init.zeros_(self.head_level[-1].bias)

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        LAST["logits"] = self.head_level(h)               # (B, T, 2*S)
        return y, p, d, nhs


def from_base(model: NL.ResConnectomeAuxiliaryGRU, level_mid: int = 128) -> LevelGRU:
    """Copy a loaded base model into a LevelGRU (new head randomly initialised)."""
    m = LevelGRU(**model.arch(), level_mid=level_mid)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("head_level.") for k in missing), (missing, unexpected)
    return m


def chunk_classes(y: torch.Tensor) -> torch.Tensor:
    """y (B, T, 2) hard targets of a chunk -> (B,) unit class (-1 when the chunk has no non-zero target)."""
    v = y.detach().abs().double().reshape(y.shape[0], -1)
    nz = v > 1e-6
    u = UNITS_T.to(v.device)
    res = torch.stack([((v / uu - torch.round(v / uu)).abs() * nz).sum(1) for uu in u], 1)
    cnt = nz.sum(1)
    c = res.argmin(1)
    return torch.where(cnt > 0, c, torch.full_like(c, -1))


def level_index(y: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """y (B, T, 2), c (B,) -> lattice state index (B, T, 2); -1 where the class is unknown."""
    u = UNITS_T.to(y.device).float()[c.clamp_min(0)]                       # (B,)
    km = torch.tensor(KMAX, device=y.device)[c.clamp_min(0)]                # (B,)
    st = torch.tensor(BLOCK_START, device=y.device)[c.clamp_min(0)]         # (B,)
    k = torch.round(y.float() / u[:, None, None])          # round first, then clamp to the class's lattice edge
    k = torch.maximum(torch.minimum(k, km[:, None, None].float()), -km[:, None, None].float()).long()
    idx = st[:, None, None] + k + km[:, None, None]
    return torch.where((c >= 0)[:, None, None], idx, torch.full_like(idx, -1))


def level_ce(y: torch.Tensor, s: torch.Tensor, logits: Optional[torch.Tensor] = None, mode: str = "uniform",
             floor: float = 0.1) -> torch.Tensor:
    """Weighted mean cross-entropy of the true lattice state over rows with s > 0 (all rows after warm-up), both targets.
    mode 'uniform': every row 1; 'absy': |clip(y)| + floor (the metric's weighting: peaks/lows count most);
    'sqrty': sqrt(|clip(y)|) + floor (milder)."""
    if logits is None and "aux" in LAST:                  # projection bake-off heads (AuxGRU): their own loss
        mod, out = LAST["aux"]
        return mod.aux_loss(out, y, s)
    lg = (LAST["logits"] if logits is None else logits).float()
    B, T, _ = lg.shape
    lg = lg.reshape(B, T, 2, S)
    idx = level_index(y, chunk_classes(y))
    ok = (s > 0)[..., None] & (idx >= 0)
    ce = F.cross_entropy(lg.reshape(-1, S), idx.clamp_min(0).reshape(-1), reduction="none").reshape(B, T, 2)
    ay = y.float().clamp(-2, 2).abs()
    if mode == "uniform":
        w = ok.float()
    elif mode == "absy":
        w = (ay + floor) * ok
    elif mode == "sqrty":
        w = (ay.sqrt() + floor) * ok
    else:
        raise ValueError(mode)
    out = (ce * w).sum() / w.sum().clamp_min(1e-6)
    if logits is None and "proto_reg" in LAST:             # hyperspherical prototypes: keep the levels ordered
        out = out + LAST.pop("proto_reg")
    _MON.append(float(out.detach()))
    if len(_MON) >= 200:                                  # progress line in the step log (stdout)
        print(f"[level] mean CE over the last 200 chunks: {np.mean(_MON):.4f}", flush=True)
        _MON.clear()
    return out


_MON: list = []


def block_logp(logits: torch.Tensor, cls: torch.Tensor) -> torch.Tensor:
    """logits (B, T, 2*S), cls (B,) true class -> log-probs over that class's levels, renormalised inside the block,
    padded to (B, T, 2, 33) with -inf (levels -KMAX..KMAX of the class)."""
    B, T, _ = logits.shape
    lp = logits.float().reshape(B, T, 2, S)
    out = torch.full((B, T, 2, 2 * max(KMAX) + 1), -float("inf"), device=logits.device)
    for i in range(B):
        c = int(cls[i])
        a, n = BLOCK_START[c], 2 * KMAX[c] + 1
        out[i, :, :, :n] = torch.log_softmax(lp[i, :, :, a:a + n], -1)
    return out


def has_level_head(path) -> bool:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", {}) if isinstance(ck, dict) else {}
    return any(k.startswith("head_level.") for k in sd) or "prototypes" in sd or aux_kind_of(sd) is not None


def load_level_checkpoint(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """NL.load_checkpoint for checkpoints that carry the level head -> (LevelGRU, ckpt, meta)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    arch = {k: v for k, v in ck["arch"].items() if k in NL._ARCH_KEYS}
    arch["dropout"] = dropout
    if "prototypes" in sd:                                  # hypersphere head (resume a ProtoGRU fine-tune)
        m = ProtoGRU(**arch, proto_d=sd["prototypes"].shape[1])
    elif aux_kind_of(sd) is not None:
        m = AuxGRU(**arch, aux_kind=aux_kind_of(sd))
    else:
        m = LevelGRU(**arch, level_mid=sd["head_level.0.weight"].shape[0])
    m.load_state_dict(sd, strict=True)
    used = "raw"
    if weights in ("ema", "auto") and "ema_state_dict" in ck:
        shadow = ck["ema_state_dict"]["shadow"]
        params = list(m.parameters())
        assert len(params) == len(shadow), (len(params), len(shadow))
        with torch.no_grad():
            for p_, s_ in zip(params, shadow):
                p_.copy_(s_)
        used = "ema"
    meta = dict(path=str(path), md5=NL.md5_file(path), format="next+level", weights_used=used, arch=arch,
                epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"), has_optimizer="optimizer_state_dict" in ck,
                cal_alpha=[1.0, 1.0], cal_beta=[0.0, 0.0])
    return m.to(device), ck, meta


# ================================================================================================ sequence model
# The level head's logits are the filter's per-row EVIDENCE; learnable per-class level transitions; the loss is the
# causal filter's own -log P(true level_t | rows <= t), carried across TBPTT chunks (detached), reset per sequence.
KPAD = 2 * max(KMAX) + 1                                    # 33
NEG = -1e4
TRANS_GAIN = 30.0
EVID_GAIN = 10.0


def _valid_mask():
    m = torch.zeros(4, KPAD, dtype=torch.bool)
    for c in range(4):
        m[c, :2 * KMAX[c] + 1] = True
    return m


class LevelSeqGRU(LevelGRU):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        i = torch.arange(KPAD, dtype=torch.float32)
        d = (i[:, None] - i[None, :]).abs()
        init = torch.where(d == 0, torch.tensor(3.0), -d / 1.5)      # sticky: stay ~0.9, jumps decay with size
        # parameters are stored divided by TRANS_GAIN / EVID_GAIN: the shared AdamW lr then moves them that much faster
        self.trans = nn.Parameter(init.repeat(4, 1, 1) / TRANS_GAIN)  # (4, KPAD, KPAD) logits, row = from-level
        self.log_kappa = nn.Parameter(torch.zeros(4))                # per-class evidence strength (x EVID_GAIN)
        self.register_buffer("valid", _valid_mask(), persistent=False)

    def kappa(self) -> torch.Tensor:
        return torch.exp(EVID_GAIN * self.log_kappa.float())

    def log_trans(self) -> torch.Tensor:
        v = self.valid
        lg = (TRANS_GAIN * self.trans.float()).masked_fill(~v[:, None, :], NEG)
        lt = torch.log_softmax(lg, -1)
        return lt.masked_fill(~v[:, :, None], NEG)                  # (4, KPAD, KPAD)

    def forward_seq(self, feats, hs):
        LAST["new_seq"] = bool(all(float(h.detach().abs().max()) == 0.0 for h in hs))
        return super().forward_seq(feats, hs)


def from_level(model: LevelGRU) -> LevelSeqGRU:
    m = LevelSeqGRU(**model.arch(), level_mid=model.level_mid)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == ["log_kappa", "trans"], (missing, unexpected)
    return m


def block_emissions(logits: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """logits (B, T, 2*S), c (B,) -> evidence over the class's levels padded to KPAD with NEG: (B, T, 2, KPAD)."""
    B, T, _ = logits.shape
    lp = logits.float().reshape(B, T, 2, S)
    out = torch.full((B, T, 2, KPAD), NEG, device=logits.device)
    for i in range(B):
        ci = int(c[i]) if int(c[i]) >= 0 else 0
        a, n = BLOCK_START[ci], 2 * KMAX[ci] + 1
        out[i, :, :, :n] = lp[i, :, :, a:a + n]
    return out


def filter_scan(E: torch.Tensor, LT: torch.Tensor, l0: torch.Tensor):
    """E (B, T, 2, K) evidence, LT (B, K, K) log transitions, l0 (B, 2, K) normalised log belief before the chunk.
    -> log beliefs (B, T, 2, K) (normalised, causal), last (B, 2, K)."""
    outs = []
    l = l0
    LTx = LT[:, None]                                               # (B, 1, K, K)
    for Et in E.unbind(1):                                          # unbind: one cheap backward (no per-step slices)
        l = Et + torch.logsumexp(l[..., :, None] + LTx, dim=-2)
        l = l - torch.logsumexp(l, -1, keepdim=True)
        outs.append(l)
    return torch.stack(outs, 1), l


def filter_scan_fast(E: torch.Tensor, LT: torch.Tensor, l0: torch.Tensor, L: int = 32):
    """Same result as filter_scan in ~L + T/L sequential steps instead of T (two-level scan).
    Unnormalised belief beta_t = beta_{t-1} M_t with M_t = T diag(exp e_t): inside blocks of L rows the running
    products P are built for all blocks at once (L batched matmuls), the belief is carried across the T/L blocks
    sequentially, then every row's belief is the carry times its running product. Each running product is rescaled by
    a detached positive scalar (the filter's beliefs are normalised, so they do not depend on it)."""
    B, T, C, K = E.shape
    nb = (T + L - 1) // L
    pad = nb * L - T
    if pad:                                   # padded rows: evidence 0, transition identity -> belief unchanged
        E = torch.cat([E, torch.zeros(B, pad, C, K, device=E.device, dtype=E.dtype)], 1)
    D = torch.exp(E - E.max(-1, keepdim=True).values.detach())                  # (B, T', C, K)
    Tm = LT.exp()                                                               # (B, K, K)
    M = Tm[:, None, None] * D[..., None, :]                                     # (B, T', C, K, K)
    if pad:
        eye = torch.eye(K, device=E.device, dtype=M.dtype)
        M = torch.cat([M[:, :T], eye.expand(B, pad, C, K, K)], 1)
    Mj = M.reshape(B, nb, L, C, K, K).unbind(2)                                # L tensors (B, nb, C, K, K)
    Ps = []
    P = Mj[0]
    P = P / P.amax((-2, -1), keepdim=True).detach()
    Ps.append(P)
    for j in range(1, L):                                                       # running products inside blocks
        P = P @ Mj[j]
        P = P / P.amax((-2, -1), keepdim=True).detach()
        Ps.append(P)
    Pall = torch.stack(Ps, 2)                                                   # (B, nb, L, C, K, K)
    c = l0.exp()                                                                # (B, C, K) normalised
    carries = []
    for Pn in Ps[-1].unbind(1):                                                 # carry across blocks
        carries.append(c)
        c = (c[..., None, :] @ Pn).squeeze(-2)
        c = c / c.sum(-1, keepdim=True)
    Cb = torch.stack(carries, 1)                                                # (B, nb, C, K)
    beta = (Cb[:, :, None, :, None, :] @ Pall).squeeze(-2)                      # (B, nb, L, C, K)
    beta = beta.reshape(B, nb * L, C, K)[:, :T]
    lb = torch.log(beta.clamp_min(1e-30))
    lb = lb - torch.logsumexp(lb, -1, keepdim=True)
    return lb, lb[:, -1]


def seq_filter_loss(model: "LevelSeqGRU", y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    lg = LAST["logits"]
    B, T, _ = lg.shape
    c = chunk_classes(y)
    cc = c.clamp_min(0)
    if LAST.get("new_seq", True) or LAST.get("carry") is None or LAST["carry"].shape[0] != B:
        prior = torch.where(model.valid[cc], 0.0, NEG)              # uniform over the class's levels
        l0 = (prior - torch.logsumexp(prior, -1, keepdim=True))[:, None, :].repeat(1, 2, 1)
    else:
        l0 = LAST["carry"]
    with torch.autocast(device_type=lg.device.type, enabled=False):   # fp16 products underflow -> keep the filter fp32
        E = block_emissions(lg, c).float() * model.kappa()[cc][:, None, None, None]
        LT = model.log_trans()[cc].float()
        Lb, last = filter_scan_fast(E, LT, l0.float(), L=50)
    LAST["carry"] = last.detach()
    idx = level_index(y, c) - torch.tensor(BLOCK_START, device=y.device)[cc][:, None, None]
    ok = (s > 0)[..., None] & (c >= 0)[:, None, None]
    nll = -Lb.gather(-1, idx.clamp(0, KPAD - 1)[..., None]).squeeze(-1)
    out = (nll * ok).sum() / ok.sum().clamp_min(1)
    _MONS.append(float(out.detach()))
    if len(_MONS) >= 100:
        print(f"[level-seq] mean filter NLL over the last 100 chunks: {np.mean(_MONS):.4f}", flush=True)
        _MONS.clear()
    return out


_MONS: list = []
SEQ_MODEL: dict = {}                                                # set by ft_valid (the model whose trans is used)


# ================================================================================================ hyperspherical prototypes
# "Project the targets into a hyperspace and learn there" (hyperspherical prototype networks, Mettes et al. NeurIPS 2019):
# every lattice state (tick class, level) has a learnable prototype on the unit sphere in R^PROTO_D; the head maps the GRU
# state onto the same sphere; logits = kappa * cos(embedding, prototype). Prototypes start on one great-circle arc per tick
# class (neighbouring levels close, classes in orthogonal planes) and an ordinal regulariser keeps
# cos(P_i, P_j) ~ exp(-|i-j| / PROTO_TAU) inside each class. The logits go to LAST["logits"], so level_ce, the posteriors
# and every decoder work unchanged; the regulariser is handed to level_ce through LAST["proto_reg"].
PROTO_D = 16
PROTO_TAU = 2.0
PROTO_REG = 0.1


def _proto_init(d: int) -> torch.Tensor:
    P = torch.zeros(S, d)
    for c in range(4):
        n, st = 2 * KMAX[c] + 1, BLOCK_START[c]
        ang = torch.linspace(-0.9 * np.pi / 2, 0.9 * np.pi / 2, n)            # an arc of ~160 degrees
        P[st:st + n, 2 * c] = torch.cos(ang)
        P[st:st + n, 2 * c + 1] = torch.sin(ang)
    return P + 0.01 * torch.randn(S, d)


def _proto_target_sim() -> torch.Tensor:
    Tm = torch.zeros(S, S)
    M = torch.zeros(S, S, dtype=torch.bool)
    for c in range(4):
        n, st = 2 * KMAX[c] + 1, BLOCK_START[c]
        i = torch.arange(n, dtype=torch.float32)
        Tm[st:st + n, st:st + n] = torch.exp(-(i[:, None] - i[None, :]).abs() / PROTO_TAU)
        M[st:st + n, st:st + n] = True
    return Tm, M


class ProtoGRU(NL.ResConnectomeAuxiliaryGRU):
    def __init__(self, *args, proto_d: int = PROTO_D, emb_mid: int = 128, **kw):
        super().__init__(*args, **kw)
        self.proto_d, self.emb_mid = proto_d, emb_mid
        self.emb_head = nn.Sequential(nn.Linear(self.hidden_dim, emb_mid), nn.GELU(), nn.Linear(emb_mid, 2 * proto_d))
        self.prototypes = nn.Parameter(_proto_init(proto_d))
        self.log_kappa = nn.Parameter(torch.tensor(float(np.log(10.0))))
        tsim, tmask = _proto_target_sim()
        self.register_buffer("proto_tsim", tsim, persistent=False)
        self.register_buffer("proto_tmask", tmask, persistent=False)

    def proto_logits(self, h):
        B, T, _ = h.shape
        e = F.normalize(self.emb_head(h).float().reshape(B, T, 2, self.proto_d), dim=-1)
        P = F.normalize(self.prototypes.float(), dim=-1)
        return (self.log_kappa.float().exp() * (e @ P.t())).reshape(B, T, 2 * S)

    def proto_reg(self):
        P = F.normalize(self.prototypes.float(), dim=-1)
        sim = P @ P.t()
        return ((sim - self.proto_tsim)[self.proto_tmask] ** 2).mean()

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        LAST["logits"] = self.proto_logits(h)
        if self.training:
            LAST["proto_reg"] = PROTO_REG * self.proto_reg()
        return y, p, d, nhs


def proto_from_base(model: NL.ResConnectomeAuxiliaryGRU, proto_d: int = PROTO_D) -> ProtoGRU:
    m = ProtoGRU(**model.arch(), proto_d=proto_d)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("emb_head.", "prototypes", "log_kappa")) for k in missing), (missing, unexpected)
    return m


# ================================================================================================ projection bake-off
# Three more ways to project the target before learning it, each an auxiliary head beside the regression output
# (ft_valid.py --aux hlgauss|coral|tea --lambda-level 1.0):
#  A 'hlgauss': histogram loss with Gaussian-smoothed targets (Imani & White ICML 2018; Farebrother et al. ICML 2024):
#     81 bins over [-2, 2] (width 0.05), target = N(clip(y), (0.75 * width)^2) integrated over the bins, CE.
#  B 'coral': rank-consistent ordinal thresholds (Cao et al. 2020): 80 thresholds at the bin edges, P(y > theta_j) =
#     sigmoid(f(h) + b_j) with ONE learned score f per target (the whole projection is an ordered 1-D axis); sum of BCE.
#  C 'tea': target-embedding autoencoder (Jarrett & van der Schaar ICLR 2020) of the target's NEXT 32 rows (both targets):
#     encoder E, decoder D, predictor F(h); loss = |D(E(traj)) - traj|^2 + |D(F(h)) - traj|^2 + |F(h) - E(traj)|^2.
# A and B also write lattice logits to LAST["logits"] (bin probabilities summed onto each tick class's nearest level), so
# the posteriors / decoders / plots work unchanged. The loss is handed to level_ce through LAST["aux"].
AUX_NB = 81
AUX_EDGES = np.linspace(-2.025, 2.025, AUX_NB + 1)
AUX_CENT = np.linspace(-2.0, 2.0, AUX_NB)
HL_SIGMA = 0.75 * 0.05
TEA_W, TEA_D = 32, 16


def _bins_to_lattice() -> torch.Tensor:
    """(NB, S) 0/1: bin b -> the nearest level of each tick class (levels valued k*u, clipped to +-2 like the metric)."""
    A = torch.zeros(AUX_NB, S)
    for c in range(4):
        K, st, u = KMAX[c], BLOCK_START[c], float(NL.UNITS[c])
        vals = np.clip(np.arange(-K, K + 1) * u, -2, 2)
        for b, v in enumerate(AUX_CENT):
            A[b, st + int(np.argmin(np.abs(vals - v)))] = 1.0
    return A


def _aux_mon(v: float, name: str):
    _MON.append(v)
    if len(_MON) >= 200:
        print(f"[aux {name}] mean loss over the last 200 chunks: {np.mean(_MON):.4f}", flush=True)
        _MON.clear()


class AuxGRU(NL.ResConnectomeAuxiliaryGRU):
    def __init__(self, *args, aux_kind: str = "hlgauss", aux_mid: int = 128, **kw):
        super().__init__(*args, **kw)
        assert aux_kind in ("hlgauss", "coral", "tea"), aux_kind
        self.aux_kind = aux_kind
        H_ = self.hidden_dim
        if aux_kind == "hlgauss":
            self.hl_head = nn.Sequential(nn.Linear(H_, aux_mid), nn.GELU(), nn.Linear(aux_mid, 2 * AUX_NB))
            nn.init.normal_(self.hl_head[-1].weight, std=0.01)
            nn.init.zeros_(self.hl_head[-1].bias)
        elif aux_kind == "coral":
            self.coral_head = nn.Sequential(nn.Linear(H_, aux_mid), nn.GELU(), nn.Linear(aux_mid, 2))
            self.coral_bias = nn.Parameter(torch.tensor(-AUX_EDGES[1:-1] / 0.25, dtype=torch.float32))   # ordered start
        else:
            W2 = 2 * TEA_W
            self.tea_enc = nn.Sequential(nn.Linear(W2, 64), nn.GELU(), nn.Linear(64, TEA_D))
            self.tea_dec = nn.Sequential(nn.Linear(TEA_D, 64), nn.GELU(), nn.Linear(64, W2))
            self.tea_pred = nn.Sequential(nn.Linear(H_, aux_mid), nn.GELU(), nn.Linear(aux_mid, TEA_D))
        self.register_buffer("aux_b2l", _bins_to_lattice(), persistent=False)
        self.register_buffer("aux_edges", torch.tensor(AUX_EDGES, dtype=torch.float32), persistent=False)

    def _bin_logp(self, h):
        B, T, _ = h.shape
        if self.aux_kind == "hlgauss":
            return torch.log_softmax(self.hl_head(h).float().reshape(B, T, 2, AUX_NB), -1), None
        f = self.coral_head(h).float()                                         # (B, T, 2)
        lg = f[..., None] + self.coral_bias.float()                            # (B, T, 2, NB-1): logit P(y > theta_j)
        sv = torch.sigmoid(lg)
        p = torch.cat([1 - sv[..., :1], sv[..., :-1] - sv[..., 1:], sv[..., -1:]], -1).clamp_min(1e-8)
        return torch.log(p / p.sum(-1, keepdim=True)), lg

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        B, T, _ = h.shape
        if self.aux_kind in ("hlgauss", "coral"):
            lpb, lg = self._bin_logp(h)
            LAST["logits"] = torch.log((lpb.exp() @ self.aux_b2l).clamp_min(1e-8)).reshape(B, T, 2 * S)
            LAST["aux"] = (self, dict(lpb=lpb, lg=lg))
        else:
            LAST.pop("logits", None)
            LAST["aux"] = (self, dict(z=self.tea_pred(h).float()))
        return y, p, d, nhs

    def aux_loss(self, out, y, s):
        yc = y.float().clamp(-2, 2)                                            # (B, T, 2)
        ok = (s > 0).float()                                                   # (B, T)
        if self.aux_kind == "hlgauss":
            cdf = 0.5 * (1 + torch.erf((self.aux_edges - yc[..., None]) / (HL_SIGMA * np.sqrt(2))))
            tgt = (cdf[..., 1:] - cdf[..., :-1]).clamp_min(0)
            tgt = tgt / tgt.sum(-1, keepdim=True).clamp_min(1e-8)
            per = -(tgt * out["lpb"]).sum(-1).mean(-1)                          # (B, T)
        elif self.aux_kind == "coral":
            lab = (yc[..., None] > self.aux_edges[1:-1]).float()
            per = 0.2 * F.binary_cross_entropy_with_logits(out["lg"], lab, reduction="none").sum(-1).mean(-1)
            # x0.2: the sum over 80 thresholds starts at ~25 (converged ~5-8); scaled to the CE heads' size (~1-5)
        else:
            B, T, _ = yc.shape
            W = TEA_W
            if T <= W:
                return out["z"].sum() * 0.0
            traj = yc.unfold(1, W, 1)                                          # (B, T-W+1, 2, W): rows t..t+W-1
            traj = traj.reshape(B, T - W + 1, 2 * W)
            z = out["z"][:, : T - W + 1]
            e = self.tea_enc(traj)
            per = (((self.tea_dec(e) - traj) ** 2).mean(-1) + ((self.tea_dec(z) - traj) ** 2).mean(-1)
                   + ((z - e) ** 2).mean(-1))
            ok = ok[:, : T - W + 1] * ok[:, W - 1:]                            # whole window inside the chunk, after warm-up
        loss = (per * ok).sum() / ok.sum().clamp_min(1e-6)
        _aux_mon(float(loss.detach()), self.aux_kind)
        return loss


def aux_from_base(model: NL.ResConnectomeAuxiliaryGRU, kind: str) -> AuxGRU:
    m = AuxGRU(**model.arch(), aux_kind=kind)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("hl_head.", "coral_", "tea_")) for k in missing), (missing, unexpected)
    return m


def aux_kind_of(sd) -> Optional[str]:
    if any(k.startswith("hl_head.") for k in sd):
        return "hlgauss"
    if any(k.startswith("coral_") for k in sd):
        return "coral"
    if any(k.startswith("tea_") for k in sd):
        return "tea"
    return None
