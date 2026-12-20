"""Coarse-tick specialist: a JOINT state head for the 0.657-tick class.

On coarse ticks every row is one discrete state: the pair (t0, t1) in ticks, i.e. where the fair price F sits
relative to the bid and the ask (t0 = F - ask, t1 = bid - F, t0 + t1 = -spread; floor-clipped rows such as
(-3, +4) included). Ticks are clipped to -4..4: 4+ ticks is 2.63+ = 2 after the metric's clip, so the grid is exact.
head_joint: GRU state -> logits over the 81 (t0, t1) tick pairs (about 67 occur).
Readout (the model's output): per target k, the score-optimal point prediction under the state distribution p,
    y_k = sum_j p_j |v_kj| v_kj / (sum_j p_j |v_kj| + eps)       (v clipped to +-2 like the metric)
i.e. the |y|-weighted mean, the maximiser of the |y|-weighted Pearson for a given belief. The usual regression loss
(|y|-weighted MSE + Pearson, on soft labels in pretraining) trains the readout end to end; the joint cross-entropy on
the TRUE state (lambda_joint, rows weighted (|t0|+|t1|)/2 + 0.1) keeps p calibrated. head_direct stays unused.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import nextlib as NL

TMIN, TMAX = -4, 4
NT = TMAX - TMIN + 1
NS = NT * NT
MON: dict = dict(log=None, every=1000, n=0, acc={})


def state_values(u: float) -> np.ndarray:
    """(2, NS) target values of every state, clipped to +-2: row 0 = t0, row 1 = t1."""
    V = np.zeros((2, NS), np.float32)
    for a in range(TMIN, TMAX + 1):
        for b in range(TMIN, TMAX + 1):
            j = (a - TMIN) * NT + (b - TMIN)
            V[0, j] = np.clip(a * u, -2, 2)
            V[1, j] = np.clip(b * u, -2, 2)
    return V


def state_index(y: torch.Tensor, u: float) -> torch.Tensor:
    """hard targets (..., 2) -> state index (...) of the (t0, t1) tick pair, ticks clamped to the grid."""
    a = torch.round(y[..., 0] / u).clamp(TMIN, TMAX)
    b = torch.round(y[..., 1] / u).clamp(TMIN, TMAX)
    return ((a - TMIN) * NT + (b - TMIN)).long()


class CoarseGRU(NL.ResConnectomeAuxiliaryGRU):
    is_coarse = True

    def __init__(self, *args, joint_mid: int = 128, unit: float = float(NL.UNITS[3]), readout_eps: float = 1e-3, **kw):
        super().__init__(*args, **kw)
        self.joint_mid, self.unit, self.readout_eps = int(joint_mid), float(unit), float(readout_eps)
        self.head_joint = nn.Sequential(nn.Linear(self.hidden_dim, self.joint_mid), nn.GELU(),
                                        nn.Linear(self.joint_mid, NS))
        nn.init.normal_(self.head_joint[-1].weight, std=0.01)
        nn.init.zeros_(self.head_joint[-1].bias)
        V = torch.from_numpy(state_values(self.unit))
        self.register_buffer("V", V)
        self.register_buffer("AV", V.abs() * V)
        self.lambda_joint = 0.3
        self._last: dict = {}

    def coarse_arch(self) -> dict:
        return dict(joint_mid=self.joint_mid, unit=self.unit, readout_eps=self.readout_eps)

    def readout(self, logits: torch.Tensor) -> torch.Tensor:
        p = torch.softmax(logits.float(), -1)
        num = p @ self.AV.t()
        den = p @ self.V.abs().t() + self.readout_eps
        return num / den

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        logits = self.head_joint(h)
        y = self.readout(logits)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        self._last = dict(logits=logits) if self.training else {}
        return y, p, d, nhs


def from_base(model: NL.ResConnectomeAuxiliaryGRU, **kw) -> CoarseGRU:
    m = CoarseGRU(**model.arch(), **kw)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("head_joint.", "V", "AV")) for k in missing), (missing, unexpected)
    return m


class CoarseMixGRU(CoarseGRU):
    """ALL-CLASS model with the coarse joint head: y = P(coarse) * joint readout + (1 - P(coarse)) * head_direct,
    P(coarse) from head_class (4 tick classes, trained on the target-derived class; at test time it reads the class
    from the GRU state, so no targets are needed to route)."""
    is_mix = True

    def __init__(self, *args, class_mid: int = 64, mix: bool = True, **kw):
        super().__init__(*args, **kw)
        self.class_mid = int(class_mid)
        self.head_class = nn.Sequential(nn.Linear(self.hidden_dim, self.class_mid), nn.GELU(),
                                        nn.Linear(self.class_mid, 4))
        self.lambda_class = 0.1

    def coarse_arch(self) -> dict:
        return dict(super().coarse_arch(), class_mid=self.class_mid, mix=True)

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        yd = self.head_direct(h).float()
        lj = self.head_joint(h)
        lc = self.head_class(h)
        pc = torch.softmax(lc.float(), -1)[..., 3:4]
        y = pc * self.readout(lj) + (1.0 - pc) * yd
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        self._last = dict(logits=lj, cls_logits=lc) if self.training else {}
        return y, p, d, nhs


def mix_from_base(model: NL.ResConnectomeAuxiliaryGRU, **kw) -> CoarseMixGRU:
    m = CoarseMixGRU(**model.arch(), **kw)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("head_joint.", "head_class.", "V", "AV")) for k in missing), \
        (missing, unexpected)
    return m


def classes_from_targets(Y: torch.Tensor) -> torch.Tensor:
    """(B, T, 2) hard targets -> (B,) tick class (torch version of NL.unit_class_from_targets; training only)."""
    v = Y[:, NL.WARMUP:NL.WARMUP + 5000].abs().reshape(Y.shape[0], -1).float()
    nz = (v > 1e-6).float()
    res = []
    for u in NL.UNITS:
        r = (v / float(u) - torch.round(v / float(u))).abs()
        res.append((r * nz).sum(1) / nz.sum(1).clamp_min(1.0))
    return torch.stack(res, 1).argmin(1)


def mix_loss(model: CoarseMixGRU, Y: torch.Tensor, s: torch.Tensor, sl: slice) -> torch.Tensor:
    lg, lc = model._last["logits"].float(), model._last["cls_logits"].float()
    y = Y[:, sl].float()
    cls = classes_from_targets(Y)
    co = (cls == 3).float()[:, None]
    idx = state_index(y, model.unit)
    w = s[:, sl].float() * (y.clamp(-2, 2).abs().sum(-1) / 2 + 0.1) * co
    ce_j = F.cross_entropy(lg.reshape(-1, NS), idx.reshape(-1), reduction="none").view_as(w)
    lj = (w * ce_j).sum() / w.sum().clamp_min(1e-6)
    wc = (s[:, sl] > 0).float()
    tgt = cls[:, None].expand_as(wc)
    ce_c = F.cross_entropy(lc.reshape(-1, 4), tgt.reshape(-1), reduction="none").view_as(wc)
    lcl = (wc * ce_c).sum() / wc.sum().clamp_min(1.0)
    if torch.is_grad_enabled():
        with torch.no_grad():
            a = MON["acc"]
            if float(w.sum()) > 0:
                a["ce"] = a.get("ce", 0.0) + float(lj)
                a["acc"] = a.get("acc", 0.0) + float((w * (lg.argmax(-1) == idx).float()).sum() / w.sum())
                a["nj"] = a.get("nj", 0) + 1
            a["cacc"] = a.get("cacc", 0.0) + float((wc * (lc.argmax(-1) == tgt).float()).sum() / wc.sum().clamp_min(1.0))
            a["pco"] = a.get("pco", 0.0) + float((torch.softmax(lc, -1)[..., 3] * wc).sum() / wc.sum().clamp_min(1.0))
        MON["n"] += 1
        if MON["log"] is not None and MON["n"] % MON["every"] == 0:
            nj = max(a.get("nj", 0), 1)
            MON["log"](f"  coarse mix (last {MON['every']} chunks): joint CE {a.get('ce', 0) / nj:.3f}, joint state accuracy "
                       f"{100 * a.get('acc', 0) / nj:.1f}% (coarse rows) | tick-class accuracy {100 * a['cacc'] / MON['every']:.1f}%, "
                       f"mean P(coarse) {a['pco'] / MON['every']:.2f}")
            MON["acc"] = {}
    model._last = {}
    return model.lambda_joint * lj + model.lambda_class * lcl


class GroupHeadGRU(NL.ResConnectomeAuxiliaryGRU):
    """ALL-CLASS model with one regression head PER TICK CLASS: y = sum_c P(c) * head_c(h), P from head_class (trained
    on the target-derived class; reads the class from the GRU state, so test-time valid). Group heads start as copies of
    head_direct (from_base), so the model starts exactly at the init checkpoint; head_direct itself is unused."""
    is_coarse = True
    is_group = True

    def __init__(self, *args, class_mid: int = 64, group: bool = True, **kw):
        super().__init__(*args, **kw)
        self.class_mid = int(class_mid)
        mk = lambda: nn.Sequential(nn.Linear(self.hidden_dim, self.head_dim), nn.GELU(),  # noqa: E731
                                   nn.Dropout(self.dropout) if self.dropout > 0 else nn.Identity(),
                                   nn.Linear(self.head_dim, self.output_dim))
        self.group_heads = nn.ModuleList([mk() for _ in range(4)])
        self.head_class = nn.Sequential(nn.Linear(self.hidden_dim, self.class_mid), nn.GELU(),
                                        nn.Linear(self.class_mid, 4))
        self.lambda_class = 0.1
        self._last: dict = {}

    def coarse_arch(self) -> dict:
        return dict(class_mid=self.class_mid, group=True)

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        yk = torch.stack([hd(h).float() for hd in self.group_heads], -2)        # (B, T, 4, 2)
        lc = self.head_class(h)
        pc = torch.softmax(lc.float(), -1)
        y = (pc.unsqueeze(-1) * yk).sum(-2)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        self._last = dict(cls_logits=lc) if self.training else {}
        return y, p, d, nhs


def group_from_base(model: NL.ResConnectomeAuxiliaryGRU, copy_head: bool = True, **kw) -> GroupHeadGRU:
    m = GroupHeadGRU(**model.arch(), **kw)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("group_heads.", "head_class.")) for k in missing), (missing, unexpected)
    if copy_head:
        with torch.no_grad():
            for hd in m.group_heads:
                hd.load_state_dict(model.head_direct.state_dict())
    return m


def group_loss(model: GroupHeadGRU, Y: torch.Tensor, s: torch.Tensor, sl: slice) -> torch.Tensor:
    lc = model._last["cls_logits"].float()
    cls = classes_from_targets(Y)
    wc = (s[:, sl] > 0).float()
    tgt = cls[:, None].expand_as(wc)
    ce = F.cross_entropy(lc.reshape(-1, 4), tgt.reshape(-1), reduction="none").view_as(wc)
    loss = (wc * ce).sum() / wc.sum().clamp_min(1.0)
    if torch.is_grad_enabled():
        with torch.no_grad():
            a = MON["acc"]
            a["cacc"] = a.get("cacc", 0.0) + float((wc * (lc.argmax(-1) == tgt).float()).sum() / wc.sum().clamp_min(1.0))
        MON["n"] += 1
        if MON["log"] is not None and MON["n"] % MON["every"] == 0:
            MON["log"](f"  group heads (last {MON['every']} chunks): tick-class accuracy {100 * a['cacc'] / MON['every']:.1f}%")
            MON["acc"] = {}
    model._last = {}
    return model.lambda_class * loss


class AdapterHeadGRU(NL.ResConnectomeAuxiliaryGRU):
    """ALL-CLASS model: SHARED regression head + a small per-tick-class CORRECTION:
    y = head_direct(h) + sum_c P(c) * adapter_c(h); P from head_class (test-time valid). Adapters are tiny
    (Linear(H, adapter_mid) -> GELU -> Linear(adapter_mid, 2)) with a zero-initialised last layer, so the model starts
    exactly at the shared-head model; an L2 penalty on the routed correction (lambda_adapt) keeps it small unless a
    class benefits."""
    is_coarse = True
    is_adapter = True

    def __init__(self, *args, class_mid: int = 64, adapter_mid: int = 32, adapter: bool = True, **kw):
        super().__init__(*args, **kw)
        self.class_mid, self.adapter_mid = int(class_mid), int(adapter_mid)
        self.adapters = nn.ModuleList()
        for _ in range(4):
            ad = nn.Sequential(nn.Linear(self.hidden_dim, self.adapter_mid), nn.GELU(), nn.Linear(self.adapter_mid, self.output_dim))
            nn.init.zeros_(ad[-1].weight)
            nn.init.zeros_(ad[-1].bias)
            self.adapters.append(ad)
        self.head_class = nn.Sequential(nn.Linear(self.hidden_dim, self.class_mid), nn.GELU(),
                                        nn.Linear(self.class_mid, 4))
        self.lambda_class, self.lambda_adapt = 0.1, 0.2
        self._last: dict = {}

    def coarse_arch(self) -> dict:
        return dict(class_mid=self.class_mid, adapter_mid=self.adapter_mid, adapter=True)

    def forward_seq(self, feats, hs):
        h, nhs = self.backbone(feats, hs)
        ys = self.head_direct(h).float()
        lc = self.head_class(h)
        pc = torch.softmax(lc.float(), -1)
        corr = (pc.unsqueeze(-1) * torch.stack([ad(h).float() for ad in self.adapters], -2)).sum(-2)
        y = ys + corr
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        self._last = dict(cls_logits=lc, corr=corr) if self.training else {}
        return y, p, d, nhs


def adapter_from_base(model: NL.ResConnectomeAuxiliaryGRU, **kw) -> AdapterHeadGRU:
    m = AdapterHeadGRU(**model.arch(), **kw)
    missing, unexpected = m.load_state_dict(model.state_dict(), strict=False)
    assert not unexpected and all(k.startswith(("adapters.", "head_class.")) for k in missing), (missing, unexpected)
    with torch.no_grad():                       # from_state_dict loading must not overwrite the zero init
        for ad in m.adapters:
            nn.init.zeros_(ad[-1].weight)
            nn.init.zeros_(ad[-1].bias)
    return m


def adapter_loss(model: AdapterHeadGRU, Y: torch.Tensor, s: torch.Tensor, sl: slice) -> torch.Tensor:
    lc, corr = model._last["cls_logits"].float(), model._last["corr"].float()
    cls = classes_from_targets(Y)
    wc = (s[:, sl] > 0).float()
    tgt = cls[:, None].expand_as(wc)
    ce = F.cross_entropy(lc.reshape(-1, 4), tgt.reshape(-1), reduction="none").view_as(wc)
    lcl = (wc * ce).sum() / wc.sum().clamp_min(1.0)
    pen = (wc.unsqueeze(-1) * corr.square()).sum() / (2 * wc.sum().clamp_min(1.0))
    if torch.is_grad_enabled():
        with torch.no_grad():
            a = MON["acc"]
            a["cacc"] = a.get("cacc", 0.0) + float((wc * (lc.argmax(-1) == tgt).float()).sum() / wc.sum().clamp_min(1.0))
            for c in range(4):
                sel = (cls == c)
                if bool(sel.any()):
                    wsel = wc[sel]
                    rms = float(torch.sqrt((wsel.unsqueeze(-1) * corr[sel].square()).sum() / (2 * wsel.sum().clamp_min(1.0))))
                    a[f"c{c}"] = a.get(f"c{c}", 0.0) + rms
                    a[f"n{c}"] = a.get(f"n{c}", 0) + 1
        MON["n"] += 1
        if MON["log"] is not None and MON["n"] % MON["every"] == 0:
            rms = " ".join(f"{nm} {a.get(f'c{c}', 0.0) / max(a.get(f'n{c}', 0), 1):.3f}"
                           for c, nm in enumerate(["fine", "u.241", "u.469", "coarse"]))
            MON["log"](f"  adapters (last {MON['every']} chunks): tick-class accuracy {100 * a['cacc'] / MON['every']:.1f}% | "
                       f"rms correction by class: {rms}")
            MON["acc"] = {}
    model._last = {}
    return model.lambda_class * lcl + model.lambda_adapt * pen


def joint_loss(model: CoarseGRU, Y: torch.Tensor, s: torch.Tensor, sl: slice) -> torch.Tensor:
    if getattr(model, "is_adapter", False):
        return adapter_loss(model, Y, s, sl)
    if getattr(model, "is_group", False):
        return group_loss(model, Y, s, sl)
    if getattr(model, "is_mix", False):
        return mix_loss(model, Y, s, sl)
    lg = model._last["logits"].float()
    y = Y[:, sl].float()
    idx = state_index(y, model.unit)
    w = s[:, sl].float() * (y.clamp(-2, 2).abs().sum(-1) / 2 + 0.1)
    ce = F.cross_entropy(lg.reshape(-1, NS), idx.reshape(-1), reduction="none").view_as(w)
    loss = (w * ce).sum() / w.sum().clamp_min(1e-6)
    if torch.is_grad_enabled():
        with torch.no_grad():
            acc = (w * (lg.argmax(-1) == idx).float()).sum() / w.sum().clamp_min(1e-6)
        a = MON["acc"]
        a["ce"] = a.get("ce", 0.0) + float(loss)
        a["acc"] = a.get("acc", 0.0) + float(acc)
        MON["n"] += 1
        if MON["log"] is not None and MON["n"] % MON["every"] == 0:
            MON["log"](f"  joint state head (last {MON['every']} chunks): cross-entropy {a['ce'] / MON['every']:.3f}, "
                       f"weighted state accuracy {100 * a['acc'] / MON['every']:.1f}%")
            MON["acc"] = {}
    model._last = {}
    return model.lambda_joint * loss


def has_coarse(path) -> bool:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    return isinstance(ck, dict) and "coarse" in ck


def load_coarse_checkpoint(path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = dict(ck["arch"], dropout=dropout)
    cfg = dict(ck["coarse"])
    mix = cfg.pop("mix", False)
    group = cfg.pop("group", False)
    adapter = cfg.pop("adapter", False)
    m = (AdapterHeadGRU if adapter else GroupHeadGRU if group else CoarseMixGRU if mix else CoarseGRU)(**arch, **cfg)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    used = "raw"
    if weights in ("ema", "auto") and "ema_state_dict" in ck:
        params = list(m.parameters())
        shadow = ck["ema_state_dict"]["shadow"]
        assert len(params) == len(shadow)
        with torch.no_grad():
            for p_, sh in zip(params, shadow):
                p_.copy_(sh)
        used = "ema"
    meta = dict(path=str(path), md5=NL.md5_file(path), format="next+coarse", weights_used=used, arch=arch,
                coarse=ck["coarse"], epoch=ck.get("epoch"), best_val_wp=ck.get("best_val_wp"),
                has_optimizer="optimizer_state_dict" in ck)
    return m.to(device), ck, meta


def train_classes() -> np.ndarray:
    return np.load(NL.TOOLKIT / "folds" / "train_unit_class.npy")
