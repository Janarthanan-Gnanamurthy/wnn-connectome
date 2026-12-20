"""GRU-LA-E: highway GRU -> local+event MQA attention (KV caches carried across TBPTT chunks) -> highway GRU -> head.

design_attention reference implementation (NOT trained; no weights saved). Contents:
  LocalEventAttention  chunked training/inference block, exact match to row-by-row streaming (see selftest()).
                       Keys per query row t: last W=64 rows (incl. t), last E=16 "event" rows <= t
                       (i0 quote change or a6 change marker), 1 learned sink.  MQA: 4 query heads x 32, one K/V head x 32.
                       Biases: ALiBi on row age (local), learned per-(head,rank) bias - softplus(s_h)*log1p(age) (events),
                       learned per-head sink bias.  Output projection zero-initialised (block starts as identity).
                       mode="teacher": band extended to rows t+1..t+K (K=25) with teacher-only future-offset biases and
                       a teacher query embedding (dual-mode in-place distillation; training only).
  StreamRef            row-by-row reference (what the C engine does), used by selftest().
  GRULA                full model: stream features (336) -> LN -> Linear 128 -> HighwayGRU -> attention -> HighwayGRU
                       -> LN -> head_direct (+ head_p / head_delta aux) ; state = (h1, h2, attention cache[, teacher h2]).
Event flag (must be bit-identical in C): ev_t = any(x_t[i0 price cols 0:22] != x_{t-1}[0:22]) or x_t[a6] < -5.19.
"""
import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F

W_LOCAL, N_EVENT, N_HEAD, D_HEAD, K_FUT = 64, 16, 4, 32, 25
NEG = -1e9   # finite mask value (exactly 0 after softmax in fp32; avoids NaN rows)


def event_flags(X, price_cols=slice(0, 22), a6_col=110, floor=-5.19):
    """X (B,T,112) raw rows of one sequence chunk (row 0 of the sequence has no predecessor -> price flag 0)."""
    ev = torch.zeros(X.shape[:2], dtype=torch.bool, device=X.device)
    ev[:, 1:] = (X[:, 1:, price_cols] != X[:, :-1, price_cols]).any(-1)
    return ev | (X[:, :, a6_col] < floor)


class LocalEventAttention(nn.Module):
    def __init__(self, d=128, nh=N_HEAD, dh=D_HEAD, W=W_LOCAL, E=N_EVENT, K=K_FUT):
        super().__init__()
        self.d, self.nh, self.dh, self.W, self.E, self.K = d, nh, dh, W, E, K
        self.norm = nn.LayerNorm(d)
        self.wq = nn.Linear(d, nh * dh, bias=False)
        self.wk = nn.Linear(d, dh, bias=False)
        self.wv = nn.Linear(d, dh, bias=False)
        self.wo = nn.Linear(nh * dh, d)
        nn.init.zeros_(self.wo.weight); nn.init.zeros_(self.wo.bias)
        self.register_buffer("alibi", torch.tensor([2.0 ** (-2 * (h + 1)) for h in range(nh)]))  # 1/4,1/16,1/64,1/256
        self.ev_bias = nn.Parameter(torch.zeros(nh, E))
        self.ev_slope = nn.Parameter(torch.full((nh,), -2.0))     # softplus(-2) ~ 0.13 per log-row
        self.sink_k = nn.Parameter(torch.zeros(dh)); self.sink_v = nn.Parameter(torch.zeros(dh))
        self.sink_b = nn.Parameter(torch.zeros(nh))
        # teacher-only parameters (unused in student mode / at inference)
        self.fut_bias = nn.Parameter(torch.zeros(nh, K))
        self.teach_q = nn.Parameter(torch.zeros(d))

    def empty_cache(self, B, device, dtype=torch.float32):
        z = lambda n: torch.zeros(B, n, self.dh, device=device, dtype=dtype)
        m1 = lambda n: torch.full((B, n), -1, device=device, dtype=torch.long)
        return dict(lk=z(self.W - 1), lv=z(self.W - 1), lpos=m1(self.W - 1), ek=z(self.E), ev=z(self.E), epos=m1(self.E))

    def forward(self, u, evf, cache, t0, mode="student", u_fut=None, seq_len=20000):
        """u (B,T,d) block-1 output rows t0..t0+T-1; evf (B,T) bool; cache from previous chunk (detached by caller).
        teacher mode: u_fut (B,K,d) block-1 outputs of rows t0+T..t0+T+K-1 (zeros past the sequence end).
        returns (u + attn, new_cache)  [new_cache only meaningful in student mode]."""
        B, T, _ = u.shape
        W, E, nh, dh = self.W, self.E, self.nh, self.dh
        dev = u.device
        z = self.norm(u)
        zq = z + self.teach_q if mode == "teacher" else z
        q = self.wq(zq).view(B, T, nh, dh) / math.sqrt(dh)
        k, v = self.wk(z), self.wv(z)
        pos = t0 + torch.arange(T, device=dev).view(1, T).expand(B, T)
        # ---- local band: rows t-W+1 .. t  (teacher: .. t+K)
        Kc = torch.cat([cache["lk"], k], 1); Vc = torch.cat([cache["lv"], v], 1); Pc = torch.cat([cache["lpos"], pos], 1)
        Lb = W
        if mode == "teacher":
            assert u_fut is not None and u_fut.shape[1] == self.K
            zf = self.norm(u_fut)
            fpos = t0 + T + torch.arange(self.K, device=dev).view(1, -1).expand(B, -1)
            fpos = torch.where(fpos < seq_len, fpos, torch.full_like(fpos, -1))
            Kc = torch.cat([Kc, self.wk(zf)], 1); Vc = torch.cat([Vc, self.wv(zf)], 1); Pc = torch.cat([Pc, fpos], 1)
            Lb = W + self.K
        idx = torch.arange(T, device=dev).view(T, 1) + torch.arange(Lb, device=dev).view(1, Lb)   # (T,Lb) into Kc
        kl, vl, pl = Kc[:, idx], Vc[:, idx], Pc[:, idx]                                          # (B,T,Lb,·)
        age = pos.unsqueeze(-1) - pl                                                              # (B,T,Lb) >0 past
        s_loc = torch.einsum("bthd,btld->bthl", q, kl)
        bias = -self.alibi.view(1, 1, nh, 1) * age.clamp_min(0).unsqueeze(2).to(q.dtype)
        if mode == "teacher":
            fb = torch.zeros(nh, Lb, device=dev); fb[:, W:] = self.fut_bias                      # offsets +1..+K
            bias = bias + fb.view(1, 1, nh, Lb)
        valid = (pl >= 0).unsqueeze(2)
        s_loc = torch.where(valid, s_loc + bias, torch.full_like(s_loc, NEG))
        # ---- event slots: the E most recent event rows <= t (from cache + chunk)
        order = torch.argsort((~evf).long() * T + torch.arange(T, device=dev).view(1, T), dim=1)  # events first
        oi = order.unsqueeze(-1).expand(-1, -1, dh)
        ks, vs, ps = torch.gather(k, 1, oi), torch.gather(v, 1, oi), torch.gather(pos, 1, order)
        CK = torch.cat([cache["ek"], ks], 1); CV = torch.cat([cache["ev"], vs], 1); CP = torch.cat([cache["epos"], ps], 1)
        ce = torch.cumsum(evf.long(), 1)                                                          # (B,T)
        r = torch.arange(E, device=dev).view(1, 1, E)                                             # 0 = newest
        eidx = E + ce.unsqueeze(-1) - r - 1                                                       # (B,T,E)
        bidx = torch.arange(B, device=dev).view(B, 1, 1)
        ke, ve, pe = CK[bidx, eidx], CV[bidx, eidx], CP[bidx, eidx]
        s_ev = torch.einsum("bthd,bted->bthe", q, ke)
        eage = (pos.unsqueeze(-1) - pe).clamp_min(0).to(q.dtype).unsqueeze(2)
        s_ev = s_ev + self.ev_bias.view(1, 1, nh, E) - F.softplus(self.ev_slope).view(1, 1, nh, 1) * torch.log1p(eage)
        s_ev = torch.where((pe >= 0).unsqueeze(2), s_ev, torch.full_like(s_ev, NEG))
        # ---- sink
        s_sk = torch.einsum("bthd,d->bth", q, self.sink_k).unsqueeze(-1) + self.sink_b.view(1, 1, nh, 1)
        a = torch.softmax(torch.cat([s_loc, s_ev, s_sk], -1), -1)
        o = torch.einsum("bthl,btld->bthd", a[..., :Lb], vl) + torch.einsum("bthe,bted->bthd", a[..., Lb:Lb + E], ve) \
            + a[..., -1:] * self.sink_v
        out = u + self.wo(o.reshape(B, T, nh * dh))
        new_cache = None
        if mode == "student":
            new_cache = dict(lk=Kc[:, T:T + W - 1], lv=Vc[:, T:T + W - 1], lpos=Pc[:, T:T + W - 1])
            last = E + ce[:, -1:] - torch.arange(E - 1, -1, -1, device=dev).view(1, E) - 1          # oldest -> newest
            bi = torch.arange(B, device=dev).view(B, 1)
            new_cache.update(ek=CK[bi, last], ev=CV[bi, last], epos=CP[bi, last])
        return out, new_cache


class StreamRef:
    """Row-by-row reference of LocalEventAttention in student mode (mirrors the C engine's ring buffers)."""

    def __init__(self, att: LocalEventAttention):
        self.a = att
        self.loc = []    # list of (k, v, pos), at most W
        self.evs = []    # list of (k, v, pos), at most E
        self.t = 0

    @torch.no_grad()
    def step(self, u, ev):
        a = self.a
        z = a.norm(u)
        q = (a.wq(z) / math.sqrt(a.dh)).view(a.nh, a.dh)
        k, v = a.wk(z), a.wv(z)
        self.loc = (self.loc + [(k, v, self.t)])[-a.W:]
        if ev:
            self.evs = (self.evs + [(k, v, self.t)])[-a.E:]
        scores, vals = [], []
        for (kk, vv, p) in self.loc:
            scores.append(q @ kk - a.alibi * (self.t - p)); vals.append(vv)
        nE = len(self.evs)
        for r in range(a.E):            # r = 0 newest
            if r < nE:
                kk, vv, p = self.evs[nE - 1 - r]
                scores.append(q @ kk + a.ev_bias[:, r] - F.softplus(a.ev_slope) * math.log1p(self.t - p)); vals.append(vv)
        scores.append(q @ a.sink_k + a.sink_b); vals.append(a.sink_v)
        S = torch.stack(scores, -1)                  # (nh, n)
        P = torch.softmax(S, -1)
        o = P @ torch.stack(vals, 0)                 # (nh, dh)
        self.t += 1
        return u + a.wo(o.reshape(-1))


def selftest(B=2, T=1300, chunk=250, seed=0):
    torch.manual_seed(seed)
    att = LocalEventAttention().double()
    with torch.no_grad():                               # random non-trivial parameters
        for p_ in att.parameters():
            p_.copy_(torch.randn_like(p_) * 0.3)
    u = torch.randn(B, T, 128, dtype=torch.float64)
    evf = torch.rand(B, T) < 0.12
    evf[1, :400] = False                                # long quiet stretch: event slots older than one chunk
    # chunked
    cache = att.empty_cache(B, "cpu", torch.float64)
    outs = []
    for s in range(0, T, chunk):
        o, cache = att(u[:, s:s + chunk], evf[:, s:s + chunk], cache, s)
        cache = {kk: vv.detach() for kk, vv in cache.items()}
        outs.append(o)
    oc = torch.cat(outs, 1)
    # streaming reference
    err = 0.0
    for b in range(B):
        ref = StreamRef(att)
        ro = torch.stack([ref.step(u[b, t], bool(evf[b, t])) for t in range(T)], 0)
        err = max(err, float((ro - oc[b]).abs().max()))
    # causality: perturb rows > t0 and check rows <= t0 unchanged (student mode)
    t_cut = 777
    u2 = u.clone(); u2[:, t_cut + 1:] += torch.randn_like(u2[:, t_cut + 1:])
    ev2 = evf.clone(); ev2[:, t_cut + 1:] = ~ev2[:, t_cut + 1:]
    o2, _ = att(u2, ev2, att.empty_cache(B, "cpu", torch.float64), 0)
    o1, _ = att(u, evf, att.empty_cache(B, "cpu", torch.float64), 0)
    leak = float((o2[:, :t_cut + 1] - o1[:, :t_cut + 1]).abs().max())
    # teacher mode runs and DOES depend on the next K rows only
    uf = torch.zeros(B, K_FUT, 128, dtype=torch.float64)
    ot, _ = att(u[:, :500], evf[:, :500], att.empty_cache(B, "cpu", torch.float64), 0, mode="teacher", u_fut=uf)
    u3 = u.clone(); u3[:, 300:326] += torch.randn_like(u3[:, 300:326])
    ot3, _ = att(u3[:, :500], evf[:, :500], att.empty_cache(B, "cpu", torch.float64), 0, mode="teacher", u_fut=uf)
    sees_future = float((ot3[:, 274] - ot[:, 274]).abs().max())      # row 274 sees rows up to 299 only -> 0
    sees_future2 = float((ot3[:, 280] - ot[:, 280]).abs().max())     # row 280 sees row 300..305 -> >0
    return dict(chunked_vs_stream_maxabs=err, causal_leak_maxabs=leak,
                teacher_row274_change=sees_future, teacher_row280_change=sees_future2)


class HighwayGRUBlock(nn.Module):
    """== nextlib.HighwayGRUBlock (same parameter names, so ckbest/T0 block weights load by name)."""

    def __init__(self, d, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d); self.gru = nn.GRU(d, d, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(2 * d, d); nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(self, x, h, carry_at=None):
        """carry_at=T: also return the GRU hidden after row T-1 (for look-ahead extended chunks)."""
        out, nh = self.gru(self.norm(x), h)
        if carry_at is not None:
            nh = out[:, carry_at - 1].unsqueeze(0)
        od = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([x, od], -1)))
        return (1 - g) * x + g * od, nh


class GRULA(nn.Module):
    def __init__(self, in_dim=336, d=128, head_dim=64, dropout=0.1):
        super().__init__()
        self.in_norm = nn.LayerNorm(in_dim); self.input_proj = nn.Linear(in_dim, d)
        self.blocks = nn.ModuleList([HighwayGRUBlock(d, dropout), HighwayGRUBlock(d, dropout)])
        self.out_norm = nn.LayerNorm(d)
        self.head_direct = nn.Sequential(nn.Linear(d, head_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(head_dim, 2))
        self.head_p = nn.Sequential(nn.Linear(d, head_dim), nn.GELU(), nn.Linear(head_dim, 2))
        self.head_delta = nn.Sequential(nn.Linear(d, head_dim), nn.GELU(), nn.Linear(head_dim, 2))
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight); nn.init.zeros_(self.head_delta[-1].bias)
        # built LAST so every base parameter gets the same seeded init as the nextlib GRU control (paired arms);
        # base parameter names == nextlib.ResConnectomeAuxiliaryGRU, so T0/ckbest weights load with strict=False.
        self.attn = LocalEventAttention(d)
        self.d = d

    def init_state(self, B, dev, teacher=False):
        z = lambda: torch.zeros(1, B, self.d, device=dev)
        st = dict(h1=z(), h2=z(), cache=self.attn.empty_cache(B, dev))
        if teacher:
            st["h2T"] = z()
        return st

    def heads(self, x):
        h = self.out_norm(x)
        return self.head_direct(h), self.head_p(h), (self.head_delta(h) if self.training else None)

    def forward_chunk(self, feats, evf, st, t0, feats_fut=None, evf_fut=None, teacher=False, seq_len=20000):
        """feats (B,T,336) rows t0..t0+T-1; teacher=True also needs feats_fut (B,K,336) = rows t0+T..t0+T+K-1
        (zero-padded past the end).  Block 1 runs over T+K rows but carries its hidden from row t0+T-1."""
        B, T, _ = feats.shape
        x = self.input_proj(self.in_norm(feats if feats_fut is None else torch.cat([feats, feats_fut], 1)))
        u, h1_next = self.blocks[0](x, st["h1"], carry_at=T)
        uS = u[:, :T]
        aS, cache = self.attn(uS, evf, st["cache"], t0, mode="student")
        y2, h2 = self.blocks[1](aS, st["h2"])
        outS = self.heads(y2)
        new = dict(h1=h1_next.detach(), h2=h2.detach(), cache={k: v.detach() for k, v in cache.items()})
        outT = None
        if teacher:
            aT, _ = self.attn(uS, evf, st["cache"], t0, mode="teacher", u_fut=u[:, T:T + self.attn.K], seq_len=seq_len)
            y2T, h2T = self.blocks[1](aT, st["h2T"])
            outT = self.heads(y2T)
            new["h2T"] = h2T.detach()
        return outS, outT, new


def dual_mode_targets(y, pT, alpha):
    """student target y~ = alpha*clip(y) + (1-alpha)*sg(teacher); weights stay on hard |clip(y)|."""
    return alpha * y.clamp(-2, 2) + (1 - alpha) * pT.detach().clamp(-2, 2)


if __name__ == "__main__":
    print(selftest())
    m = GRULA()
    print("params", sum(p.numel() for p in m.parameters()),
          "attention params", sum(p.numel() for p in m.attn.parameters()))
    sys.exit(0)
