"""Tests for the 'Hold & Strike' TwoSpeedGRU (nextlib.TwoSpeedGRU). CPU, tiny sizes, seconds.
  1. chunked forward (hidden carried across 3 chunks) == one full-sequence forward
  2. row-by-row forward (T=1 per call, the C-engine semantics) == full forward
  3. no markers -> the slow lane never moves (head sees the initial slow output for every row)
  4. the slow lane is stepped only on marker rows: perturbing a NON-marker row after the last marker leaves the
     slow-lane state unchanged; perturbing a marker row changes it
  5. causality: perturbing row t leaves every output before t unchanged
  6. gradients reach the slow lane (slow_in, slow blocks) from the loss
  7. checkpoint round trip through NL.load_checkpoint (arch dispatch) and NL.infer_arch_from_state_dict
  8. per-row cost of the planned configs vs the LB-best 3x320 highway
Exit 1 on any failure."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402

torch.manual_seed(0)
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def make(H=32, S=48, L=2, Ls=2):
    m = NL.TwoSpeedGRU(slow_hidden=S, slow_layers=Ls, hidden_dim=H, n_layers=L, head_dim=16, dropout=0.0)
    return m.eval()


def feats(B=3, T=240, rate=0.2, seed=1):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(B, T, 112, generator=g) * 0.5
    mk = torch.rand(B, T, generator=g) < rate
    X[..., NL.A6_COL_RAW] = torch.where(mk, torch.tensor(NL.MARKER_VALUE), X[..., NL.A6_COL_RAW])
    return NL.stream_from_ema(X, NL.ema_fast_torch(X)), mk


m = make()
F, mk = feats()
B, T = mk.shape
with torch.no_grad():
    y_full, _, _, hs_full = m.forward_seq(F, m.zero_hidden(B, "cpu"))
    # 1. chunked
    hs = m.zero_hidden(B, "cpu"); ys = []
    for s in range(0, T, 80):
        y, _, _, hs = m.forward_seq(F[:, s:s + 80], hs); ys.append(y)
    d1 = (torch.cat(ys, 1) - y_full).abs().max().item()
    dh = max((a - b).abs().max().item() for a, b in zip(hs, hs_full))
    check("1 chunked == full", d1 < 1e-5 and dh < 1e-5, f"max|dy| {d1:.1e}, max|dh| {dh:.1e}")
    # 2. row by row
    hs = m.zero_hidden(B, "cpu"); ys = []
    for t in range(T):
        y, _, _, hs = m.forward_seq(F[:, t:t + 1], hs); ys.append(y)
    d2 = (torch.cat(ys, 1) - y_full).abs().max().item()
    check("2 row-by-row == full", d2 < 1e-5, f"max|dy| {d2:.1e}")
    # 3. no markers
    F0, _ = feats(rate=0.0)
    _, _, _, h0 = m.forward_seq(F0, m.zero_hidden(B, "cpu"))
    L, Ls = m.n_layers, m.slow_layers
    still = all(t.abs().max().item() == 0 for t in h0[L:])
    check("3 no markers -> slow lane never moves", still)
    # 4. slow lane stepped only on markers
    F[0, -6:, NL.A6_COL_RAW] = 0.0; mk[0, -6:] = False          # make sure sequence 0 ends with non-marker rows
    b = 0
    last_m = int(torch.nonzero(mk[b]).max())
    nonm = [t for t in range(last_m + 1, T) if not mk[b, t]]
    with torch.no_grad():
        y_full, _, _, _ = m.forward_seq(F, m.zero_hidden(B, "cpu"))
    _, _, _, hA = m.forward_seq(F, m.zero_hidden(B, "cpu"))
    F2 = F.clone(); F2[b, nonm[0], :50] += 3.0
    _, _, _, hB = m.forward_seq(F2, m.zero_hidden(B, "cpu"))
    same = all((a[:, b] - c[:, b]).abs().max().item() < 1e-6 for a, c in zip(hA[L:], hB[L:]))
    fast_moved = max((a[:, b] - c[:, b]).abs().max().item() for a, c in zip(hA[:L], hB[:L]))
    check("4a non-marker row after the last marker: slow state unchanged (fast state moves)", same and fast_moved > 1e-4,
          f"row {nonm[0]}, fast |d| {fast_moved:.2e}")
    F3 = F.clone(); F3[b, last_m, :50] += 3.0
    _, _, _, hC = m.forward_seq(F3, m.zero_hidden(B, "cpu"))
    moved = max((a[:, b] - c[:, b]).abs().max().item() for a, c in zip(hA[L:], hC[L:]))
    check("4b marker row: slow state changes", moved > 1e-4, f"max|d| {moved:.2e}")
    # 5. causality
    t0 = 150
    F4 = F.clone(); F4[:, t0, :] += 2.0
    y4, _, _, _ = m.forward_seq(F4, m.zero_hidden(B, "cpu"))
    dpast = (y4[:, :t0] - y_full[:, :t0]).abs().max().item()
    dnow = (y4[:, t0:] - y_full[:, t0:]).abs().max().item()
    check("5 causal (no change before t)", dpast == 0.0 and dnow > 0, f"before {dpast:.1e}, from t {dnow:.1e}")
# 6. gradients
m.train()
y, p, d, _ = m.forward_seq(F, m.zero_hidden(B, "cpu"))
(y.pow(2).mean() + p.mean() + d.mean()).backward()
gs = m.slow_in.weight.grad.abs().sum().item()
gb = m.slow_blocks[0].gru.weight_hh_l0.grad.abs().sum().item()
check("6 gradients reach the slow lane", gs > 0 and gb > 0, f"|g| slow_in {gs:.2e}, slow GRU {gb:.2e}")
m.eval()
# 7. checkpoint round trip
with tempfile.TemporaryDirectory() as td:
    ck = Path(td) / "epoch001.pt"
    torch.save({"model_state_dict": m.state_dict(), "arch": m.arch(), "epoch": 1}, str(ck))
    m2, _, meta = NL.load_checkpoint(ck, weights="raw")
    with torch.no_grad():
        y2, _, _, _ = m2.eval().forward_seq(F, m2.zero_hidden(B, "cpu"))
        y1, _, _, _ = m.forward_seq(F, m.zero_hidden(B, "cpu"))
    inf = NL.infer_arch_from_state_dict(m.state_dict())
    ok = type(m2).__name__ == "TwoSpeedGRU" and (y2 - y1).abs().max().item() == 0 and inf.get("slow_hidden") == 48 \
        and inf.get("slow_layers") == 2 and inf.get("n_layers") == 2
    check("7 checkpoint round trip + arch inference", ok, f"class {type(m2).__name__}, inferred {inf}")
# 8. cost
ref = 336 * 320 + 3 * 8 * 320 * 320 + 320 * 64
for tag, (Lf, Hf, Lsl, Ssl) in {"HS1 fast 2x256 + slow 3x512": (2, 256, 3, 512),
                                "HS2 fast 3x256 + slow 3x384": (3, 256, 3, 384)}.items():
    mm = NL.TwoSpeedGRU(slow_hidden=Ssl, slow_layers=Lsl, hidden_dim=Hf, n_layers=Lf)
    c = mm.macs_per_row()
    n = sum(p.numel() for k, p in mm.named_parameters() if not k.startswith(("head_p", "head_delta")))
    print(f"      {tag}: params {n / 1e6:.2f}M, MACs/row {c['per_row'] / 1e6:.2f}M = x{c['per_row'] / ref:.2f} of the 3x320 "
          f"highway ({ref / 1e6:.2f}M); slow lane {c['slow'] / 1e6:.2f}M per marker row")
print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
