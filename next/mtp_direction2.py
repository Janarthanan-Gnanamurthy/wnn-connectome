"""Control for the forecast-confirmed jump filter: the same filter driven by the CURRENT prediction p (no MTP needed)
and the decode-only gate points, all on the score / exact-peaks plane. H, inference only."""
import sys
from pathlib import Path
import numpy as np
import torch
NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
import nextlib as NL  # noqa: E402
import mtp as MTP  # noqa: E402
RUNS = NEXT / "runs"
A_RUN = [p for p in sorted(RUNS.glob("ftMTP_A_H_2*")) if "ABORTED" not in p.name][-1]
H = NL.heldout_groups()
n, T, W0 = len(H), NL.SEQ_LEN, NL.WARMUP
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
model, _, _ = MTP.load_mtp_checkpoint(A_RUN / "checkpoints" / "epoch003.pt", weights="ema", device=dev)
model.eval()
K = model.mtp_offsets
P = np.zeros((n, T, 2), np.float32); FY = np.zeros((n, T, len(K), 2), np.float32)
Y = np.zeros((n, T, 2), np.float32); M = np.zeros((n, T), bool)
i0 = 0
with torch.no_grad():
    for b in NL.BatchLoader(NL.SeqReader(), [("valid", int(g)) for g in H], 32, shuffle_seed=None, prefetch=1):
        Xn = b["X"]; B = Xn.shape[0]
        feats = NL.model_inputs(torch.from_numpy(Xn).to(dev), model.input_variant, exact_ema=NL.ema_exact_np(Xn))
        hs = model.zero_hidden(B, dev)
        for s in range(0, T, 1000):
            y, _, _, hs = model.forward_seq(feats[:, s:s + 1000], hs)
            P[i0:i0 + B, s:s + 1000] = y.float().cpu().numpy()
            FY[i0:i0 + B, s:s + 1000] = model._last["fy"].float().view(B, -1, len(K), 2).cpu().numpy()
        Y[i0:i0 + B], M[i0:i0 + B] = b["Y"], b["S"]; i0 += B
np.savez_compressed(RUNS / "mtp_20261106" / "direction_A_e3.npz", P=P, FY=FY)
Yc, Pc, Fc = np.clip(Y, -2, 2), np.clip(P, -2, 2), np.clip(FY, -2, 2)
U = np.asarray(NL.UNITS, np.float32)[NL.valid_classes()[H]][:, None, None]
half = np.arange(n) % 2 == 0
def metrics(S):
    Sc = np.clip(S, -2, 2)
    pr = np.concatenate([Sc[:, :1], Sc[:, :-1]], 1)
    jm = np.abs(Sc - pr) > 1e-6; jm[:, :W0 + 1] = False
    bd = jm & (np.abs(Sc - Yc) > np.abs(pr - Yc) + 1e-6)
    hit = np.rint(Sc / U) == np.rint(Yc / U)
    big, bigo = np.abs(Yc) >= 1, np.abs(Sc) >= 1
    return dict(wp=NL.wp_official(Y, S, M)["wp"], wpA=NL.wp_official(Y[half], S[half], M[half])["wp"],
                wpB=NL.wp_official(Y[~half], S[~half], M[~half])["wp"], jumps=1000 * jm[:, W0:].mean(),
                bad=100 * bd.sum() / max(jm.sum(), 1), peaks=hit[big].mean(), prec=hit[bigo].mean())
def confirm(S, ref, mt):
    Sc = np.clip(S, -2, 2); out = Sc.copy(); mg = mt * U[:, 0, :]
    for t in range(W0 + 1, T):
        cur, want = out[:, t - 1], Sc[:, t]
        mv = np.abs(want - cur) > 1e-6
        ok = (np.sign(ref[:, t] - cur) == np.sign(want - cur)) & (np.abs(ref[:, t] - cur) > mg)
        out[:, t] = np.where(mv & ~ok, cur, want)
    return out
ST = RUNS / "stair_20261104"
rows = []
for nm, f in (("latch, no gate", "latch_g2_H.npy"), ("gate tau 0.3 (decoding)", "latchconf_g2_t0.3_k0.2_H.npy"),
              ("gate learned (decoding)", "latchconf_g2_learned_H.npy"), ("gate tau 0.2 (decoding)", "latchconf_g2_t0.2_k0.1_H.npy")):
    rows.append(("gate", nm, metrics(np.load(ST / f).astype(np.float32))))
A = np.load(ST / "latchconf_g2_t0.2_k0.1_H.npy").astype(np.float32)
for mt in (0.0, 0.25, 0.5, 0.75, 1.0):
    rows.append(("mtp", f"tau 0.2 + MTP +8 forecast confirms (margin {mt})", metrics(confirm(A, Fc[:, :, 0], mt))))
    rows.append(("ctrl", f"tau 0.2 + current prediction confirms (margin {mt})", metrics(confirm(A, Pc, mt))))
print(f"{'':6s}{'staircase':52s} {'H WP':>7s} {'jumps/1k':>9s} {'bad':>6s} {'exact peaks':>12s} {'precision':>10s}")
for kind, nm, r in rows:
    print(f"{kind:6s}{nm:52s} {r['wp']:7.4f} {r['jumps']:9.1f} {r['bad']:5.1f}% {r['peaks']:12.3f} {r['prec']:10.3f}")
import json
(RUNS / "mtp_20261106" / "direction_frontier.json").write_text(json.dumps([dict(kind=k, name=nm, **r) for k, nm, r in rows], indent=1))
