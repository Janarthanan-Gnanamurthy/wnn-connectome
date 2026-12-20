"""Evaluate a level-head model (level.py) on H and decode its level posteriors into a staircase that moves like the target.

1. load runs/<run>/checkpoints/epoch<E>.pt (EMA weights) as a LevelGRU, run all H sequences, keep per row and target the
   log-posterior over the TRUE tick class's levels (the backbone reads the class at ~99%; the class posterior mass is logged);
2. decode causally (hybrid NN/HMM): evidence = kappa * (log posterior - log level prior), forward filter with the target's
   own row-to-row level transitions, output = most likely level x u. Prior and transitions are fitted on one half of H,
   kappa is tuned there to match the target's jump rate, then the other half is decoded (and vice versa).

    ../venv/Scripts/python.exe level_eval.py --run ftLV03_H --tag LV03
    -> runs/stair_20261104/headdec_<tag>_H.npy (+ headargmax_<tag>_H.npy, per-row argmax without the filter)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nextlib as NL  # noqa: E402
import level as LV  # noqa: E402
import level_decoder as LD  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"
START = NL.WARMUP + 1
KAPPAS = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]


def load_level_model(ck_path: Path, device):
    ck = torch.load(str(ck_path), map_location="cpu", weights_only=False)
    arch = {k: v for k, v in ck["arch"].items() if k in NL._ARCH_KEYS}
    sd0 = ck["model_state_dict"]
    if LV.aux_kind_of(sd0) is not None:
        m = LV.AuxGRU(**arch, aux_kind=LV.aux_kind_of(sd0))
    elif "prototypes" in sd0:
        m = LV.ProtoGRU(**arch, proto_d=sd0["prototypes"].shape[1])
    else:
        mid = sd0["head_level.0.weight"].shape[0]
        cls_ = LV.LevelSeqGRU if "trans" in sd0 else LV.LevelGRU
        m = cls_(**arch, level_mid=mid)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    shadow = ck["ema_state_dict"]["shadow"]
    params = list(m.parameters())
    assert len(params) == len(shadow), (len(params), len(shadow))
    with torch.no_grad():
        for p, s in zip(params, shadow):
            p.copy_(s)
    return m.to(device).eval()


@torch.no_grad()
def posteriors(model, H, cls, device, batch=16, chunk=1000):
    """-> dict class -> (positions in H, logp (n_c, L, 2, K_c) float16), and the mean true-class mass."""
    reader = NL.SeqReader()
    pos = {c: np.flatnonzero(cls == c) for c in range(4)}
    out = {c: np.zeros((len(pos[c]), NL.SEQ_LEN, 2, 2 * LV.KMAX[c] + 1), np.float16) for c in range(4)}
    where = {int(i): (c, j) for c in range(4) for j, i in enumerate(pos[c])}
    mass = []
    items = [("valid", int(g)) for g in H]
    loader = NL.BatchLoader(reader, items, batch, shuffle_seed=None, prefetch=1)
    i0, t0 = 0, time.time()
    for b in loader:
        X = b["X"]
        B = X.shape[0]
        E = NL.ema_exact_np(X)
        feats = NL.model_inputs(torch.from_numpy(X).to(device), model.input_variant, exact_ema=E)
        hs = model.zero_hidden(B, device)
        cb = torch.tensor(cls[i0:i0 + B], device=device)
        for s in range(0, NL.SEQ_LEN, chunk):
            _, _, _, hs = model.forward_seq(feats[:, s:s + chunk], hs)
            lg = LV.LAST["logits"].float()
            full = torch.log_softmax(lg.reshape(B, -1, 2, LV.S), -1)
            blk = LV.block_logp(lg, cb)
            for i in range(B):
                c, j = where[i0 + i]
                a, n = LV.BLOCK_START[c], 2 * LV.KMAX[c] + 1
                out[c][j, s:s + chunk] = blk[i, :, :, :n].cpu().numpy().astype(np.float16)
                if s >= 1000:
                    mass.append(float(full[i, :, :, a:a + n].exp().sum(-1).mean()))
        i0 += B
        print(f"  posteriors {i0}/{len(H)} seqs ({time.time() - t0:.0f}s)", flush=True)
    return pos, out, float(np.mean(mass))


def decode_logp(LP, u, K, prior, Tm, kappa):
    """LP (n, L, K) log posteriors -> staircase values (n, L)."""
    n, L, _ = LP.shape
    lv = np.arange(-K, K + 1)
    vals = np.clip(lv * u, -2, 2)
    lpri = np.log(prior)
    b = np.tile(prior, (n, 1))
    out = np.zeros((n, L), np.float32)
    for t in range(L):
        if t > 0:
            b = b @ Tm
        e = kappa * (LP[:, t].astype(np.float32) - lpri[None, :])
        e -= e.max(1, keepdims=True)
        b = b * np.exp(e)
        b /= b.sum(1, keepdims=True)
        out[:, t] = vals[np.argmax(b, 1)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name prefix (latest match) or run dir")
    ap.add_argument("--epoch", type=int, default=6)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    rd = Path(a.run) if Path(a.run).exists() else sorted((HERE / "runs").glob(a.run + "_2*"))[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_level_model(rd / "checkpoints" / f"epoch{a.epoch:03d}.pt", device)
    H = NL.heldout_groups()
    Y = np.asarray(np.load(NL.ERR_CACHE / "y.npy", mmap_mode="r")[H], dtype=np.float32)
    cls = NL.valid_classes()[H]
    pos, LPc, mass = posteriors(model, H, cls, device)
    print(f"run {rd.name}: mean posterior mass on the true tick class (rows >= 1000): {mass:.4f}", flush=True)
    own_T = None
    if isinstance(model, LV.LevelSeqGRU):            # the sequence model decodes with its OWN learned transitions
        with torch.no_grad():
            own_T = model.log_trans().exp().double().cpu().numpy()
            own_k = model.kappa().double().cpu().numpy() if hasattr(model, "log_kappa") else np.ones(4)
        print(f"learned evidence strength per class: {np.round(own_k, 3).tolist()}", flush=True)
    del model
    torch.cuda.empty_cache()

    fold = np.arange(len(H)) % 2
    dec = np.zeros(Y.shape, np.float32)
    amax = np.zeros(Y.shape, np.float32)
    for c in range(4):
        u, K = float(NL.UNITS[c]), LV.KMAX[c]
        lv = np.arange(-K, K + 1)
        P = pos[c]
        for k in range(2):
            LP = LPc[c][:, :, k, :]
            amax[P, :, k] = np.clip(lv[np.argmax(LP, -1)] * u, -2, 2)
            idx = np.clip(np.rint(Y[P][:, :, k] / u), -K, K).astype(int) + K
            for f in (0, 1):
                tr, te = fold[P] == f, fold[P] != f
                ti = idx[tr][:, START:]
                prior = (np.bincount(ti.ravel(), minlength=2 * K + 1) + 1.0)
                prior /= prior.sum()
                Tm = np.full((2 * K + 1, 2 * K + 1), 0.05)
                np.add.at(Tm, (ti[:, :-1].ravel(), ti[:, 1:].ravel()), 1.0)
                Tm /= Tm.sum(1, keepdims=True)
                tgt = (np.diff(ti, axis=1) != 0).mean()
                sub = np.flatnonzero(tr)[:12]
                best = None
                for kap in KAPPAS:
                    d = decode_logp(LP[sub], u, K, prior, Tm, kap)
                    rate = (np.abs(np.diff(d[:, START:], axis=1)) > 1e-6).mean()
                    gap = abs(np.log(max(rate, 1e-6) / tgt))
                    if best is None or gap < best[0]:
                        best = (gap, kap, rate)
                dec[P[te], :, k] = decode_logp(LP[te], u, K, prior, Tm, best[1])
                print(f"class {c} t{k} fold {f}: kappa {best[1]} jump rate {best[2]:.3f} vs target {tgt:.3f}", flush=True)
    outputs = [("target", Y), ("head decoder", dec)]
    if own_T is not None:
        own = np.zeros(Y.shape, np.float32)
        for c in range(4):
            u, K = float(NL.UNITS[c]), LV.KMAX[c]
            n = 2 * K + 1
            Tm = own_T[c, :n, :n]
            Tm = Tm / Tm.sum(1, keepdims=True)
            stay = np.diag(Tm).mean()
            for k in range(2):
                own[pos[c], :, k] = decode_logp(LPc[c][:, :, k, :], u, K, np.full(n, 1.0 / n), Tm, float(own_k[c]))
            print(f"class {c}: learned mean stay probability {stay:.3f}", flush=True)
        np.save(OUT / f"headseq_{a.tag}_H.npy", own)
        outputs.append(("sequence model (own filter)", own))
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"headdec_{a.tag}_H.npy", dec)
    np.save(OUT / f"headargmax_{a.tag}_H.npy", amax)
    lines = [f"# {rd.name} epoch {a.epoch}: level head decoded (true-class mass {mass:.4f})", "",
             "| class | output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |",
             "|---|---|---|---|---|---|---|"]
    for c in range(4):
        for name, A in outputs + [("head argmax (no filter)", amax), ("raw-pred decoder", np.load(OUT / "decoder_H.npy"))]:
            v = np.mean([LD.look_stats(A, Y, cls, k, c)[c] for k in range(2)], axis=0)
            lines.append(f"| {c} | {name} | {v[0]:.1%} | {v[1]:.0f} | {v[2]:.2f} | {v[3]:.1f} | {v[4]:.2f} |")
    txt = "\n".join(lines)
    print(txt)
    (OUT / f"LOOK_{a.tag}.md").write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
