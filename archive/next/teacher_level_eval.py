"""Level posteriors of a LOOK-AHEAD teacher (cola.CoTeacher with a level head, train_cola.py --teacher-lambda-level) on H.
Same loop as cola.predict_teacher_groups (student backbone streamed chunk by chunk with its hidden state, raw weights, the
teacher reading rows t+1..t+K), but it keeps the teacher's level logits and saves, per tick class, the log-posteriors over
the TRUE class's levels in exactly the students' format (runs/stair_20261104/logp_<tag>_c<c>.npy), so look_lab.py decode
(LVpre's filter + settling window) treats teacher and student identically.
    ../venv/Scripts/python.exe teacher_level_eval.py --run T_TL25_s44 --epoch 5 --tag TL25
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
import cola as C  # noqa: E402
import level as LV  # noqa: E402

OUT = HERE / "runs" / "stair_20261104"


def load_teacher(path: Path, device) -> C.CoTeacher:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    a = ck["teacher_arch"]
    t = C.CoTeacher(hidden=a["hidden"], in_dim=a["in_dim"], C=a["C"], K=a["K"], head_dim=a["head_dim"],
                    gamma=a.get("gamma", 0.0), reader_off=a.get("reader_off", False))
    sd = ck["teacher_state_dict"]
    if not any(k.startswith("level_head.") for k in sd):
        raise SystemExit(f"{path}: this teacher has no level head (train it with --teacher-lambda-level)")
    t.enable_level_head(mid=sd["level_head.0.weight"].shape[0])
    t.load_state_dict(sd, strict=True)
    return t.to(device).eval()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="teacher run name prefix (latest match) or run dir")
    ap.add_argument("--epoch", type=int, default=5)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    rd = Path(a.run) if Path(a.run).exists() else sorted((HERE / "runs").glob(a.run + "_2*"))[-1]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, meta = NL.load_checkpoint(rd / "checkpoints" / f"epoch{a.epoch:03d}.pt", weights="raw")
    model = model.to(device).eval()
    teacher = load_teacher(rd / "checkpoints" / f"teacher_epoch{a.epoch:03d}.pt", device)
    H = NL.heldout_groups()
    cls = NL.valid_classes()[H]
    pos = {c: np.flatnonzero(cls == c) for c in range(4)}
    out = {c: np.zeros((len(pos[c]), NL.SEQ_LEN, 2, 2 * LV.KMAX[c] + 1), np.float16) for c in range(4)}
    where = {int(i): (c, j) for c in range(4) for j, i in enumerate(pos[c])}
    reader = NL.SeqReader()
    loader = NL.BatchLoader(reader, [("valid", int(g)) for g in H], a.batch, shuffle_seed=None, prefetch=1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert model.input_variant == "stream", "teacher_level_eval supports the stream input (all CoLA teachers here)"
    i0, t0, mass = 0, time.time(), []
    for b in loader:
        X = b["X"]
        B = X.shape[0]
        Xt = torch.from_numpy(X).to(device)
        feats = NL.model_inputs(Xt, "stream", exact_ema=NL.ema_exact_np(X))
        hs = model.zero_hidden(B, device)
        cb = torch.tensor(cls[i0:i0 + B], device=device)
        for c0 in range(0, NL.SEQ_LEN, a.chunk):
            c1 = min(c0 + a.chunk, NL.SEQ_LEN)
            z, hs = model.backbone(feats[:, c0:c1], hs)
            lg = teacher.level_logits(z, feats, c0, c1).float()
            blk = LV.block_logp(lg, cb)
            full = torch.log_softmax(lg.reshape(B, -1, 2, LV.S), -1)
            for i in range(B):
                c, j = where[i0 + i]
                st, n = LV.BLOCK_START[c], 2 * LV.KMAX[c] + 1
                out[c][j, c0:c1] = blk[i, :, :, :n].cpu().numpy().astype(np.float16)
                if c0 >= 1000:
                    mass.append(float(full[i, :, :, st:st + n].exp().sum(-1).mean()))
        i0 += B
        print(f"  teacher posteriors {i0}/{len(H)} seqs ({time.time() - t0:.0f}s)", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for c in range(4):
        np.save(OUT / f"logp_{a.tag}_c{c}.npy", out[c])
    print(f"{rd.name} epoch {a.epoch}: saved teacher level posteriors as {a.tag} (true-class mass {np.mean(mass):.4f})")


if __name__ == "__main__":
    main()
