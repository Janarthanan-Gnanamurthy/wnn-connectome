"""Package an equal-weight ensemble of toolkit checkpoints (direct head) and train_rsem.py checkpoints (regime head) as a
C-engine submission (engine_rsem/: engine_lbf + the regime-switching event head, API 6).

usage: python rsem_package.py CKPT[,CKPT2,...] OUT_DIR [--fp16] [--check-group G] [--check-rows N]
  CKPT    a train_rsem.py checkpoint (has 'arch' with 'regimes'), or any toolkit checkpoint with the direct head (EMA
          weights). Member 0 is also the ORT fallback, so put the direct-head model first.
  OUT_DIR new directory under next/runs/ (refuses to overwrite); OUT_DIR.zip is written next to it.
  --fp16  store every weight matrix as IEEE fp16 (the C engine then builds with -DWF16): about half the per-row time.
Checks: the package's start-up self-test (C engine vs float64 reference incl. marker rows) must select the C engine;
then the package runs row by row on the first N rows of valid group G and is compared with the torch ensemble.
Inference only; nothing is submitted.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import lbf                    # noqa: E402
import rsem                   # noqa: E402

ENG = NL.TOOLKIT / "engine_rsem"
FILES = ["solution.py", "gru_engine.c", "weights.npz", "model_fallback.onnx"]
HEAD_KEYS = ("lh0_W", "lh0_b", "lh3_W", "lh3_b", "lv", "rg_W", "rg_b", "fg", "fb", "kmix")
HEAD_CFG = ("head", "lmid", "ls", "lout", "a6col", "R")
TILE = 64


def load_rsem(ck_path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    model = rsem.RSEM(**ck["arch"])
    model.load_state_dict(ck["ema_state_dict"])
    return model.eval(), ck


def rsem_member(model: rsem.RSEM):
    """(W, cfg, desc): backbone via NL.engine2_member (verified float64 extraction) + the regime head arrays."""
    assert model.R > 0, "regime head expected"
    W, cfg, desc = NL.engine2_member(model.bb)
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    H, R, LS, LM = model.bb.hidden_dim, model.R, rsem.S, model.heads.mid
    assert LM % TILE == 0
    rg_W = np.zeros((H + 1, TILE), np.float32); rg_W[:, : 2 * R + 1] = sd["regime.proj.weight"].T
    rg_b = np.zeros(TILE, np.float32); rg_b[: 2 * R + 1] = sd["regime.proj.bias"]
    LO = int(np.ceil((2 * LS + 2) / TILE) * TILE)
    out_W = np.zeros((LM, LO), np.float32)
    out_W[:, : 2 * LS] = sd["heads.level.weight"].T
    out_W[:, 2 * LS: 2 * LS + 2] = sd["heads.direct.weight"].T
    out_b = np.zeros(LO, np.float32)
    out_b[: 2 * LS] = sd["heads.level.bias"]
    out_b[2 * LS: 2 * LS + 2] = sd["heads.direct.bias"]
    W.update(lh0_W=np.ascontiguousarray(sd["heads.trunk.weight"].T), lh0_b=sd["heads.trunk.bias"], lh3_W=out_W, lh3_b=out_b,
             lv=lbf.STATE_V.astype(np.float32), rg_W=rg_W, rg_b=rg_b, fg=sd["heads.film_g"], fb=sd["heads.film_b"],
             kmix=(1.0 / (1.0 + np.exp(-sd["heads.kappa"]))).astype(np.float32))
    assert W["lh0_W"].shape == (H + 2 + R, LM), W["lh0_W"].shape
    cfg = dict(cfg, head="rsem", lmid=int(LM), ls=int(LS), lout=LO, a6col=int(lbf.A6_COL), R=int(R))
    return W, cfg, desc + f" + regime head (R={R}, mid={LM})"


def matrix_keys(cfg):
    L = int(cfg["n_layers"])
    keys = ["ip_W", "hd0_W"] + [f"b{j}_{n}" for j in range(L) for n in ("W", "R", "g_W")]
    if cfg.get("head") in ("lattice", "rsem"):
        keys += ["lh0_W", "lh3_W"]
    if cfg.get("head") == "rsem":
        keys += ["rg_W"]
    return keys


def build_k(out_dir: Path, members, fp16: bool, log=print):
    ex, ep = NL.engine2_modules()
    import e2_graph as eg
    out_dir = Path(out_dir)
    NL.assert_safe_output(out_dir)
    zp = Path(str(out_dir) + ".zip")
    if out_dir.exists() or zp.exists():
        raise FileExistsError(out_dir)
    K = len(members)
    cfgs, stores, cbs = [], [], []
    for W, cfg, desc in members:
        Wb = {k: v for k, v in W.items() if k not in HEAD_KEYS}
        cb = {k: v for k, v in cfg.items() if k not in HEAD_CFG}
        ex.check_member(Wb, cb)
        assert cb["input"] == "stream" and not cb["ema64"] and list(cb["alphas"]) == [0.1], "stream members only"
        cfgs.append(dict(cfg, bank_idx=[0], desc=desc)); cbs.append(dict(cb, bank_idx=[0]))
        st = {k: np.asarray(v, np.float32) for k, v in W.items()}
        if fp16:
            for k in matrix_keys(cfg):
                st[k] = st[k].astype(np.float16)
        stores.append(st)
    out_dir.mkdir(parents=True)
    bank = [(0.1, False)]
    fb0 = {k: np.asarray(v, np.float32) for k, v in members[0][0].items() if k not in HEAD_KEYS}
    m, layout = eg.build_packed([(fb0, cbs[0])])
    import onnx
    onnx.save(m, str(out_dir / "model_fallback.onnx"))
    conf = dict(format="engine_rsem", api=6, members=cfgs, bank=[[a, int(b)] for a, b in bank], fallback=layout, fp16=fp16)
    arrs = {f"m{i}/{k}": v for i, st in enumerate(stores) for k, v in st.items()}
    arrs["meta/member_weights"] = np.full(K, 1.0 / K, np.float32)
    arrs["meta/config"] = np.array(json.dumps(conf))
    np.savez(out_dir / "weights.npz", **arrs)
    shutil.copy(ENG / "gru_engine.c", out_dir / "gru_engine.c")
    shutil.copy(ENG / "solution_template.py", out_dir / "solution.py")
    info = [f"engine_rsem package (engine_lbf + regime head, API 6), K={K}, {'fp16' if fp16 else 'fp32'} matrices, "
            f"equal weights, fallback = member 0 (direct head of its backbone)"] + \
           [f"member {i}: {c['desc']}" for i, c in enumerate(cfgs)]
    for f in FILES:
        info.append(f"md5 {f} {hashlib.md5((out_dir / f).read_bytes()).hexdigest()}")
    (out_dir / "BUILD_INFO.txt").write_text("\n".join(info) + "\n", encoding="utf-8", newline="\n")
    zpath = ep.write_zip(out_dir, FILES + ["BUILD_INFO.txt"])
    log("\n".join(info))
    log(f"wrote {zpath} ({os.path.getsize(zpath)} bytes)")
    return zpath


def main():
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    ck_paths, out_dir = a[0].split(","), Path(a[1])
    fp16 = "--fp16" in a
    g = int(a[a.index("--check-group") + 1]) if "--check-group" in a else int(NL.heldout_groups()[0])
    n = int(a[a.index("--check-rows") + 1]) if "--check-rows" in a else 3000
    models, members = [], []
    for cp in ck_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        tag = f"{Path(cp).parent.parent.name}/{Path(cp).name}"
        if isinstance(ck.get("arch"), dict) and "regimes" in ck["arch"]:
            model, _ = load_rsem(cp)
            W, cfg, desc = rsem_member(model)
        else:
            model, _, meta = NL.load_checkpoint(cp, weights="auto")
            model.eval()
            W, cfg, desc = NL.engine2_member(model)
            desc += f" direct head ({meta['weights_used']})"
        models.append(model)
        members.append((W, cfg, f"{tag}: {desc}"))
    zpath = build_k(out_dir, members, fp16)
    reader = NL.SeqReader()
    X, Y, S = reader.read("valid", g)
    X = X[:n]
    yc, eng = NL.run_solution_dir(out_dir, X)
    dev = torch.device("cpu")
    yt = np.zeros((n, 2), np.float32)
    per = []
    with torch.no_grad():
        Xt = torch.from_numpy(X[None])
        feats = NL.model_inputs(Xt, "stream", exact_ema=NL.ema_exact_np(X[None]))
        for model in models:
            if isinstance(model, rsem.RSEM):
                out, _ = model.forward_seq(feats, lbf.marker_from_raw(Xt), model.zero_state(1, dev), 0)
                f = out["p"]
            else:
                f, _, _, _ = model.forward_seq(feats, model.zero_hidden(1, dev))
            p = np.clip(f[0].numpy(), -2, 2)
            per.append(p)
            yt += p / len(models)
    d = float(np.nanmax(np.abs(yc[NL.WARMUP:] - yt[NL.WARMUP:])))
    rec = dict(zip=str(zpath), engine=eng, fp16=fp16, group=g, rows=n, max_abs_pkg_vs_torch=d,
               zip_md5=hashlib.md5(Path(zpath).read_bytes()).hexdigest(), zip_bytes=os.path.getsize(zpath))
    print(json.dumps(rec, indent=1))
    (out_dir.parent / (out_dir.name + "_check.json")).write_text(json.dumps(rec, indent=1))
    tol = 3e-3 if fp16 else 1e-4
    if eng != "c" or not d < tol:
        sys.exit(f"PACKAGE CHECK FAILED (engine {eng}, max |pkg - torch| {d:.2e}, tol {tol:g})")


if __name__ == "__main__":
    main()
