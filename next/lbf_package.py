"""Package a train_lbf.py checkpoint (EMA weights) as a C-engine submission (engine_lbf/: engine2 + lattice head).

usage: python lbf_package.py CKPT[,CKPT2,...] OUT_DIR [--check-group G] [--check-rows N]
  CKPT    runs/<LBF run>/checkpoints/epochNNN.pt (lattice head) or any toolkit checkpoint with the direct head
          (runs/<ft run>/checkpoints/epochNNN.pt, EMA weights); several = equal-weight ensemble, member 0 = ORT fallback
  OUT_DIR new directory under next/runs/ (refuses to overwrite); OUT_DIR.zip is written next to it.
Checks: the package's own start-up self-test (C engine vs float64 reference incl. marker rows) must select the C engine;
then the package is run row by row on the first N rows of valid group G and compared with the torch model.
The ORT fallback inside the zip holds the backbone + its (unused) direct head only: degraded but in time.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import lbf                    # noqa: E402
import train_lbf              # noqa: E402

ENG = NL.TOOLKIT / "engine_lbf"
FILES = ["solution.py", "gru_engine.c", "weights.npz", "model_fallback.onnx"]
LAT_KEYS = ("lh0_W", "lh0_b", "lh3_W", "lh3_b", "lv")


def load_lbf(ck_path):
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    bb = NL.ResConnectomeAuxiliaryGRU(**ck["bb_arch"])
    model = lbf.LBFModel(bb, mode=ck["head_arch"]["mode"], mid=ck["head_arch"]["mid"])
    model.load_state_dict(ck["ema_state_dict"])
    return model.eval(), ck


def lbf_member(model):
    assert model.head.mode == "hold", "the C engine implements the 'hold' head (cls = a_t forced to 0 is not wired)"
    W, cfg, desc = NL.engine2_member(model.bb)
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.head.state_dict().items()}
    LS, mid = lbf.S, model.head.mid
    LO = int(math.ceil(2 * (LS + 2) / 64.0) * 64)
    w3 = np.zeros((mid, LO), np.float32); w3[:, : 2 * (LS + 2)] = sd["net.3.weight"].T
    b3 = np.zeros(LO, np.float32); b3[: 2 * (LS + 2)] = sd["net.3.bias"]
    W.update(lh0_W=np.ascontiguousarray(sd["net.0.weight"].T), lh0_b=sd["net.0.bias"], lh3_W=w3, lh3_b=b3,
             lv=lbf.STATE_V.astype(np.float32))
    cfg = dict(cfg, head="lattice", lmid=int(mid), ls=int(LS), lout=LO, a6col=int(lbf.A6_COL))
    return W, cfg, desc + " + lattice hold head"


def build(out_dir: Path, W, cfg, desc, log=print):
    return build_k(out_dir, [(W, cfg, desc)], log)


def build_k(out_dir: Path, members, log=print):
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
        Wb = {k: v for k, v in W.items() if k not in LAT_KEYS}
        cb = {k: v for k, v in cfg.items() if k not in ("head", "lmid", "ls", "lout", "a6col")}
        ex.check_member(Wb, cb)
        assert cb["input"] == "stream" and not cb["ema64"] and list(cb["alphas"]) == [0.1], "stream members only"
        cfgs.append(dict(cfg, bank_idx=[0], desc=desc)); cbs.append(dict(cb, bank_idx=[0]))
        stores.append({k: np.asarray(v, np.float32) for k, v in W.items()})
    out_dir.mkdir(parents=True)
    bank = [(0.1, False)]
    m, layout = eg.build_packed([({k: v for k, v in stores[0].items() if k not in LAT_KEYS}, cbs[0])])
    import onnx
    onnx.save(m, str(out_dir / "model_fallback.onnx"))
    conf = dict(format="engine_lbf", api=5, members=cfgs, bank=[[a, int(b)] for a, b in bank],
                fallback=layout, fp16=False)
    arrs = {f"m{i}/{k}": v for i, st in enumerate(stores) for k, v in st.items()}
    arrs["meta/member_weights"] = np.full(K, 1.0 / K, np.float32)
    arrs["meta/config"] = np.array(json.dumps(conf))
    np.savez(out_dir / "weights.npz", **arrs)
    shutil.copy(ENG / "gru_engine.c", out_dir / "gru_engine.c")
    shutil.copy(ENG / "solution_template.py", out_dir / "solution.py")
    info = [f"engine_lbf package (engine2 + lattice hold head), K={K}, fp32, equal weights, fallback = member 0 "
            f"(direct head of its backbone)"] + [f"member {i}: {c['desc']}" for i, c in enumerate(cfgs)]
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
    g = int(a[a.index("--check-group") + 1]) if "--check-group" in a else int(NL.heldout_groups()[0])
    n = int(a[a.index("--check-rows") + 1]) if "--check-rows" in a else 3000
    models, members = [], []
    for cp in ck_paths:
        ck = torch.load(cp, map_location="cpu", weights_only=False)
        tag = f"{Path(cp).parent.parent.name}/{Path(cp).name}"
        if "head_arch" in ck:
            model, _ = load_lbf(cp)
            W, cfg, desc = lbf_member(model)
        else:
            model, _, meta = NL.load_checkpoint(cp, weights="auto")
            model.eval()
            W, cfg, desc = NL.engine2_member(model)
            desc += f" direct head ({meta['weights_used']})"
        models.append(model)
        members.append((W, cfg, f"{tag}: {desc}"))
    zpath = build_k(out_dir, members)
    # package run (row by row through the official-style PredictionModel) vs torch on a real valid sequence
    reader = NL.SeqReader()
    X, Y, S = reader.read("valid", g)
    X = X[:n]
    yc, eng = NL.run_solution_dir(out_dir, X)
    dev = torch.device("cpu")
    yt = np.zeros((n, 2), np.float32)
    with torch.no_grad():
        Xt = torch.from_numpy(X[None])
        feats = NL.model_inputs(Xt, "stream", exact_ema=NL.ema_exact_np(X[None]))
        for model in models:
            if isinstance(model, lbf.LBFModel):
                f, _, _ = model.forward_seq(feats, lbf.marker_from_raw(Xt), model.zero_state(1, dev))
            else:
                f, _, _, _ = model.forward_seq(feats, model.zero_hidden(1, dev))
            yt += np.clip(f[0].numpy(), -2, 2) / len(models)
    d = float(np.nanmax(np.abs(yc[NL.WARMUP:] - yt[NL.WARMUP:])))
    rec = dict(zip=str(zpath), engine=eng, group=g, rows=n, max_abs_pkg_vs_torch=d,
               zip_md5=hashlib.md5(Path(zpath).read_bytes()).hexdigest(), zip_bytes=os.path.getsize(zpath))
    print(json.dumps(rec, indent=1))
    (out_dir.parent / (out_dir.name + "_check.json")).write_text(json.dumps(rec, indent=1))
    if eng != "c" or not d < 1e-3:
        sys.exit("PACKAGE CHECK FAILED")


if __name__ == "__main__":
    main()
