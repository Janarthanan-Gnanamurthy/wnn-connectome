"""engine2: build a C-engine submission package (solution.py + gru_engine.c + weights.npz + model_fallback.onnx +
BUILD_INFO.txt, and <out_dir>.zip) from K members that may differ in input variant, block type, norms, depth and
hidden size. Used by make_solution.py (CLI) and by nextlib.package_engine2 (toolkit)."""
import hashlib
import json
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import e2_extract as ex   # noqa: E402
import e2_graph as eg     # noqa: E402

FILES = ["solution.py", "gru_engine.c", "weights.npz", "model_fallback.onnx"]


def mats(L):
    return ("ip_W", "hd0_W", "s_in_W") + tuple(f"b{j}_{n}" for j in range(L) for n in ("W", "R", "g_W", "gd_W", "gu_W")) \
        + tuple(f"s{j}_{n}" for j in range(ex.MAXL) for n in ("W", "R", "g_W"))


def _short(desc):
    """strip local directories from member descriptions (BUILD_INFO.txt ships in the zip)."""
    return re.sub(r"[A-Za-z]:[\\/][^\s:]*[\\/]|/[^\s:]*/", "", desc)


def write_zip(out_dir, files):
    zp = str(out_dir).rstrip("\\/") + ".zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for f in files:
            zi = zipfile.ZipInfo(f, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            with open(os.path.join(out_dir, f), "rb") as fh:
                z.writestr(zi, fh.read())
    return zp


def build(out_dir, members, weights=None, fp16=False, probe=0, signature=False, fallback=1, log=print):
    """members: list of (W, cfg, desc). Refuses to write into an existing non-empty out_dir or over an existing zip."""
    out_dir = Path(out_dir)
    zp = Path(str(out_dir).rstrip("\\/") + ".zip")
    if (out_dir.exists() and any(out_dir.iterdir())) or zp.exists():
        raise FileExistsError(f"refusing to overwrite {out_dir} / {zp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    K = len(members)
    if K < 1:
        raise ValueError("need at least one member")
    wts = [float(w) for w in (weights or [1.0 / K] * K)]
    if len(wts) != K:
        raise ValueError("--weights needs one value per member")
    # shared feature bank: one entry per distinct (alpha, precision)
    bank, cfgs = [], []
    for W, c, _ in members:
        ex.check_member(W, c)
        c = dict(c)
        if c["input"] != "raw_std":
            idx = []
            for a in c["alphas"]:
                key = (float(a), bool(c["ema64"]))
                if key not in bank:
                    bank.append(key)
                idx.append(bank.index(key))
            c["bank_idx"] = idx
        cfgs.append(c)
    if len(bank) > ex.MAXIDX:
        raise ValueError(f"feature bank has {len(bank)} entries (> {ex.MAXIDX})")
    store = []
    for (W, _, _), c in zip(members, cfgs):
        M = set(mats(c["n_layers"]))
        store.append({k: (np.asarray(v, np.float32).astype(np.float16) if (fp16 and k in M) else np.asarray(v, np.float32))
                      for k, v in W.items()})
    # ORT fallback graph from the STORED weights (fp16-rounded if fp16), so fallback == C model
    Kf = max(1, min(int(fallback), K))
    fb = [({k: np.asarray(v, np.float32) for k, v in D.items()}, c) for D, c in zip(store[:Kf], cfgs[:Kf])]
    m, layout = eg.build_packed(fb)
    import onnx
    onnx.save(m, str(out_dir / "model_fallback.onnx"))
    conf = dict(format="engine2", api=5, members=[dict(c, desc=_short(d)) for c, (_, _, d) in zip(cfgs, members)],
                bank=[[a, int(b)] for a, b in bank], fallback=layout, fp16=bool(fp16))
    arrs = {f"m{i}/{k}": v for i, D in enumerate(store) for k, v in D.items()}
    arrs["meta/member_weights"] = np.asarray(wts, np.float32)
    arrs["meta/config"] = np.array(json.dumps(conf))
    np.savez(out_dir / "weights.npz", **arrs)
    shutil.copy(HERE / "gru_engine.c", out_dir / "gru_engine.c")
    src = (HERE / "solution_template.py").read_text(encoding="utf-8")
    for name, val in (("TIMING_PROBE_COPIES", int(probe)), ("ENGINE_SIGNATURE", bool(signature)), ("FALLBACK_MEMBERS", Kf)):
        src, n = re.subn(rf"^{name} = [^#\n]*", f"{name} = {val!r}  ", src, flags=re.M)
        assert n == 1, name
    with open(out_dir / "solution.py", "w", encoding="utf-8", newline="\n") as fh:
        fh.write(src)
    info = ["engine2 package", "members:"] + \
           [f"  m{i} w={wts[i]:.6g} {c['input']}/{c['block']} H={c['H']} L={c['n_layers']} in_norm={c['in_norm']} "
            f"out_norm={c['out_norm']} alphas={c['alphas']}"
            f"{' slow=%dx%d' % (c['slow_L'], c['slow_H']) if c.get('slow_H') else ''}: {_short(d)}" for i, (c, (_, _, d)) in enumerate(zip(cfgs, members))] + \
           [f"bank={[[a, int(b)] for a, b in bank]}",
            f"fp16={fp16} probe_copies={probe} signature={signature} fallback_members={Kf}"]
    for f in FILES:
        info.append(f"md5 {f} {hashlib.md5((out_dir / f).read_bytes()).hexdigest()}")
    (out_dir / "BUILD_INFO.txt").write_text("\n".join(info) + "\n", encoding="utf-8", newline="\n")
    zpath = write_zip(out_dir, FILES + ["BUILD_INFO.txt"])
    size = os.path.getsize(zpath)
    log("\n".join(info))
    log(f"wrote {zpath} ({size} bytes)")
    if size > 20 * 1024 * 1024:
        log("WARNING: zip exceeds 20 MB")
    return dict(zip=zpath, zip_bytes=size, out_dir=str(out_dir), members=len(members), fp16=bool(fp16),
                weights=wts, bank=[[a, int(b)] for a, b in bank], fallback_members=Kf, cfgs=cfgs,
                md5={f: hashlib.md5((out_dir / f).read_bytes()).hexdigest() for f in FILES})


def load_solution(sol_dir, name=None):
    """import <sol_dir>/solution.py as a fresh module."""
    import importlib.util
    name = name or f"e2sol_{abs(hash(str(sol_dir))) % 10 ** 8}_{np.random.randint(1 << 30)}"
    sys.path.insert(0, str(sol_dir))
    try:
        spec = importlib.util.spec_from_file_location(name, str(Path(sol_dir) / "solution.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(sol_dir))
    return mod
