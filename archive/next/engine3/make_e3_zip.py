"""Convert an engine2 submission zip into an engine3 zip (int8 -> fp16 -> fp32 build ladder): same weights.npz,
model_fallback.onnx and BUILD_INFO (+ an engine3 line); gru_engine.c and solution.py from engine3/, with the source
zip's package-configuration header carried over. Nothing is uploaded.
--q8 (2026-11-09, for models whose fp16 zip exceeds the platform's 20 MB limit, e.g. the two-speed GRU): every engine
matrix is stored as int8 + per-output-column float32 scales in weights.npz ('<name>__q8', '<name>__s'), and the ORT
fallback graph is rebuilt with int8 initialisers (DequantizeLinear). The int8 C build re-quantises the loaded q * s
to the same q (identical int8 engine); the fp16 / fp32 rungs and the fallback run on the int8-rounded weights.
usage: python make_e3_zip.py SRC_ENGINE2.zip OUT.zip [--q8]"""
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
S = "# ---- package configuration"
E = "# -------------------------------------------------------------------------------------------------------------"
FILES = ["solution.py", "gru_engine.c", "weights.npz", "model_fallback.onnx", "BUILD_INFO.txt"]
LIMIT = 20 * 1024 * 1024


def _template():
    spec = importlib.util.spec_from_file_location("e3_template_for_q8", str(HERE / "solution_template.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def q8_store(weights_bytes):
    """-> (new weights.npz bytes, new model_fallback.onnx bytes, summary)."""
    sys.path.insert(0, str(HERE.parent / "engine2"))
    import e2_graph as eg  # noqa: E402
    import onnx  # noqa: E402
    T = _template()
    z = np.load(io.BytesIO(weights_bytes))
    cfg = json.loads(str(z["meta/config"]))
    members = cfg["members"]
    out, n_q = {}, 0
    for k in z.files:
        out[k] = z[k]
    for i, c in enumerate(members):
        for name in T._mats(int(c["n_layers"])):
            key = f"m{i}/{name}"
            if key not in out:
                continue
            a = np.asarray(out.pop(key), np.float32)
            parts = name.split("_")
            if name[0] in "bs" and len(parts) == 2 and parts[1] in ("W", "R"):
                s = np.abs(a).max(1, keepdims=True)    # GRU [3H, in]: the engine packs it transposed -> per row
            else:
                s = np.abs(a).max(0, keepdims=True)    # [in, out]: per output column
            s = (s / np.float32(127.0)).astype(np.float32)
            s = np.where(s > 0, s, np.float32(1.0)).astype(np.float32)
            out[key + "__q8"] = np.clip(np.rint(a / s), -127, 127).astype(np.int8)
            out[key + "__s"] = s
            n_q += 1
    buf = io.BytesIO()
    np.savez(buf, **out)
    wb = buf.getvalue()
    # the fallback graph from the int8-rounded weights (as the solution will load them), int8 initialisers
    Kf = int(cfg["fallback"]["K"])
    fb = []
    for i in range(Kf):
        W = {}
        for k, v in out.items():
            if not k.startswith(f"m{i}/") or k.endswith("__s"):
                continue
            name = k.split("/", 1)[1]
            W[name[:-4] if name.endswith("__q8") else name] = \
                (v.astype(np.float32) * out[k[:-4] + "__s"]) if name.endswith("__q8") else np.asarray(v, np.float32)
        fb.append((W, members[i]))
    eg.Q8["on"] = True
    try:
        m, layout = eg.build_packed(fb)
    finally:
        eg.Q8["on"] = False
    if json.loads(json.dumps(layout)) != cfg["fallback"]:
        raise SystemExit(f"fallback layout changed: {layout} != {cfg['fallback']}")
    ob = m.SerializeToString()
    onnx.checker.check_model(onnx.load_from_string(ob))
    return wb, ob, f"{n_q} matrices int8-stored; weights.npz {len(wb) / 1e6:.1f} MB, model_fallback.onnx {len(ob) / 1e6:.1f} MB"


def main(src, out, q8=False, q4=""):
    """q4 (2026-11-10): comma list of matrix kinds stored as int4 by the int8 layout-1 build (IP,WX,RH,GATE,HD0)."""
    src, out = Path(src), Path(out)
    if out.exists():
        raise SystemExit(f"exists: {out}")
    with zipfile.ZipFile(src) as z:
        names = z.namelist()
        old_sol = z.read("solution.py").decode("utf-8")
        if "eng_wfmt" in old_sol:
            raise SystemExit("source is already an engine3 zip")
        if "engine2" not in z.read("BUILD_INFO.txt").decode("utf-8"):
            raise SystemExit("source is not an engine2 zip")
        keep = {n: z.read(n) for n in ("weights.npz", "model_fallback.onnx", "BUILD_INFO.txt") if n in names}
    tmpl = (HERE / "solution_template.py").read_text(encoding="utf-8")
    sol = tmpl.replace(tmpl[tmpl.index(S): tmpl.index(E)], old_sol[old_sol.index(S): old_sol.index(E)])
    if q4:
        assert sol.count('Q4_KINDS = ""') == 1, "template Q4_KINDS line not found"
        sol = sol.replace('Q4_KINDS = ""', f'Q4_KINDS = "{q4}"', 1)
    info = keep["BUILD_INFO.txt"].decode("utf-8").rstrip("\n") + \
        f"\nengine3: int8 -> fp16 -> fp32 weight-format ladder (converted from {src.name})\n" + \
        (f"engine3 --q4={q4}: these matrices are int4 (64-row groups) in the VNNI int8 build\n" if q4 else "")
    if q8:
        keep["weights.npz"], keep["model_fallback.onnx"], summ = q8_store(keep["weights.npz"])
        info += f"engine3 --q8: {summ} (md5 lines above refer to the engine2 files)\n"
        print(summ)
    files = {"solution.py": sol.encode("utf-8"), "gru_engine.c": (HERE / "gru_engine.c").read_bytes(),
             "weights.npz": keep["weights.npz"], "model_fallback.onnx": keep["model_fallback.onnx"],
             "BUILD_INFO.txt": info.encode("utf-8")}
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for n in FILES:
            zi = zipfile.ZipInfo(n, date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, files[n])
    size = out.stat().st_size
    print(f"wrote {out} ({size} bytes) from {src.name}" + ("" if size <= LIMIT else "  WARNING: over the 20 MB limit"))


if __name__ == "__main__":
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    q4 = next((x.split("=", 1)[1] for x in sys.argv[1:] if x.startswith("--q4=")), "")
    main(args[0], args[1], q8="--q8" in sys.argv[1:], q4=q4)
