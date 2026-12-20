"""Engine tests for every GRU block type (2026-11-08: 'resscale' and 'lrgate' added; 'highway' / 'plain' = regression).
Per block, random-weight 3x384 member (also 4x256 highway; 2026-11-09: 3x352 per block and 2x96 = 32-wide tail tiles):
  1. engine2 fp16 package (e2_package.build): C engine (fp16) vs the float64 reference of the stored weights
  2. ORT fallback graph vs the C engine (same rows)
  3. engine3 zip (make_e3_zip): int8 build vs the float64 reference of the DEQUANTISED weights, and vs the fp16 C output
Pass: fp16 C vs float64 <= 1e-3; ORT vs C <= 1e-3; int8 C vs dequantised float64 <= 2e-2. Prints a table, exits 1 on any FAIL."""
import importlib.util
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

NEXT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NEXT / "engine2"))
sys.path.insert(0, str(NEXT / "engine3"))
import e2_extract as ex   # noqa: E402
import e2_package as ep   # noqa: E402
import make_e3_zip as m3  # noqa: E402

ROWS = 400
X = ex.random_walk(ROWS, seed=11)
RES = np.zeros(ROWS, bool); RES[0] = True; RES[250] = True


def load(sol_dir, tag, **env):
    for k in ("SOLUTION_WFMT", "SOLUTION_ENGINE"):
        os.environ.pop(k, None)
    os.environ.update(env)
    sys.path.insert(0, str(sol_dir))
    spec = importlib.util.spec_from_file_location(f"sol_{tag}", str(Path(sol_dir) / "solution.py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    sys.path.pop(0)
    return mod, mod.PredictionModel()


fails = 0
tmp = Path(tempfile.mkdtemp(prefix="blocktest_"))
print(f"{'member':28s} {'f16 C vs ref':>12s} {'ORT vs C':>10s} {'i8 C vs deq':>12s} {'i8 vs f16':>10s} {'i4 C vs deq':>10s}  variants")
for H, L, block in ((384, 3, "highway"), (384, 3, "plain"), (384, 3, "resscale"), (384, 3, "lrgate"), (256, 4, "highway"),
                    # 2026-11-09: widths with a 32-wide tail tile (H % 64 == 32)
                    (352, 3, "highway"), (352, 3, "plain"), (352, 3, "resscale"), (352, 3, "lrgate"), (96, 2, "highway")):
    tag = f"{block}_{L}x{H}"
    W, cfg = ex.random_member(H=H, seed=3, block=block, n_layers=L)
    d2 = tmp / f"e2_{tag}"
    info = ep.build(str(d2), [(W, cfg, f"random {tag}")], fp16=True, log=lambda *a, **k: None)
    mod, pm = load(d2, tag + "_f16")
    if pm.engine != "c":
        print(f"{tag}: C engine NOT selected: {pm.log}"); fails += 1; continue
    out16 = pm.c.run_rows(X, RES)[:, 2:4]
    Ws, cfgs, wts, bank, _ = mod._load_package()
    ref = mod._ref_member({k: np.asarray(v, np.float32) for k, v in Ws[0].items()}, cfgs[0], X, RES)
    e16 = float(np.abs(out16 - ref).max())
    _, po = load(d2, tag + "_ort", SOLUTION_ENGINE="ort")
    oo = np.zeros((ROWS, 2), np.float32)
    for t in range(ROWS):
        oo[t] = po.ort.step(X[t], bool(RES[t]))[:2]
    eort = float(np.abs(oo - out16).max())
    z3 = tmp / f"e3_{tag}.zip"
    m3.main(info["zip"], str(z3))
    d3 = tmp / f"e3_{tag}"
    with zipfile.ZipFile(z3) as z:
        z.extractall(d3)
    mod3, p3 = load(d3, tag + "_i8")
    if getattr(p3.c, "wfmt", None) != 2:
        print(f"{tag}: int8 build NOT selected: {p3.log}"); fails += 1; continue
    out8 = p3.c.run_rows(X, RES)[:, 2:4]
    Ws3, cfgs3, _, _, _ = mod3._load_package()
    ref8 = mod3._ref_member(mod3._dequant(Ws3[0], cfgs3[0]), cfgs3[0], X, RES, act_q=(getattr(p3.c, "i8_layout", 0) == 1))
    e8 = float(np.abs(out8 - ref8).max())
    e8f = float(np.abs(out8 - out16).max())
    tol8 = 5e-2 if getattr(p3.c, "i8_layout", 0) == 1 else 2e-2       # layout 1 = int8 activations (2026-11-10)
    ok = e16 <= 1e-3 and eort <= 1e-3 and e8 <= tol8 and np.isfinite(out8).all()
    e4 = float("nan")
    if getattr(p3.c, "i8_layout", 0) == 1:                            # int4 kinds (2026-11-10): all five, vs their reference
        z4 = tmp / f"e3q4_{tag}.zip"
        m3.main(info["zip"], str(z4), q4="IP,WX,RH,GATE,HD0")
        d4 = tmp / f"e3q4_{tag}"
        with zipfile.ZipFile(z4) as z:
            z.extractall(d4)
        mod4, p4 = load(d4, tag + "_q4")
        if getattr(p4.c, "wfmt", None) != 2 or getattr(p4.c, "q4", 0) != 31:
            print(f"{tag}: int4 build NOT selected: {p4.log}"); fails += 1
        else:
            out4 = p4.c.run_rows(X, RES)[:, 2:4]
            Ws4, cfgs4, _, _, _ = mod4._load_package()
            ref4 = mod4._ref_member(mod4._dequant(Ws4[0], cfgs4[0], q4=31), cfgs4[0], X, RES, act_q=True)
            e4 = float(np.abs(out4 - ref4).max())
            ok = ok and e4 <= 5e-2 and np.isfinite(out4).all()
    fails += not ok
    print(f"{tag:28s} {e16:12.2e} {eort:10.2e} {e8:12.2e} {e8f:10.2e} {e4:10.2e}  {pm.c_variant} / {p3.c_variant}  {'PASS' if ok else 'FAIL'}")
print("ALL PASS" if fails == 0 else f"{fails} FAILED")
sys.exit(1 if fails else 0)
