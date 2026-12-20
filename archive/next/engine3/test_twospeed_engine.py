"""Engine test for the 'Hold & Strike' two-speed GRU (nextlib.TwoSpeedGRU): the full export path on a REAL held-out
sequence (real a6 markers), every engine variant against the trained-model code path (nextlib forward_seq).
  model : small TwoSpeedGRU (fast 2x64, slow 2x128, Hd 64) with randomised weights (LayerNorms, biases perturbed)
  path  : NL.engine2_member (verified vs an independent float64 torch module, markers injected) -> engine2 package
          (fp32 and fp16 matrices) -> make_e3_zip -> unzipped solution dirs
  checks: rows WARMUP..T of one H sequence, official DataPoint contract (NL.run_solution_dir):
     e2 fp32 C   vs torch        max|d| <= 1e-4
     e3 f32 C    vs torch        max|d| <= 1e-4
     e3 f16 C    vs torch        max|d| <= 2e-2  (fp16-stored weights)
     e3 i8 C     vs torch        corr >= 0.999 and max|d| <= 0.1 (int8 weights + int16 activations)
     ORT fallback vs e3 f32 C    max|d| <= 1e-4  (first 2500 rows; the graph computes the slow lane every row)
  plus: the slow lane really matters: zeroing the slow-lane weights' effect (slow_in) changes the torch output.
usage: python engine3/test_twospeed_engine.py [--rows 6000]"""
import argparse
import os
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(NEXT))
sys.path.insert(0, str(NEXT / "engine3"))
import nextlib as NL       # noqa: E402
import make_e3_zip as m3   # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--rows", type=int, default=6000)
a = ap.parse_args()
torch.manual_seed(5)
fails = 0


def check(name, ok, detail=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


m = NL.TwoSpeedGRU(slow_hidden=128, slow_layers=2, hidden_dim=64, n_layers=2, head_dim=64, dropout=0.0)
with torch.no_grad():                                  # make every parameter matter (LN affine, biases, gates)
    for n, p in m.named_parameters():
        if n.endswith(("norm.weight",)) or ".norm.weight" in n:
            p.add_(0.1 * torch.randn_like(p))
        elif n.endswith("bias"):
            p.add_(0.05 * torch.randn_like(p))
m.eval()
reader = NL.SeqReader()
g = NL.heldout_groups()[0]
X, _, _ = reader.read("valid", g)
X = np.asarray(X[: a.rows], np.float32)
mk = np.abs(X[:, NL.A6_COL_RAW] - np.float32(NL.MARKER_VALUE)) < np.float32(NL.MARKER_TOL)
print(f"H group {g}: {len(X)} rows, {mk.mean() * 100:.1f}% marker rows", flush=True)
Pt, _, _ = NL.predict_groups(m, reader, [g], batch=1, device=torch.device("cpu"))
Pt = np.clip(Pt[0, : len(X)], -2, 2)
sl = slice(NL.WARMUP, len(X))

# the slow lane must matter
with torch.no_grad():
    w0 = m.slow_in.weight.clone(); m.slow_in.weight.zero_()
    Pz, _, _ = NL.predict_groups(m, reader, [g], batch=1, device=torch.device("cpu"))
    m.slow_in.weight.copy_(w0)
dz = float(np.abs(np.clip(Pz[0, : len(X)], -2, 2)[sl] - Pt[sl]).max())
check("slow lane affects the output", dz > 1e-2, f"max|d| without slow_in {dz:.3f}")

member = NL.engine2_member(m, desc="twospeed_test")
print(f"member: {member[2]}", flush=True)
tmp = Path(tempfile.mkdtemp(prefix="twospeed_engine_"))
dirs = {}
for tag, fp16 in (("e2f32", False), ("e2f16", True)):
    info = NL.package_engine2([member], tmp / tag, fp16=fp16)
    dirs[tag] = (tmp / tag, info["zip"])
z3 = tmp / "e3.zip"
m3.main(dirs["e2f16"][1], str(z3))                    # the production route: engine2 fp16 zip -> engine3 zip
d3 = tmp / "e3"
with zipfile.ZipFile(z3) as z:
    z.extractall(d3)
z3f = tmp / "e3_from_f32.zip"
m3.main(dirs["e2f32"][1], str(z3f))
d3f = tmp / "e3f"
with zipfile.ZipFile(z3f) as z:
    z.extractall(d3f)

for name, d, env, tol in (("e2 fp32 C", dirs["e2f32"][0], {}, 1e-4),
                          ("e3 f32 C (fp32 weights)", d3f, {"SOLUTION_WFMT": "f32"}, 1e-4),
                          ("e3 f16 C", d3, {"SOLUTION_WFMT": "f16"}, 2e-2),
                          ("e3 i8 C", d3, {"SOLUTION_WFMT": "i8"}, None)):
    env = dict(env, SOLUTION_VERBOSE="")
    P, eng = NL.run_solution_dir(d, X, seq_ix=g, env=env)
    if eng != "c":
        check(f"{name}: C engine selected", False, eng); continue
    dmax = float(np.abs(P[sl] - Pt[sl]).max())
    corr = float(np.corrcoef(P[sl].ravel(), Pt[sl].ravel())[0, 1])
    if tol is None:
        check(f"{name} vs torch", corr >= 0.999 and dmax <= 0.1, f"max|d| {dmax:.2e}, corr {corr:.5f}")
    else:
        check(f"{name} vs torch", dmax <= tol, f"max|d| {dmax:.2e}, corr {corr:.6f}")
    if name.startswith("e3 f32"):
        Pc = P
    if name.startswith("e3 i8"):
        P8 = P

n_ort = min(2500, len(X))
Po, eng = NL.run_solution_dir(d3f, X[:n_ort], seq_ix=g, env={"SOLUTION_ENGINE": "ort"})
dort = float(np.abs(Po[NL.WARMUP:n_ort] - Pc[NL.WARMUP:n_ort]).max())
check("ORT fallback vs e3 f32 C", eng == "ort" and dort <= 1e-4, f"engine {eng}, max|d| {dort:.2e} over {n_ort} rows")

# --q8 storage (the 20 MB-limit route): same int8 engine, int8-rounded weights for the other rungs and the fallback
zq = tmp / "e3q8.zip"
m3.main(dirs["e2f16"][1], str(zq), q8=True)
dq = tmp / "e3q8"
with zipfile.ZipFile(zq) as z:
    z.extractall(dq)
print(f"zip sizes: e3 {z3.stat().st_size / 1e6:.2f} MB, e3 --q8 {zq.stat().st_size / 1e6:.2f} MB", flush=True)
Pq8, eng = NL.run_solution_dir(dq, X, seq_ix=g, env={"SOLUTION_WFMT": "i8"})
d88 = float(np.abs(Pq8[sl] - P8[sl]).max())
check("q8 store: i8 C == plain e3 i8 C", eng == "c" and d88 <= 1e-5, f"max|d| {d88:.2e}")
Pqf, eng = NL.run_solution_dir(dq, X, seq_ix=g, env={"SOLUTION_WFMT": "f32"})
cq = float(np.corrcoef(Pqf[sl].ravel(), Pt[sl].ravel())[0, 1])
check("q8 store: f32 C (int8-rounded weights) vs torch", eng == "c" and cq >= 0.999,
      f"corr {cq:.5f}, max|d| {float(np.abs(Pqf[sl] - Pt[sl]).max()):.2e}")
Pqo, eng = NL.run_solution_dir(dq, X[:n_ort], seq_ix=g, env={"SOLUTION_ENGINE": "ort"})
dqo = float(np.abs(Pqo[NL.WARMUP:n_ort] - Pqf[NL.WARMUP:n_ort]).max())
check("q8 store: ORT fallback (int8 graph) vs q8 f32 C", eng == "ort" and dqo <= 1e-4, f"max|d| {dqo:.2e}")
print("ALL PASS" if fails == 0 else f"{fails} FAILED", flush=True)
sys.exit(1 if fails else 0)
