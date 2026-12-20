"""Package a C-engine submission from one or more highway-ResGRU-aux ONNX step models (same architecture,
hidden size % 64 == 0). Ensemble members are averaged; ORT fallback holds member 0 only.
usage: python make_solution.py <out_dir> <member0.onnx> [member1.onnx ...] [--fp16] [--probe N]
   writes <out_dir>/{solution.py, gru_engine.c, weights.npz, model_packed.onnx} and <out_dir>.zip
"""
import os, re, shutil, sys, zipfile
import numpy as np
import onnx
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model_spec as ms
import build_onnx as bo

args = sys.argv[1:]
fp16 = "--fp16" in args
probe = 0
if "--probe" in args:
    probe = int(args[args.index("--probe") + 1]); del args[args.index("--probe"): args.index("--probe") + 2]
args = [a for a in args if a != "--fp16"]
out, members = args[0], args[1:]
os.makedirs(out, exist_ok=True)
Ws = [ms.extract(p) for p in members]
np.savez(os.path.join(out, "weights.npz"), **{f"m{i}/{k}": v for i, W in enumerate(Ws) for k, v in W.items()})
m, S = bo.build_packed([Ws[0]], impl="op", gelu_mode="ms", exact_where=False)
onnx.save(m, os.path.join(out, "model_packed.onnx"))
shutil.copy(os.path.join(HERE, "cengine", "gru_engine.c"), out)
src = open(os.path.join(HERE, "solution_c", "solution.py")).read()
src = re.sub(r"^FP16_WEIGHTS = .*$", f"FP16_WEIGHTS = {fp16}", src, flags=re.M)
src = re.sub(r"^TIMING_PROBE_COPIES = .*$", f"TIMING_PROBE_COPIES = {probe}", src, flags=re.M)
open(os.path.join(out, "solution.py"), "w").write(src)
with zipfile.ZipFile(out.rstrip("\\/") + ".zip", "w", zipfile.ZIP_DEFLATED) as z:
    for f in ["solution.py", "gru_engine.c", "weights.npz", "model_packed.onnx"]:
        z.write(os.path.join(out, f), f)
print("wrote", out, "members", len(Ws), "fp16", fp16, "probe", probe, "zip bytes", os.path.getsize(out.rstrip("\\/") + ".zip"))
