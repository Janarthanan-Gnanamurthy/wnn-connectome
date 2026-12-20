"""Package a fine-tuned 'Hold & Strike' TwoSpeedGRU checkpoint (export_ckpt.py cannot: its ONNX step export has no
marker-gated lane). Steps:
  1. EMA weights -> engine2 member (NL.engine2_member: verified vs an independent float64 torch module, markers injected)
  2. engine2 fp16 package (intermediate; > 20 MB for HS1) -> parity on --parity H groups, full sequences, official
     DataPoint contract: C fp16 vs torch fp32 (exact features)
  3. engine3 zip with --q8 storage (int8 matrices + scales in weights.npz and the fallback graph) -> ready_zips/<name>.zip,
     refused if > 20 MB (the platform's upload limit)
Nothing is uploaded. Then run valzip.py / engine_eval.py (i8, all 256 H seqs) / time_zips.py (TIME_GROUP=209) on the zip.
usage: python export_twospeed.py FT_RUN_DIR EPOCH NAME [--parity 2]"""
import argparse
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch

NEXT = Path(__file__).resolve().parent
sys.path.insert(0, str(NEXT))
sys.path.insert(0, str(NEXT / "engine3"))
import nextlib as NL      # noqa: E402
import make_e3_zip as m3  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("epoch", type=int); ap.add_argument("name")
ap.add_argument("--parity", type=int, default=2, help="number of H groups for the fp16 parity check")
ap.add_argument("--out-dir", default=str(NEXT / "ready_zips"), help="where the zip goes (dry runs: elsewhere)")
a = ap.parse_args()
out_zip = Path(a.out_dir) / f"{a.name}.zip"
if out_zip.exists():
    raise SystemExit(f"exists: {out_zip}")
ck = Path(a.run) / "checkpoints" / f"epoch{a.epoch:03d}.pt"
model, _, meta = NL.load_checkpoint(ck, weights="ema")
model.eval()
if type(model).__name__ != "TwoSpeedGRU":
    raise SystemExit(f"{ck} is a {type(model).__name__}, not a TwoSpeedGRU (use package_engine2.sh)")
run = NL.RunDir(f"exp_{a.name}", None)
log = run.log
log(f"ckpt {meta['path']} md5 {meta['md5']} weights {meta['weights_used']} arch {meta['arch']}")
member = NL.engine2_member(model, desc=ck.parent.parent.name + f" e{a.epoch}")
log(f"member: {member[2]}")
info = NL.package_engine2([member], run.path / "candidate_c2", fp16=True)
log(f"engine2 fp16 package: {info['zip']} ({info['zip_bytes'] / 1e6:.1f} MB, intermediate)")

# parity: engine2 fp16 C package vs torch on full H sequences (DataPoint contract)
groups = list(NL.heldout_groups())[: a.parity]
reader = NL.SeqReader()
Pt, Y, M = NL.predict_groups(model, reader, groups, batch=len(groups), device=torch.device("cpu"))
Pt = np.clip(Pt, -2, 2)
worst, Pcs = 0.0, []
for i, g in enumerate(groups):
    X = np.asarray(reader.read("valid", g)[0], np.float32)
    Pc, eng = NL.run_solution_dir(run.path / "candidate_c2", X, seq_ix=g)
    if eng != "c":
        raise SystemExit(f"parity: C engine not selected ({eng})")
    sl = slice(NL.WARMUP, len(X))
    d = np.abs(Pc[sl] - Pt[i, sl])
    mk = np.abs(X[:, NL.A6_COL_RAW] - np.float32(NL.MARKER_VALUE)) < np.float32(NL.MARKER_TOL)
    log(f"parity group {g} ({100 * mk.mean():.1f}% marker rows): fp16 C vs torch max|d| {d.max():.2e} mean {d.mean():.2e}")
    worst = max(worst, float(d.max()))
    Pcs.append(np.nan_to_num(Pc))
wt = NL.wp_from_moments(NL.seq_moments(Y, Pt, M).sum(0))[0]
wc = NL.wp_from_moments(NL.seq_moments(Y, np.stack(Pcs), M).sum(0))[0]
log(f"WP on parity groups: torch {wt:.6f}, fp16 C {wc:.6f} (diff {wc - wt:+.2e})")
if worst > 0.05 or abs(wc - wt) > 2e-4:
    raise SystemExit(f"PARITY FAILED (max|d| {worst:.2e}, WP diff {wc - wt:+.2e}) -> {run.path}")
log("parity pass")

m3.main(info["zip"], str(out_zip), q8=True)
size = out_zip.stat().st_size
if size > m3.LIMIT:
    out_zip.rename(out_zip.with_suffix(".OVER20MB.zip"))
    raise SystemExit(f"zip is {size / 1e6:.1f} MB > 20 MB: renamed, not for upload")
with zipfile.ZipFile(out_zip) as z:
    log("zip members: " + ", ".join(f"{i.filename} {i.file_size}" for i in z.infolist()))
log(f"EXPORT_OK {out_zip} ({size / 1e6:.2f} MB)")
