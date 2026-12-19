"""Lab-machine run (2026-11-12): HL-GAUSS output + loss on the LB-best 3x320 recipe (previous soft labels kept).
The level loss (|y|-weighted squared error to the soft label) is replaced by the HL-Gauss classification loss
(Imani & White 2018; Farebrother et al. 2024 "Stop Regressing"): head_direct predicts a distribution over 90 bins on
[-2.25, 2.25] (width 0.05, finer than the smallest tick 0.125); the target is a Gaussian bump (std 0.75 bin widths)
around the training target; loss = cross-entropy with the same row weights (|y|+0.1)*s; the model's output is the
distribution's mean (continuous). Bounded per-row loss (no squared blow-up on unpredictable peaks), discrete-friendly,
and reported to scale better with model size and to be more robust to noisy targets than MSE. The Pearson term (0.15)
and the jump/delta aux terms are unchanged (Pearson acts on the output mean).
Recipe otherwise = the LB-best: train_distill.py 3x320, 7 epochs, batch 64, lr 6e-4, seed 42, trainBig2 + LAe2e (w_la 0.5),
alpha 0, --no-include-valid, cosine lr; then the LB-best fine-tune (ft_valid --fold H, lr 1e-4, 6-epoch schedule stopped
after epoch 3; the fine-tune loads the HL head from the checkpoint and uses the same HL loss on the true targets).
Lanes: H90 (cross-entropy weight 1.0, soft labels only); --lane2 adds H90a75 (user 2026-11-12: target = 0.75 * true +
0.25 * soft label, constant through the whole pretraining). Optional --sat: + a self-target fine-tune (beta 0.8) per lane. Nothing is uploaded.
usage (from this next/ folder):
  python lab_hl.py --check             # environment, data, label checksums
  python lab_hl.py [--sat] [--lane2]   # smoke -> HL pretrain(s) -> fine-tune(s)
  python lab_hl.py --collect           # (re)build runs/labhl_results.zip
Log: runs/labhl_chain.log (SMOKE_OK, LANE_<tag>_DONE, LABHL_DONE); per-step logs runs/labhl_<step>_try<n>.log."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
LOG = RUNS / "labhl_chain.log"
COMMON = ["--no-include-valid", "--lr", "6e-4", "--seed", "42", "--labels-causal", "labels/trainBig2_causal_mean.npy",
          "--labels-la", "labels/trainLA_LAe2e_la.npy", "--w-la", "0.5", "--no-export",
          "--base-cache", "none", "--hidden", "320", "--layers", "3", "--hl-bins", "90", "--hl-vmin", "-2.25",
          "--hl-vmax", "2.25", "--hl-sigma", "0.75"]
LANES = {"H90": ["--hl-weight", "1.0", "--alpha", "0.0"],          # soft labels only (the LB-best target)
         "H90a75": ["--hl-weight", "1.0", "--alpha", "0.75"]}      # user 2026-11-12: 75% true + 25% soft, constant
SAT = ["--self-beta", "0.8", "--self-warm", "1", "--self-ramp", "1"]
_lock = threading.Lock()


def say(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _lock:
        RUNS.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


def latest(prefix):
    c = sorted(p for p in RUNS.glob(prefix + "_2*") if p.is_dir())
    return c[-1] if c else None


def step(name, args, tries=2):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    rc = 1
    for attempt in range(1, tries + 1):
        say(f"START {name} (try {attempt})")
        with open(RUNS / f"labhl_{name}_try{attempt}.log", "w", encoding="utf-8") as out:
            rc = subprocess.run([sys.executable, "-B", *args], cwd=HERE, stdout=out, stderr=subprocess.STDOUT, env=env).returncode
        say(f"END {name} exit={rc}")
        if rc == 0:
            return True
        time.sleep(30)
    return False


def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def check():
    ok = True
    try:
        import torch
        say(f"python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, GPUs "
            + ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())))
        if not torch.cuda.is_available():
            say("FAIL: no CUDA GPU visible to torch (RTX 50xx needs: pip install torch --index-url https://download.pytorch.org/whl/cu128)")
            ok = False
        else:
            x = torch.randn(256, 256, device="cuda"); _ = (x @ x).sum().item()
    except Exception as e:
        say(f"FAIL: torch import / CUDA test: {e}"); ok = False
    for mod in ("numpy", "pyarrow", "psutil", "pandas", "scipy"):
        try:
            __import__(mod)
        except Exception:
            say(f"FAIL: python package missing: {mod} (pip install {mod})"); ok = False
    repo = HERE.parent
    for p in (repo / "utils.py", repo / "datasets" / "train.parquet", repo / "datasets" / "valid.parquet"):
        if not p.exists():
            say(f"FAIL: missing {p} (the starter pack must sit one folder above next/)"); ok = False
    man = json.loads((HERE / "labels" / "LABGTA_MD5.json").read_text())
    for rel, want in man.items():
        p = HERE / rel
        if not p.exists():
            say(f"FAIL: missing {rel}"); ok = False; continue
        got = md5(p)
        say(f"{rel}: md5 {got} {'OK' if got == want else 'MISMATCH (expected ' + want + ')'}")
        ok &= got == want
    say("CHECK_OK" if ok else "CHECK_FAILED")
    return ok


def summary(tags):
    for tag in tags:
        for prefix in (f"HL_{tag}_s42", f"ftHL_{tag}_H", f"ftHLsat_{tag}_H"):
            r = latest(prefix)
            if r is None or not (r / "metrics.jsonl").exists():
                say(f"{prefix}: no metrics"); continue
            rec = [json.loads(l) for l in (r / "metrics.jsonl").read_text().splitlines() if l.strip()]
            say(f"{prefix}: H WP by epoch " + " ".join(f"e{x['epoch']} {x['wp']:.5f}" for x in rec))
    say("reference LB-best 3x320 (5090): pretrain H e1-e7 0.67299 / 0.67547 / 0.67603 / 0.67641 / 0.67640 / 0.67653 / 0.67662; "
        "ft e1-e3 0.67735 / 0.68034 / 0.67969")


def collect(tags):
    zp = RUNS / "labhl_results.zip"
    keep_pre = ("log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json")
    n = 0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for tag in tags:
            pre = latest(f"HL_{tag}_s42")
            for r in (pre, latest(f"ftHL_{tag}_H"), latest(f"ftHLsat_{tag}_H")):
                if r is None:
                    continue
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r is pre and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}"); n += 1
        for p in sorted(RUNS.glob("labhl_*.log")):
            z.write(p, f"runs/{p.name}"); n += 1
    say(f"RESULTS {zp} ({zp.stat().st_size / 1e6:.0f} MB, {n} files) -> bring this file back")


def lane(tag, sat):
    pre = f"HL_{tag}_s42"
    if step(f"pre_{tag}", ["train_distill.py", "--name", pre, *COMMON, *LANES[tag], "--batch", "64", "--epochs", "7"]):
        init = latest(pre) / "checkpoints" / "epoch007.pt"
        if not step(f"ft_{tag}", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                  "--stop-after", "3", "--name", f"ftHL_{tag}_H", "--no-export", "--base-cache", "none"]):
            say(f"ft_{tag} FAILED")
        if sat and not step(f"ftsat_{tag}", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                             "--stop-after", "4", "--name", f"ftHLsat_{tag}_H", "--no-export",
                                             "--base-cache", "none", *SAT]):
            say(f"ftsat_{tag} FAILED")
    else:
        say(f"pre_{tag} FAILED")
    say(f"LANE_{tag}_DONE")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--sat", action="store_true"); ap.add_argument("--lane2", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    tags = ["H90"] + (["H90a75"] if a.lane2 else [])
    RUNS.mkdir(exist_ok=True)
    if a.collect:
        summary(tags); collect(tags); return
    if not check():
        sys.exit(1)
    if a.check:
        return
    say(f"labhl chain start: lanes {tags}, self-target ft {'ON' if a.sat else 'off'}")
    if not a.skip_smoke:
        ok = step("smoke_pre", ["train_distill.py", "--name", "smoke_HL", *COMMON, "--hl-weight", "1.0", "--alpha", "0.75",
                                "--max-train-seqs", "2", "--epochs", "1", "--batch", "2"])
        ok = ok and step("smoke_ft", ["ft_valid.py", "--init", str(latest("smoke_HL") / "checkpoints" / "epoch001.pt"),
                                      "--fold", "H", "--lr", "1e-4", "--epochs", "1", "--max-batches", "2",
                                      "--name", "smoke_ftHL_H", "--no-export", "--base-cache", "none"])
        if not ok:
            say("SMOKE FAILED - see runs/labhl_smoke_*_try*.log"); say("LABHL_DONE (failed)"); sys.exit(1)
        say("SMOKE_OK")
    th = []
    for tag in tags:
        t = threading.Thread(target=lane, args=(tag, a.sat)); t.start(); th.append(t); time.sleep(60)
    for t in th:
        t.join()
    summary(tags)
    collect(tags)
    say("LABHL_DONE")


if __name__ == "__main__":
    main()
