"""Lab-machine run (2026-11-12): NEW CAUSAL SOFT LABELS from the two best causal teachers, then the LB-best recipe.
Teachers (pretrains, trained on train only; out-of-sample all-valid non-fine WP): S416 = 3x416 instrument-swap pretrain
(runs/ISW_S416_s42_20261111_203131, 0.6050) and the LB-best 3x320 pretrain (runs/DBT_L3H320_s42_20261108_004503, 0.6043);
their mean scores 0.6051 vs 0.6027 for the teachers behind today's labels (trainBig2).
Steps:
  1. write_labels.py: one pass over all 10,607 train sequences, mean of the two teachers -> labels/trainS4B_causal_mean.npy
     (+ .json sidecar, _done.npy, _manifest.json). Resumable (--resume) if interrupted.
  2. smoke tests (2 train sequences, 2 fine-tune batches).
  3. lane NEW = the EXACT LB-best recipe with only the causal labels swapped: train_distill.py 7 epochs, batch 64,
     lr 6e-4, seed 42, --labels-causal labels/trainS4B_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy
     (w_la 0.5, alpha 0), --no-include-valid; then ft_valid.py from epoch 7 on R (--fold H), lr 1e-4, the 6-epoch
     schedule stopped after epoch 3 (epoch 2 is the one that gets packaged).
     Optional lane CTRL (--control) = the same with today's labels/trainBig2_causal_mean.npy (same-machine control).
     Optional --sat: after each lane's regular fine-tune, a second fine-tune from the SAME pretrain with the self-adaptive
     target (ft_valid --self-beta 0.8 --self-warm 1 --self-ramp 1, otherwise identical, stopped after epoch 4) ->
     ftDNLsat_<lane>_H. Laptop reference (today's labels): e1-e4 0.67730 / 0.68009 / 0.68098 / 0.68010.
  4. runs/labnew_results.zip (logs, metrics, pretrain epoch-7 checkpoint, fine-tune run with its checkpoints + H preds,
     the label manifest). Bring this file back to the laptop; it packages and gates it.
Nothing is uploaded or submitted anywhere. Cross-platform (Windows / Linux), Python only.
usage (from this next/ folder):
  python lab_newlab.py --check          # environment, data, teacher + label checksums only
  python lab_newlab.py                  # labels -> smoke -> NEW lane
  python lab_newlab.py --control        # + the trainBig2 control lane (parallel; on GPU 1 if there are 2+ GPUs)
  python lab_newlab.py --sat            # + after each lane's fine-tune, a self-target fine-tune (beta 0.8) from the same pretrain
  python lab_newlab.py --sequential     # lanes one after the other (only matters with --control)
  python lab_newlab.py --collect        # (re)build runs/labnew_results.zip from finished runs
Log: runs/labnew_chain.log (LABELS_DONE, SMOKE_OK_*, LANE_*_DONE, LABNEW_DONE); per-step logs runs/labnew_<step>_try<n>.log."""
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
LOG = RUNS / "labnew_chain.log"
TAG = "trainS4B"
NEW_LABELS = f"labels/{TAG}_causal_mean.npy"
TEACHERS = ["runs/ISW_S416_s42_20261111_203131/checkpoints/epoch007.pt",
            "runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt"]
LA = "labels/trainLA_LAe2e_la.npy"
BIG2 = "labels/trainBig2_causal_mean.npy"
BASE = ["--no-include-valid", "--lr", "6e-4", "--seed", "42", "--labels-la", LA, "--w-la", "0.5", "--alpha", "0.0",
        "--no-export", "--base-cache", "none"]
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


def step(name, args, gpu="0", tries=2):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               CUDA_VISIBLE_DEVICES=gpu)
    rc = 1
    for attempt in range(1, tries + 1):
        say(f"START {name} (try {attempt}, GPU {gpu})")
        with open(RUNS / f"labnew_{name}_try{attempt}.log", "w", encoding="utf-8") as out:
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


def n_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def check(control):
    ok = True
    try:
        import torch
        say(f"python {sys.version.split()[0]}, torch {torch.__version__}, cuda {torch.cuda.is_available()}, GPUs "
            + ", ".join(f"{i}: {torch.cuda.get_device_name(i)}" for i in range(torch.cuda.device_count())))
        if not torch.cuda.is_available():
            say("FAIL: no CUDA GPU visible to torch (RTX 50xx needs a CUDA 12.8 build: pip install torch --index-url "
                "https://download.pytorch.org/whl/cu128)"); ok = False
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
    man = json.loads((HERE / "labels" / "LABNEW_MD5.json").read_text())
    for rel, want in man.items():
        if rel == BIG2 and not control:
            continue
        p = HERE / rel
        if not p.exists():
            say(f"FAIL: missing {rel}" + (" (850 MB; it was in lab_bundle_352.zip - copy it into next/labels/)" if rel.startswith("labels/") else ""))
            ok = False; continue
        got = md5(p)
        say(f"{rel}: md5 {got} {'OK' if got == want else 'MISMATCH (expected ' + want + ')'}")
        ok &= got == want
    free = __import__("shutil").disk_usage(HERE).free / 1e9
    say(f"free disk {free:.0f} GB (need ~3 GB: new label file 0.85 GB + runs)")
    ok &= free > 3
    say("CHECK_OK" if ok else "CHECK_FAILED")
    return ok


def labels_complete():
    d = HERE / "labels" / f"{TAG}_done.npy"
    if not d.exists():
        return False
    import numpy as np
    done = np.load(d)
    return bool(done.size == 10607 and done.all())


def write_labels():
    if labels_complete():
        say(f"{NEW_LABELS} already complete - skipping label writing"); return True
    for attempt in range(1, 4):                      # a retry always resumes (write_labels never overwrites)
        resume = (HERE / "labels" / f"{TAG}_manifest.json").exists() or (HERE / NEW_LABELS).exists()
        args = ["write_labels.py", "--kind", "train", "--groups", "all", "--out-dir", "labels", "--tag", TAG,
                "--causal", *TEACHERS, "--batch", "32"] + (["--resume"] if resume else [])
        if step(f"labels{attempt}", args, tries=1) and labels_complete():
            break
        time.sleep(30)
    if not labels_complete():
        say("FAIL: label file incomplete after 3 attempts (see runs/labnew_labels*_try1.log)"); return False
    say(f"LABELS_DONE {NEW_LABELS} md5 {md5(HERE / NEW_LABELS)}")
    return True


SAT = ["--self-beta", "0.8", "--self-warm", "1", "--self-ramp", "1"]


def lane(tag, causal, gpu, sat=False):
    pre, ft = f"DNL_{tag}_s42", f"ftDNL_{tag}_H"
    if step(f"pre_{tag}", ["train_distill.py", "--name", pre, *BASE, "--labels-causal", causal, "--hidden", "320",
                           "--layers", "3", "--batch", "64", "--epochs", "7"], gpu=gpu):
        init = latest(pre) / "checkpoints" / "epoch007.pt"
        if not step(f"ft_{tag}", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                  "--stop-after", "3", "--name", ft, "--no-export", "--base-cache", "none"], gpu=gpu):
            say(f"ft_{tag} FAILED")
        if sat and not step(f"ftsat_{tag}", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                             "--stop-after", "4", "--name", f"ftDNLsat_{tag}_H", "--no-export",
                                             "--base-cache", "none", *SAT], gpu=gpu):
            say(f"ftsat_{tag} FAILED")
    else:
        say(f"pre_{tag} FAILED")
    say(f"LANE_{tag}_DONE")


def summary(lanes):
    for tag, _ in lanes:
        for prefix in (f"DNL_{tag}_s42", f"ftDNL_{tag}_H", f"ftDNLsat_{tag}_H"):
            r = latest(prefix)
            if r is None or not (r / "metrics.jsonl").exists():
                say(f"{prefix}: no metrics"); continue
            rec = [json.loads(l) for l in (r / "metrics.jsonl").read_text().splitlines() if l.strip()]
            say(f"{prefix}: H WP by epoch " + " ".join(f"e{x['epoch']} {x['wp']:.5f}" for x in rec))
    say("reference (5090, today's labels): pretrain DBT_L3H320 H e7 0.67662; fine-tune ftDBT_L3H320_H e1-e3 0.67735 / 0.68034 / 0.67969")
    say("reference (laptop, today's labels): self-target ft (beta 0.8) ftSAT_b08_H e1-e4 0.67730 / 0.68009 / 0.68098 / 0.68010")


def collect(lanes):
    zp = RUNS / "labnew_results.zip"
    keep_pre = ("log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json")
    n = 0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for tag, _ in lanes:
            pre, ft, fs = latest(f"DNL_{tag}_s42"), latest(f"ftDNL_{tag}_H"), latest(f"ftDNLsat_{tag}_H")
            for r in (pre, ft, fs):
                if r is None:
                    continue
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r is pre and not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                        continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}"); n += 1
        for p in sorted((HERE / "labels").glob(f"{TAG}_*.json")):
            z.write(p, f"labels/{p.name}"); n += 1
        for p in sorted(RUNS.glob("labnew_*.log")):
            z.write(p, f"runs/{p.name}"); n += 1
    say(f"RESULTS {zp} ({zp.stat().st_size / 1e6:.0f} MB, {n} files) -> bring this file back")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--control", action="store_true"); ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    ap.add_argument("--sat", action="store_true", help="+ a self-target (beta 0.8) fine-tune per lane")
    a = ap.parse_args()
    lanes = [("NEW", NEW_LABELS)] + ([("CTRL", BIG2)] if a.control else [])
    RUNS.mkdir(exist_ok=True)
    if a.collect:
        summary(lanes); collect(lanes); return
    if not check(a.control):
        sys.exit(1)
    if a.check:
        return
    say(f"labnew chain start: lanes {[l[0] for l in lanes]}, self-target ft {'ON' if a.sat else 'off'}, GPUs visible {n_gpus()}")
    if not write_labels():
        say("LABNEW_DONE (failed at labels)"); sys.exit(1)
    if not a.skip_smoke:
        ok = step("smoke_pre", ["train_distill.py", "--name", "smoke_DNL", *BASE, "--labels-causal", NEW_LABELS,
                                "--hidden", "320", "--layers", "3", "--max-train-seqs", "2", "--epochs", "1", "--batch", "2"])
        ok = ok and step("smoke_ft", ["ft_valid.py", "--init", str(latest("smoke_DNL") / "checkpoints" / "epoch001.pt"),
                                      "--fold", "H", "--lr", "1e-4", "--epochs", "1", "--max-batches", "2",
                                      "--name", "smoke_ftDNL_H", "--no-export", "--base-cache", "none"])
        if ok and a.sat:                             # warm 0 so the self-target branch (EMA model target) runs in 2 batches
            ok = step("smoke_ftsat", ["ft_valid.py", "--init", str(latest("smoke_DNL") / "checkpoints" / "epoch001.pt"),
                                      "--fold", "H", "--lr", "1e-4", "--epochs", "1", "--max-batches", "2",
                                      "--name", "smoke_ftDNLsat_H", "--no-export", "--base-cache", "none",
                                      "--self-beta", "0.8", "--self-warm", "0", "--self-ramp", "1"])
        if not ok:
            say("SMOKE FAILED - see runs/labnew_smoke_*_try*.log"); say("LABNEW_DONE (failed)"); sys.exit(1)
        say("SMOKE_OK")
    gpus = [str(i) for i in range(max(1, n_gpus()))]
    if a.sequential or len(lanes) == 1:
        for tag, causal in lanes:
            lane(tag, causal, gpus[0], a.sat)
    else:
        th = []
        for i, (tag, causal) in enumerate(lanes):
            t = threading.Thread(target=lane, args=(tag, causal, gpus[i % len(gpus)], a.sat)); t.start(); th.append(t); time.sleep(60)
        for t in th:
            t.join()
    summary(lanes)
    collect(lanes)
    say("LABNEW_DONE")


if __name__ == "__main__":
    main()
