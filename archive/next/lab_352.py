"""Lab-machine run (2026-11-09, RTX 5080): the 3x352 highway candidate on the EXACT recipe of the LB-best 3x320
(LB 0.66505), plus a same-hardware 3x320 control so the comparison is not blurred by GPU differences.
Recipe (= pod_bigt.sh, unchanged): pretrain train_distill.py 7 epochs, batch 64, lr 6e-4, seed 42, causal soft labels
labels/trainBig2_causal_mean.npy + look-ahead labels labels/trainLA_LAe2e_la.npy (w_la 0.5, alpha 0), --no-include-valid;
fine-tune ft_valid.py from pretrain epoch 7 on R (--fold H), lr 1e-4, the 6-epoch cosine schedule stopped after epoch 3
(--stop-after 3; epoch 2 is the packaged one). Lanes run in parallel on GPU 0 (or one after the other with --sequential).
Cross-platform (Windows / Linux), Python only. Nothing is uploaded anywhere.
usage (from this next/ folder):
  python lab_352.py --check              # environment + data + label checksums only
  python lab_352.py                      # smoke tests, then both lanes (3x352 + 3x320 control) in parallel
  python lab_352.py --no-control         # 3x352 only
  python lab_352.py --sequential         # lanes one after the other (if the GPU runs out of memory in parallel)
  python lab_352.py --collect            # (re)build runs/lab352_results.zip from finished runs
Log: runs/lab352_chain.log (LANE_<tag>_DONE per lane, LAB352_DONE at the end); per-step logs runs/lab352_<step>.log.
Result to bring back: runs/lab352_results.zip."""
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
LOG = RUNS / "lab352_chain.log"
LABELS = {"labels/trainBig2_causal_mean.npy": None, "labels/trainLA_LAe2e_la.npy": None}
COMMON = ["--no-include-valid", "--lr", "6e-4", "--seed", "42", "--labels-causal", "labels/trainBig2_causal_mean.npy",
          "--labels-la", "labels/trainLA_LAe2e_la.npy", "--w-la", "0.5", "--alpha", "0.0", "--no-export", "--base-cache", "none"]
_lock = threading.Lock()


def say(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    with _lock:
        RUNS.mkdir(exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


def latest(prefix):
    c = sorted(RUNS.glob(prefix + "_2*"))
    return c[-1] if c else None


def step(name, args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
               CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    rc = 1
    for attempt in (1, 2):
        say(f"START {name} (try {attempt})")
        with open(RUNS / f"lab352_{name}_try{attempt}.log", "w", encoding="utf-8") as out:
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
        say(f"python {sys.version.split()[0]}, torch {torch.__version__}, cuda available {torch.cuda.is_available()}"
            + (f", GPU {torch.cuda.get_device_name(0)}, capability {torch.cuda.get_device_capability(0)}" if torch.cuda.is_available() else ""))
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
    man = json.loads((HERE / "labels" / "LABELS_MD5.json").read_text())
    for rel, want in man.items():
        p = HERE / rel
        if not p.exists():
            say(f"FAIL: missing {rel}"); ok = False; continue
        got = md5(p)
        say(f"{rel}: md5 {got} {'OK' if got == want else 'MISMATCH (expected ' + want + ')'}")
        ok &= got == want
    tp = repo / "datasets" / "train.parquet"
    if tp.exists():
        say(f"train.parquet {tp.stat().st_size / 1e9:.2f} GB (expected ~29.24), valid.parquet "
            f"{(repo / 'datasets' / 'valid.parquet').stat().st_size / 1e9:.2f} GB (expected ~5.62)")
    say("CHECK_OK" if ok else "CHECK_FAILED")
    return ok


def lane(tag, layers, hid):
    pre, ft = f"DBT_{tag}_s42", f"ftDBT_{tag}_H"
    if step(f"pre_{tag}", ["train_distill.py", "--name", pre, *COMMON, "--hidden", str(hid), "--layers", str(layers),
                           "--batch", "64", "--epochs", "7"]):
        init = latest(pre) / "checkpoints" / "epoch007.pt"
        if not step(f"ft_{tag}", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                  "--stop-after", "3", "--name", ft, "--no-export", "--base-cache", "none"]):
            say(f"ft_{tag} FAILED")
    else:
        say(f"pre_{tag} FAILED")
    say(f"LANE_{tag}_DONE")


def summary(lanes):
    for tag, _, _ in lanes:
        for prefix in (f"DBT_{tag}_s42", f"ftDBT_{tag}_H"):
            r = latest(prefix)
            if r is None or not (r / "metrics.jsonl").exists():
                say(f"{prefix}: no metrics"); continue
            rec = [json.loads(l) for l in (r / "metrics.jsonl").read_text().splitlines() if l.strip()]
            say(f"{prefix}: H WP by epoch " + " ".join(f"e{x['epoch']} {x['wp']:.5f}" for x in rec)
                + (f" | train fit (last epoch) {rec[-1].get('train_loss', {}).get('hard_corr', float('nan')):.5f}" if prefix.startswith("DBT") else ""))


def collect(lanes):
    zp = RUNS / "lab352_results.zip"
    keep_pre = ("log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json")
    n = 0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        for tag, _, _ in lanes:
            pre, ft = latest(f"DBT_{tag}_s42"), latest(f"ftDBT_{tag}_H")
            for r in (pre, ft):
                if r is None:
                    continue
                for p in r.rglob("*"):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(r)
                    if r is pre:                         # pretrain: logs + epoch-7 checkpoint + epoch-7 H predictions
                        if not (str(rel) in keep_pre or rel.name in ("epoch007.pt", "ema_epoch07_pred.npy", "groups.npy")):
                            continue
                    z.write(p, f"runs/{r.name}/{rel.as_posix()}"); n += 1
        for p in sorted(RUNS.glob("lab352_*.log")):
            z.write(p, f"runs/{p.name}"); n += 1
        if LOG.exists():
            z.write(LOG, f"runs/{LOG.name}")
    say(f"RESULTS {zp} ({zp.stat().st_size / 1e6:.0f} MB, {n} files) -> bring this file back")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--no-control", action="store_true"); ap.add_argument("--sequential", action="store_true")
    ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    lanes = [("L3H352", 3, 352)] + ([] if a.no_control else [("L3H320", 3, 320)])
    RUNS.mkdir(exist_ok=True)
    if a.collect:
        summary(lanes); collect(lanes); return
    if not check():
        sys.exit(1)
    if a.check:
        return
    say(f"lab352 chain start: lanes {[l[0] for l in lanes]}, {'sequential' if a.sequential else 'parallel'}")
    if not a.skip_smoke:
        for tag, layers, hid in lanes:
            ok = step(f"smoke_pre_{tag}", ["train_distill.py", "--name", f"smoke_DBT_{tag}", *COMMON, "--hidden", str(hid),
                                           "--layers", str(layers), "--max-train-seqs", "2", "--epochs", "1", "--batch", "2"])
            ok = ok and step(f"smoke_ft_{tag}", ["ft_valid.py", "--init", str(latest(f"smoke_DBT_{tag}") / "checkpoints" / "epoch001.pt"),
                                                 "--fold", "H", "--lr", "1e-4", "--epochs", "1", "--max-batches", "2",
                                                 "--name", f"smoke_ftDBT_{tag}_H", "--no-export", "--base-cache", "none"])
            if not ok:
                say(f"SMOKE FAILED ({tag}) - see runs/lab352_smoke_*_{tag}_try*.log"); say("LAB352_DONE (failed)"); sys.exit(1)
            say(f"SMOKE_OK_{tag}")
    if a.sequential:
        for spec in lanes:
            lane(*spec)
    else:
        th = []
        for spec in lanes:
            t = threading.Thread(target=lane, args=spec); t.start(); th.append(t); time.sleep(60)
        for t in th:
            t.join()
    summary(lanes)
    collect(lanes)
    say("LAB352_DONE")


if __name__ == "__main__":
    main()
