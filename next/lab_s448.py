"""Lab-machine run (2026-11-12): S448 = the S416 recipe (instrument-swap augmentation 0.5, dropout 0.2) at 3x448.
Why: model capacity on train data is the one lever that has kept transferring to the LB (width 128->256 +0.0026,
3x256->3x320 +0.0014, depth +0.0013/+0.0007); the swap augmentation (i1 placed in the i0 slot, +50% sequences) made
3x416 trainable without the overfit that sank plain 3x384s (S416: pretrain H e7 0.67716 vs LB-best 0.67662, best
all-valid pretrain 0.6050 vs 0.6043; ft e2 H NF +0.0009). The new engine (int4 + AVX2 emulation of VNNI) runs int4 on
every platform host, so 3x448 (~1.16x S416's compute, ~92 us/row local est., S416 79) now fits the time budget.
Recipe (= pod_iswap.sh lane S416, only --hidden changed): train_distill.py 7 epochs, batch 64, lr 6e-4, seed 42,
labels trainBig2 causal + LAe2e look-ahead (w_la 0.5, alpha 0), swap labels trainSWAP_{causal_mean,la},
--swap-frac 0.5 --dropout 0.2 --no-include-valid; then ft_valid.py from epoch 7 on R (--fold H), lr 1e-4, the 6-epoch
schedule stopped after epoch 3 (epoch 2 is the packaged one). Optional --sat: + a self-target fine-tune (beta 0.8).
Nothing is uploaded anywhere. Cross-platform (Windows / Linux), Python only.
usage (from this next/ folder):
  python lab_s448.py --check     # environment, data, label + a6-cache checksums only
  python lab_s448.py             # smoke -> S448 pretrain -> fine-tune
  python lab_s448.py --sat       # + the self-target fine-tune from the same pretrain
  python lab_s448.py --collect   # (re)build runs/labs448_results.zip
Log: runs/labs448_chain.log (SMOKE_OK, PRE_DONE, LANE_S448_DONE, LABS448_DONE); per-step logs runs/labs448_<step>_try<n>.log."""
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
LOG = RUNS / "labs448_chain.log"
COMMON = ["--no-include-valid", "--lr", "6e-4", "--seed", "42", "--labels-causal", "labels/trainBig2_causal_mean.npy",
          "--labels-la", "labels/trainLA_LAe2e_la.npy", "--labels-causal-swap", "labels/trainSWAP_causal_mean.npy",
          "--labels-la-swap", "labels/trainSWAP_la.npy", "--w-la", "0.5", "--alpha", "0.0", "--no-export",
          "--base-cache", "none", "--swap-frac", "0.5", "--dropout", "0.2", "--layers", "3"]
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
        with open(RUNS / f"labs448_{name}_try{attempt}.log", "w", encoding="utf-8") as out:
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
    man = json.loads((HERE / "labels" / "LABS448_MD5.json").read_text())
    for rel, want in man.items():
        p = HERE / rel
        if not p.exists():
            say(f"FAIL: missing {rel}"); ok = False; continue
        got = md5(p)
        say(f"{rel}: md5 {got} {'OK' if got == want else 'MISMATCH (expected ' + want + ')'}")
        ok &= got == want
    for side in ("trainSWAP_causal_mean.json", "trainSWAP_la.json", "trainSWAP_done.npy", "trainSWAP_manifest.json"):
        if not (HERE / "labels" / side).exists():
            say(f"FAIL: missing labels/{side} (comes with the data zip)"); ok = False
    say("CHECK_OK" if ok else "CHECK_FAILED")
    return ok


def summary():
    for prefix in ("ISW_S448_s42", "ftISW_S448_H", "ftISWsat_S448_H"):
        r = latest(prefix)
        if r is None or not (r / "metrics.jsonl").exists():
            say(f"{prefix}: no metrics"); continue
        rec = [json.loads(l) for l in (r / "metrics.jsonl").read_text().splitlines() if l.strip()]
        say(f"{prefix}: H WP by epoch " + " ".join(f"e{x['epoch']} {x['wp']:.5f}" for x in rec))
    say("reference S416 (5090): pretrain H e1-e7 0.67286 / 0.67502 / ... / e7 0.67716; LB-best 3x320 pretrain e7 0.67662; "
        "LB-best ft e1-e3 0.67735 / 0.68034 / 0.67969")


def collect():
    zp = RUNS / "labs448_results.zip"
    keep_pre = ("log.txt", "config.json", "metrics.jsonl", "summary.json", "split.json", "optimizer_info.json", "labels_check.json")
    n = 0
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
        pre, ft, fs = latest("ISW_S448_s42"), latest("ftISW_S448_H"), latest("ftISWsat_S448_H")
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
        for p in sorted(RUNS.glob("labs448_*.log")):
            z.write(p, f"runs/{p.name}"); n += 1
    say(f"RESULTS {zp} ({zp.stat().st_size / 1e6:.0f} MB, {n} files) -> bring this file back")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true"); ap.add_argument("--collect", action="store_true")
    ap.add_argument("--sat", action="store_true"); ap.add_argument("--skip-smoke", action="store_true")
    a = ap.parse_args()
    RUNS.mkdir(exist_ok=True)
    if a.collect:
        summary(); collect(); return
    if not check():
        sys.exit(1)
    if a.check:
        return
    say(f"labs448 chain start (self-target ft {'ON' if a.sat else 'off'})")
    if not a.skip_smoke:
        ok = step("smoke_pre", ["train_distill.py", "--name", "smoke_S448", *COMMON, "--hidden", "448",
                                "--max-train-seqs", "2", "--epochs", "1", "--batch", "2"])
        ok = ok and step("smoke_ft", ["ft_valid.py", "--init", str(latest("smoke_S448") / "checkpoints" / "epoch001.pt"),
                                      "--fold", "H", "--lr", "1e-4", "--epochs", "1", "--max-batches", "2",
                                      "--name", "smoke_ftS448_H", "--no-export", "--base-cache", "none"])
        if not ok:
            say("SMOKE FAILED - see runs/labs448_smoke_*_try*.log"); say("LABS448_DONE (failed)"); sys.exit(1)
        say("SMOKE_OK")
    if step("pre_S448", ["train_distill.py", "--name", "ISW_S448_s42", *COMMON, "--hidden", "448", "--batch", "64", "--epochs", "7"]):
        init = latest("ISW_S448_s42") / "checkpoints" / "epoch007.pt"
        say("PRE_DONE")
        if not step("ft_S448", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                "--stop-after", "3", "--name", "ftISW_S448_H", "--no-export", "--base-cache", "none"]):
            say("ft_S448 FAILED")
        if a.sat and not step("ftsat_S448", ["ft_valid.py", "--init", str(init), "--fold", "H", "--lr", "1e-4", "--epochs", "6",
                                             "--stop-after", "4", "--name", "ftISWsat_S448_H", "--no-export",
                                             "--base-cache", "none", *SAT]):
            say("ftsat_S448 FAILED")
    else:
        say("pre_S448 FAILED")
    say("LANE_S448_DONE")
    summary()
    collect()
    say("LABS448_DONE")


if __name__ == "__main__":
    main()
