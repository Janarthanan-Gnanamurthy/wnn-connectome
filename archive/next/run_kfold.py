"""Launch the K fold fine-tune runs of ft_valid.py one after another, then the OOF gate.

  python run_kfold.py --tag lr2e-4 -- --init ckbest --epochs 6 --lr 2e-4
  python run_kfold.py --tag smoke --folds 5 -- --init ckbest --dry-run          # forward-only rehearsal
Everything after "--" is passed to ft_valid.py (do not pass --fold/--folds/--name there).
Each fold writes its own new run dir runs/kfold_<tag>_f<i>_<timestamp>/; the gate writes runs/gate_<tag>_<ts>/.
"""
from __future__ import annotations

import argparse
import glob
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    argv = sys.argv[1:]
    passthru = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthru = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=2026)
    ap.add_argument("--only", type=str, default=None, help="comma list of folds to run (default all)")
    ap.add_argument("--base", default=None,
                    help="gate base (ckbest | epoch5 | cklatest | path). Default: the --init alias passed to ft_valid "
                         "(review fix: the old fixed default 'ckbest' mis-based '-- --init epoch5' runs)")
    ap.add_argument("--base2", default=None, help="default: the other of ckbest/epoch5")
    ap.add_argument("--no-gate", action="store_true")
    a = ap.parse_args(argv)
    for bad in ("--fold", "--folds", "--name", "--final"):
        if any(p == bad or p.startswith(bad + "=") for p in passthru):
            raise SystemExit(f"do not pass {bad} after '--'")
    # review fix: the gate base must be the model the folds were fine-tuned FROM, otherwise the gate's delta mixes
    # (init vs ckbest) with the fine-tune effect.  Resolve it before any fold is trained.
    init = None
    for k, p in enumerate(passthru):
        if p == "--init" and k + 1 < len(passthru):
            init = passthru[k + 1]
        elif p.startswith("--init="):
            init = p.split("=", 1)[1]
    raw_init = any(p == "--init-weights" and k + 1 < len(passthru) and passthru[k + 1] == "raw"
                   for k, p in enumerate(passthru)) or "--init-weights=raw" in passthru
    if a.base is None:
        if init in ("ckbest", "epoch5", "cklatest") and not (raw_init and init != "epoch5"):
            a.base = init
        elif not a.no_gate:
            raise SystemExit(f"--init {init!r} has no cached base predictions; pass --base <cache.npy> "
                             "(build it with make_base_cache.py) or --no-gate")
    if a.base2 is None and not a.no_gate:
        a.base2 = "epoch5" if a.base != "epoch5" else "ckbest"
    print(f"gate base: {a.base}  base2: {a.base2}", flush=True)
    folds = [int(x) for x in a.only.split(",")] if a.only else list(range(a.folds))
    runs_root = HERE / "runs"
    for i in folds:
        name = f"kfold_{a.tag}_f{i}"
        cmd = [sys.executable, str(HERE / "ft_valid.py"), "--folds", str(a.folds), "--fold", str(i),
               "--fold-seed", str(a.fold_seed), "--name", name] + passthru
        if i != folds[0] and "--no-export" not in passthru:
            cmd.append("--no-export")      # fold models are throw-away; export only the first as a pipeline check
        print(">>", " ".join(cmd), flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            raise SystemExit(f"fold {i} failed with exit code {r.returncode}")
    if not a.no_gate:
        dirs = []
        for i in range(a.folds):
            hits = sorted(glob.glob(str(runs_root / f"kfold_{a.tag}_f{i}_*")))
            if hits:
                dirs.append(hits[-1])           # newest run of each fold
        cmd = [sys.executable, str(HERE / "gate.py"), "--runs", *dirs, "--base", a.base, "--name", f"gate_{a.tag}"]
        if a.base2:
            cmd += ["--base2", a.base2]
        if len(dirs) != a.folds:
            cmd.append("--allow-partial")
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
