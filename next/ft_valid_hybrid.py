"""ft_valid.py for hybrid.HybridTCNGRU checkpoints (e.g. from train_distill_hybrid.py): identical CLI, split,
loss, TBPTT loop (TL.fit), EMA evaluation on the held-out set through NL.predict_groups, checkpoints. Only the
checkpoint loader is hybrid-aware (hybrid.load_checkpoint_any: a hybrid checkpoint is rebuilt from its 'arch',
raw / EMA weights as NL.load_checkpoint; any other checkpoint goes to NL.load_checkpoint unchanged), and
--no-export is forced (no ONNX/C engine for the hybrid).

How: ft_valid's module-global `NL` is replaced, for the duration of the call only, by hybrid.NLProxy with
load_checkpoint = hybrid.load_checkpoint_any and a RunDir that also writes hybrid.json (this wrapper's argv);
nextlib / trainloop are untouched. ft_valid runs with sys.argv[0] = ft_valid.py, so config.json is an ordinary
ft_valid.py record and softlabels.valid_provenance() follows it (train groups + the --init / --resume chain).
--resume with a hybrid --init (or a hybrid --resume) must have the same arch as --init (dropout aside; checked
before any run dir is created -- dilations / window change no parameter shape, so the strict load would accept it).

Examples:
  python -B ft_valid_hybrid.py --init runs/<hybrid run>/checkpoints/epoch007.pt --fold H --dry-run
  python -B ft_valid_hybrid.py --init runs/<hybrid run>/checkpoints/epoch007.pt --fold H --lr 1e-4 --name ftHYB_H
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL            # noqa: E402
import hybrid as HY             # noqa: E402
import ft_valid as FV           # noqa: E402

FV_SCRIPT = str(Path(FV.__file__).resolve())


def _default_name(argv) -> str:
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--fold", default=None)
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a, _ = ap.parse_known_args(argv)
    if a.final:
        split = "final"
    elif a.fold is not None and a.fold.upper() == "H":
        split = "H"
    else:
        split = f"k{a.folds}f{a.fold}"
    return "ft_hybrid_" + split + ("_head" if a.head_only else "") + ("_DRY" if a.dry_run else "")


def _parse_ft(argv):
    """ft_valid's own parse() on argv (same abbreviations / errors as ft_valid)."""
    saved = sys.argv
    sys.argv = [FV_SCRIPT] + list(argv)
    try:
        return FV.parse()
    finally:
        sys.argv = saved


def check_resume(init: str, resume) -> bool:
    """SystemExit if --resume and --init differ in arch while either is a hybrid checkpoint. True if checked."""
    if not resume:
        return False
    init_path = Path(FV.ALIASES.get(init, init))
    iarch, ihyb = HY.checkpoint_arch(init_path)
    if not ihyb:
        _, rhyb = HY.checkpoint_arch(resume)
        if rhyb:
            raise SystemExit(f"--resume {resume} is a {HY.MODEL_NAME} checkpoint but --init {init} is not")
        return False                     # GRU --init / GRU --resume: ft_valid's own behaviour, unchanged
    HY.require_same_arch(resume, iarch, f"--init {init_path}")
    return True


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(t in ("-h", "--help") for t in argv):
        print(__doc__)
    if "--no-export" not in argv:
        argv.append("--no-export")
    if not any(t == "--name" or t.startswith("--name=") for t in argv) and not any(t in ("-h", "--help") for t in argv):
        argv += ["--name", _default_name(argv)]
    a = _parse_ft(argv)                  # validation only (argparse; --help prints and exits here)
    resume_checked = check_resume(a.init, a.resume)
    record = dict(wrapper="ft_valid_hybrid.py", argv=[str(Path(__file__).resolve())] + argv,
                  forwarded_argv=[FV_SCRIPT] + argv, resume_arch_checked=resume_checked)
    loaded = []

    def loader(path, weights="auto", dropout=0.10, device="cpu"):
        out = HY.load_checkpoint_any(path, weights=weights, dropout=dropout, device=device)
        loaded.append(out[2]["format"])
        return out

    proxy = HY.NLProxy(dict(load_checkpoint=loader, RunDir=HY.run_dir_with_record(record)))
    saved_nl, saved_argv = FV.NL, sys.argv
    FV.NL = proxy
    # ft_valid.parse() reads sys.argv; argv[0] = ft_valid.py so config.json is a normal ft_valid.py record and
    # softlabels.valid_provenance() recognises it (a hybrid run is identified by config.json init_meta 'arch')
    sys.argv = [FV_SCRIPT] + argv
    try:
        FV.main()
    finally:
        FV.NL, sys.argv = saved_nl, saved_argv
    return loaded


if __name__ == "__main__":
    main()
