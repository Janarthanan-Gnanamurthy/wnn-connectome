"""train_distill.py with the student swapped for an archfam backbone (--arch tfm: StreamTransformer, --arch mingru:
MinGRUStack). Everything else -- CLI, labels and their checks, seeding, data, schedule, AMP, EMA, per-epoch
evaluation on H through NL.predict_groups with HARD labels, checkpoints (TL.save_ckpt; 'arch' carries the model
name), --resume -- is train_distill.main itself. --no-export is forced (no ONNX / C engine for these models).

How: train_distill's module-global `NL` is replaced, for the duration of the call only, by a proxy module
(archfam.NLProxy) whose ResConnectomeAuxiliaryGRU builds the chosen backbone; nextlib / trainloop / softlabels are
untouched. The proxy's RunDir also writes arch.json (this wrapper's full argv, the --ar-* config, the arch) into
the run dir; config.json 'argv' is [train_distill.py, forwarded args]. --resume must be a checkpoint of the same
arch as the --ar-* flags build (dropout aside; checked before any run dir is created).

Arch flags (everything else is passed to train_distill.py unchanged):
  --arch tfm|mingru  --ar-dim 256 --ar-layers 4 --ar-ff 512
  tfm    : --ar-heads 4 --ar-head-dim 64 --ar-window 128
  mingru : --ar-expand 1 --ar-sub 16
train_distill's GRU-shape flags (--hidden --layers --input --block --no-in-norm --no-out-norm --ema-alphas
--std-seqs) are refused; --head-dim and --dropout apply to the backbone's heads / dropout.

Example (dry run, forward only):
  python -B train_distill_arch.py --arch tfm --dry-run --no-include-valid --batch 64 --seed 42 \
      --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL            # noqa: E402
import archfam as AF            # noqa: E402
import train_distill as TD      # noqa: E402

REFUSED = ("--hidden", "--layers", "--input", "--block", "--no-in-norm", "--no-out-norm", "--ema-alphas", "--std-seqs")


def arch_parser():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--arch", required=True, choices=sorted(AF.KINDS))
    ap.add_argument("--ar-dim", type=int, default=256)
    ap.add_argument("--ar-layers", type=int, default=4)
    ap.add_argument("--ar-ff", type=int, default=512)
    ap.add_argument("--ar-heads", type=int, default=4)
    ap.add_argument("--ar-head-dim", type=int, default=64)
    ap.add_argument("--ar-window", type=int, default=128)
    ap.add_argument("--ar-expand", type=int, default=1)
    ap.add_argument("--ar-sub", type=int, default=16)
    ap.add_argument("--ar-events", type=int, default=0, help="tfm: event-memory slots (quote-change rows); 0 = vanilla")
    ap.add_argument("--ar-head", default="direct", choices=list(AF.HEADS), help="direct | spread (structured t0/t1 readout)")
    return ap


def arch_cfg(ns) -> dict:
    if ns.arch == "tfm":
        return dict(dim=ns.ar_dim, n_layers=ns.ar_layers, ff_dim=ns.ar_ff, attn_heads=ns.ar_heads,
                    attn_head_dim=ns.ar_head_dim, attn_window=ns.ar_window, event_slots=ns.ar_events, head=ns.ar_head)
    return dict(dim=ns.ar_dim, n_layers=ns.ar_layers, ff_dim=ns.ar_ff, expand=ns.ar_expand, sub=ns.ar_sub, head=ns.ar_head)


def split_argv(argv):
    if any(t in ("-h", "--help") for t in argv):
        print(__doc__)
        arch_parser().print_help()
        print("\n---- train_distill.py ----")
        TD.parse(["--help"])
    for t in argv:
        key = t.split("=", 1)[0]
        if key.startswith("--") and (key in REFUSED or (len(key) >= 4 and any(r.startswith(key) for r in REFUSED))):
            raise SystemExit(f"train_distill_arch: {key} does not apply to archfam models (use the --ar-* flags)")
    ns, rest = arch_parser().parse_known_args(argv)
    cfg = arch_cfg(ns)
    rest = list(rest)
    if "--no-export" not in rest:
        rest.append("--no-export")
    a = TD.parse(rest)                      # validation only (argparse; no side effects)
    if a.name is None:
        tag = (f"_ev{cfg['event_slots']}" if cfg.get("event_slots") else "") + ("_sp" if cfg.get("head") == "spread" else "")
        name = (f"{ns.arch}_distill_d{cfg['dim']}L{cfg['n_layers']}{tag}_a{a.alpha:g}_wla{a.w_la:g}_s{a.seed}"
                + ("_DRY" if a.dry_run else ""))
        rest += ["--name", name]
    return ns.arch, cfg, rest


def make_factory(kind: str, cfg: dict, built: list):
    def factory(**kw):
        if kw.get("input_variant", "stream") != "stream":
            raise SystemExit("archfam models take the 'stream' input only")
        m = AF.build(kind, head_dim=kw.get("head_dim", 64), dropout=kw.get("dropout", 0.10), **cfg)
        built.append(m)
        return m
    return factory


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    kind, cfg, rest = split_argv(argv)
    a = TD.parse(rest)
    expected = AF.build(kind, head_dim=a.head_dim, dropout=a.dropout, **cfg).arch()
    if a.resume:            # before any run dir: a resumed checkpoint must be the same function (dropout aside)
        AF.require_same_arch(a.resume, expected, "the model built from the --ar-* flags")
    record = dict(wrapper="train_distill_arch.py", kind=kind, argv=[str(Path(__file__).resolve())] + argv, arch_cfg=cfg,
                  forwarded_argv=[str(Path(TD.__file__).resolve())] + rest, arch=expected,
                  resume_arch_checked=bool(a.resume),
                  note="config.json 'args' hidden/layers/block/input are train_distill's unused GRU flags; "
                       "the model is config.json 'arch' (== this arch)")
    built: list = []
    proxy = AF.NLProxy(dict(ResConnectomeAuxiliaryGRU=make_factory(kind, cfg, built),
                            RunDir=AF.run_dir_with_record(record)))
    saved, saved_argv = TD.NL, sys.argv
    TD.NL = proxy
    sys.argv = record["forwarded_argv"]          # config.json argv = [train_distill.py, forwarded args]
    try:
        run = TD.main(None)
    finally:
        TD.NL, sys.argv = saved, saved_argv
    if len(built) != 1 or built[0].arch().get("model") != AF.KINDS[kind]:
        raise RuntimeError(f"train_distill did not build exactly one {AF.KINDS[kind]}")
    m = built[0]
    if AF.arch_diff(m.arch(), expected):
        raise RuntimeError(f"built arch {m.arch()} != expected {expected}")
    run.log(f"archfam {kind}: {m.arch()} params {m.param_breakdown()} step MACs/row {m.step_macs()['total']:,}")
    return run


if __name__ == "__main__":
    main()
