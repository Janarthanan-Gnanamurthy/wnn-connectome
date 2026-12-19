"""train_distill.py with the student swapped for hybrid.HybridTCNGRU (TCN front-end + 2 x highway GRU + local
causal multi-query attention). Everything else -- CLI, labels and their checks, seeding, data, schedule, AMP, EMA,
per-epoch evaluation on H through NL.predict_groups with HARD labels, checkpoints (TL.save_ckpt, 'arch' carries
model='HybridTCNGRU'), --resume -- is train_distill.main itself. --no-export is forced (no ONNX/C engine for
the hybrid).

How: train_distill's module-global `NL` is replaced, for the duration of the call only, by a proxy module
(hybrid.NLProxy) whose ResConnectomeAuxiliaryGRU builds the hybrid; nextlib / trainloop / softlabels are untouched.
The proxy's RunDir also writes hybrid.json (this wrapper's full argv, the --hy-* config, the arch) into the run dir;
config.json 'argv' is [train_distill.py, forwarded args]. --resume must be a hybrid checkpoint with the same arch as
the --hy-* flags build (dropout aside; checked before any run dir is created -- dilations / window change no
parameter shape, so the strict state_dict load alone would accept a different function).

Hybrid flags (everything else is passed to train_distill.py unchanged):
  --hy-hidden 256 --hy-u-dim 128 --hy-tcn-ch 128 --hy-dilations 1,2,4,8 --hy-attn-heads 4 --hy-attn-head-dim 32
  --hy-attn-window 64 --hy-layers 2
train_distill's GRU-shape flags (--hidden --layers --input --block --no-in-norm --no-out-norm --ema-alphas
--std-seqs) are refused; --head-dim and --dropout apply to the hybrid.

Example (dry run, forward only):
  python -B train_distill_hybrid.py --dry-run --no-include-valid --batch 64 --seed 42 \
      --labels-causal labels/trainC_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL            # noqa: E402
import hybrid as HY             # noqa: E402
import train_distill as TD      # noqa: E402

REFUSED = ("--hidden", "--layers", "--input", "--block", "--no-in-norm", "--no-out-norm", "--ema-alphas", "--std-seqs")


def hybrid_parser():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--hy-hidden", type=int, default=256)
    ap.add_argument("--hy-u-dim", type=int, default=128)
    ap.add_argument("--hy-tcn-ch", type=int, default=128)
    ap.add_argument("--hy-dilations", default="1,2,4,8")
    ap.add_argument("--hy-attn-heads", type=int, default=4)
    ap.add_argument("--hy-attn-head-dim", type=int, default=32)
    ap.add_argument("--hy-attn-window", type=int, default=64)
    ap.add_argument("--hy-layers", type=int, default=2)
    return ap


def split_argv(argv):
    if any(t in ("-h", "--help") for t in argv):
        print(__doc__)
        hybrid_parser().print_help()
        print("\n---- train_distill.py ----")
        TD.parse(["--help"])
    for t in argv:
        key = t.split("=", 1)[0]
        if key.startswith("--") and (key in REFUSED or (len(key) >= 4 and any(r.startswith(key) for r in REFUSED))):
            raise SystemExit(f"train_distill_hybrid: {key} does not apply to the hybrid (use the --hy-* flags)")
    hy, rest = hybrid_parser().parse_known_args(argv)
    hcfg = dict(hidden_dim=hy.hy_hidden, u_dim=hy.hy_u_dim, tcn_channels=hy.hy_tcn_ch,
                tcn_dilations=tuple(int(x) for x in hy.hy_dilations.split(",")), attn_heads=hy.hy_attn_heads,
                attn_head_dim=hy.hy_attn_head_dim, attn_window=hy.hy_attn_window, n_layers=hy.hy_layers)
    rest = list(rest)
    if "--no-export" not in rest:
        rest.append("--no-export")
    a = TD.parse(rest)                      # validation only (argparse; no side effects)
    if a.name is None:
        name = (f"hybrid_distill_h{hcfg['hidden_dim']}_a{a.alpha:g}_wla{a.w_la:g}_s{a.seed}"
                + ("_DRY" if a.dry_run else ""))
        rest += ["--name", name]
    return hcfg, rest


def make_factory(hcfg: dict, built: list):
    def factory(**kw):
        if kw.get("input_variant", "stream") != "stream":
            raise SystemExit("the hybrid takes the 'stream' input only")
        m = HY.HybridTCNGRU(head_dim=kw.get("head_dim", 64), dropout=kw.get("dropout", 0.10), **hcfg)
        built.append(m)
        return m
    return factory


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    hcfg, rest = split_argv(argv)
    a = TD.parse(rest)
    expected = HY.HybridTCNGRU(head_dim=a.head_dim, dropout=a.dropout, **hcfg).arch()
    if a.resume:            # before any run dir: a resumed checkpoint must be the same function (dropout aside)
        HY.require_same_arch(a.resume, expected, "the model built from the --hy-* flags")
    record = dict(wrapper="train_distill_hybrid.py", argv=[str(Path(__file__).resolve())] + argv,
                  hybrid_cfg={k: (list(v) if isinstance(v, tuple) else v) for k, v in hcfg.items()},
                  forwarded_argv=[str(Path(TD.__file__).resolve())] + rest, arch=expected,
                  resume_arch_checked=bool(a.resume),
                  note="config.json 'args' hidden/layers/block/input are train_distill's unused GRU flags; "
                       "the model is config.json 'arch' (== this arch)")
    built: list = []
    proxy = HY.NLProxy(dict(ResConnectomeAuxiliaryGRU=make_factory(hcfg, built),
                            RunDir=HY.run_dir_with_record(record)))
    saved, saved_argv = TD.NL, sys.argv
    TD.NL = proxy
    sys.argv = record["forwarded_argv"]          # config.json argv = [train_distill.py, forwarded args]
    try:
        run = TD.main(None)
    finally:
        TD.NL, sys.argv = saved, saved_argv
    if len(built) != 1 or not isinstance(built[0], HY.HybridTCNGRU):
        raise RuntimeError("train_distill did not build exactly one HybridTCNGRU")
    m = built[0]
    if HY.arch_diff(m.arch(), expected):
        raise RuntimeError(f"built arch {m.arch()} != expected {expected}")
    run.log(f"hybrid: {m.arch()} params {m.param_breakdown()} step MACs/row {m.step_macs()['total']:,}")
    return run


if __name__ == "__main__":
    main()
