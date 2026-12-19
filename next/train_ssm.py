"""train_ssm.py -- train a selective state-space model (ssm.SSDStack: Mamba-2 / SSD mixer stack) for the Alfa
Connectome challenge, with the training objective set up for the competition metric.

  python -B train_ssm.py pretrain [--ssm-* flags] [train_distill.py flags]
  python -B train_ssm.py ft --init runs/<SSM pretrain run>/checkpoints/epoch007.pt [ft_valid.py flags]
  python -B train_ssm.py all [--ssm-* flags] [train_distill.py flags] [--ft-extra "<ft_valid.py flags>"]
  python -B train_ssm.py {pretrain|ft|all} --show            # print the resolved command line(s) and exit

  pretrain : the student is the SSM; data, labels, schedule, AMP, EMA, per-epoch evaluation on H (official WP, hard
             labels), checkpoints and --resume are train_distill.py's own (train_distill.main runs unchanged).
  ft       : ft_valid.py from an SSDStack checkpoint (valid R = all 1,873 minus H, evaluated on H every epoch).
  all      : pretrain, then ft from the pretrain's last checkpoint (same --seed / --runs-root / --dry-run).

-------------------------------------------------------------------------------------------- training objective
Metric: S = 1/2 sum_k corr_w(clip(p_k), clip(y_k)), w = |clip(y_k)|, ONE weighted Pearson per target over ALL scored
rows of the dataset (sequences pooled). The loss follows from three facts:

 (a) The weights depend on the target only, so over all predictors the weighted correlation is maximised (up to an
     affine map, which Pearson ignores) by the |y|-tilted conditional mean f*(x) = E[|y| y | x] / E[|y| | x], which is
     exactly the minimiser of the |y|-weighted squared error. -> level term  sum w (p - t)^2 / sum w  with w = |y|
     (pretrain adds a floor 0.1 so near-zero rows still shape the representation; fine-tune uses the exact metric
     weights, floor 0). The output stays a continuous posterior mean (snapping / flattening it measured -0.006..-0.05).
 (b) + 0.15 * (1 - weighted Pearson(p, t; w = |y|)) per chunk and target: the metric itself, scale/shift invariant.
 (c) Only `is_scored` rows count, and they are ~9 % of valid rows chosen by a mask (train has no mask). So:
       stage 1  PRETRAIN on train.parquet (10,607 seqs, all rows >= step 99) toward DISTILLED targets
                t = 0.5 * causal-teacher mean + 0.5 * LA25 look-ahead teacher (alpha 0; weights, aux heads and the
                evaluation stay on the hard y). The teacher mean is a lower-variance estimate of f* -- this was the
                LB lever (+0.0021) in pretraining; aux: jump BCE 0.05 + delta Huber 0.05 (heads unused at inference).
       stage 2  FINE-TUNE on valid R with HARD labels, row multiplier 1[scored] + 0.1 * 1[unscored], floor 0,
                level term normalised by the batch's total weight (norm 'batch', global like the metric).
                lr 1e-4, 3 epochs: the LB-proven setting -- every longer / stronger valid fine-tune (13-epoch,
                all-valid, warm restarts) fitted the valid period and LOST on the public LB, so the default stops at 3.
SSM-specific choices: no weight decay on the SSM dynamics (A_log, dt_bias, D: wd would drag every head's time scale
to A = -1, dt = 0.69); the SSD scan runs in fp32 under AMP; TBPTT over 1000-row chunks with the conv and SSM states
carried (detached) across chunks, so every row sees the whole sequence prefix; batch 64 / lr 6e-4 / 7 epochs = the
same budget as the LB-best 2x256 GRU control, so the two are comparable on H.

Default model (--ssm-*): dim 192, 4 layers, expand 2 (d_inner 384), head size 64 (6 heads), d_state 64, 1 group,
conv 4, scan blocks of 50, no MLP: 1.11 M parameters (2x256 GRU: 1.16 M), 1.37 M MACs per streamed row.

Recipe defaults are inserted BEFORE your arguments (argparse keeps the last value, so anything you pass wins);
--no-recipe drops them. --include-valid drops the pretrain's --no-include-valid (then train_distill requires
cross-fitted --labels-*-valid). --no-export is always forced (no ONNX / C-engine path for this model yet).
Every run writes runs/<name>_<timestamp>/ (never overwrites; ssm.json records this wrapper's argv and the objective).
"""
from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL            # noqa: E402
import archfam as AF            # noqa: E402
import trainloop as TL          # noqa: E402
import ssm as SSM               # noqa: E402
import train_distill as TD      # noqa: E402
import ft_valid as FV           # noqa: E402

TD_SCRIPT = str(Path(TD.__file__).resolve())
FV_SCRIPT = str(Path(FV.__file__).resolve())

# (flag, value or None for store_true). Labels are the LB-best pretrain's (0.5 causal4 mean + 0.5 LA25 e2e teacher).
RECIPE_PRETRAIN = [
    ("--no-include-valid", None), ("--batch", "64"), ("--lr", "6e-4"), ("--wd", "1e-2"), ("--epochs", "7"),
    ("--chunk-len", "1000"), ("--seed", "42"), ("--loss", "trainy"),
    ("--labels-causal", "labels/trainC_causal_mean.npy"), ("--labels-la", "labels/trainLA_LAe2e_la.npy"),
    ("--w-la", "0.5"), ("--alpha", "0.0"),
]
RECIPE_FT = [
    ("--fold", "H"), ("--lr", "1e-4"), ("--epochs", "3"), ("--batch", "32"), ("--wd", "1e-4"), ("--chunk-len", "1000"),
    ("--u", "0.1"), ("--w-floor", "0.0"), ("--lambda-corr", "0.15"), ("--norm", "batch"),
]
OBJECTIVE = dict(
    metric="global weighted Pearson, w=|clip(y)|, scored rows, mean of t0/t1",
    pretrain="sum (|y|+0.1)(p-t)^2/sum(|y|+0.1) + 0.15(1-wPearson) + 0.05 jumpBCE + 0.05 deltaHuber; "
             "t = 0.5 causal-teacher mean + 0.5 LA25 teacher; train.parquet only",
    ft="sum |y|*m*(p-y)^2 / batch weight + 0.15(1-wPearson), m = 1[scored] + 0.1*1[unscored]; hard labels; valid R",
    ssm="no weight decay on A_log/dt_bias/D; SSD scan fp32 under AMP; states carried across 1000-row chunks",
)
# flags that build or wrap a GRU (they do not apply to SSDStack)
REFUSED_PRE = ("--hidden", "--layers", "--input", "--block", "--no-in-norm", "--no-out-norm", "--ema-alphas",
               "--std-seqs", "--lambda-level", "--level-mid", "--level-weight", "--level-floor")
REFUSED_FT = ("--lambda-level", "--lambda-seq", "--level-proto", "--proj", "--level-mid")


def ssm_parser():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--ssm-dim", type=int, default=192, help="residual width")
    ap.add_argument("--ssm-layers", type=int, default=4)
    ap.add_argument("--ssm-expand", type=int, default=2, help="d_inner = expand * dim")
    ap.add_argument("--ssm-head-size", type=int, default=64, help="channels per SSM head (Mamba-2 headdim)")
    ap.add_argument("--ssm-state", type=int, default=64, help="d_state N")
    ap.add_argument("--ssm-groups", type=int, default=1, help="B/C groups shared by the heads")
    ap.add_argument("--ssm-conv", type=int, default=4, help="causal depthwise conv width")
    ap.add_argument("--ssm-block", type=int, default=50, help="SSD scan block length (numerics/memory only)")
    ap.add_argument("--ssm-ff", type=int, default=0, help="SwiGLU MLP width after each mixer (0 = none, pure Mamba-2)")
    ap.add_argument("--ssm-head", default="direct", choices=list(AF.HEADS))
    ap.add_argument("--ssm-dt-min", type=float, default=1e-3, help="init: smallest per-head dt (longest time scale)")
    ap.add_argument("--ssm-dt-max", type=float, default=0.1, help="init: largest per-head dt")
    ap.add_argument("--ssm-a-min", type=float, default=1.0)
    ap.add_argument("--ssm-a-max", type=float, default=16.0)
    return ap


def wrapper_parser():
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--no-recipe", action="store_true", help="do not insert the recipe defaults")
    ap.add_argument("--include-valid", action="store_true", help="pretrain: also train on valid R (needs valid labels)")
    ap.add_argument("--show", action="store_true", help="print the resolved command line(s) and exit")
    ap.add_argument("--ft-extra", default="", help="all: extra ft_valid.py arguments (one string)")
    return ap


def ssm_cfg(ns, head_dim: int, dropout: float) -> dict:
    return dict(dim=ns.ssm_dim, n_layers=ns.ssm_layers, expand=ns.ssm_expand, head_size=ns.ssm_head_size,
                d_state=ns.ssm_state, n_groups=ns.ssm_groups, d_conv=ns.ssm_conv, block_len=ns.ssm_block,
                ff_dim=ns.ssm_ff, head=ns.ssm_head, head_dim=head_dim, dropout=dropout, dt_min=ns.ssm_dt_min,
                dt_max=ns.ssm_dt_max, a_min=ns.ssm_a_min, a_max=ns.ssm_a_max)


def _given(argv, flag) -> bool:
    return any(t == flag or t.startswith(flag + "=") for t in argv)


def _refuse(argv, refused, stage):
    for t in argv:
        key = t.split("=", 1)[0]
        if key.startswith("--") and (key in refused or (len(key) >= 4 and any(r.startswith(key) for r in refused))):
            raise SystemExit(f"train_ssm {stage}: {key} does not apply to the SSM (GRU / level-head flag)")


def with_recipe(argv, recipe, skip=()):
    """recipe flags not given by the user, PREPENDED (user values come later and win in argparse)."""
    pre = []
    for flag, val in recipe:
        if flag in skip or _given(argv, flag):
            continue
        pre += [flag] if val is None else [flag, val]
    return pre + list(argv)


def _parse_with(module_parse, script, argv):
    saved = sys.argv
    sys.argv = [script] + list(argv)
    try:
        return module_parse()
    finally:
        sys.argv = saved


def _force(argv, flag):
    return argv if flag in argv else argv + [flag]


# ----------------------------------------------------------------------------------------------- pretrain
def resolve_pretrain(argv, w):
    _refuse(argv, REFUSED_PRE, "pretrain")
    ns, rest = ssm_parser().parse_known_args(argv)
    skip = ("--no-include-valid",) if w.include_valid else ()
    rest = rest if w.no_recipe else with_recipe(rest, RECIPE_PRETRAIN, skip)
    rest = _force(rest, "--no-export")
    a = TD.parse(rest)                                  # argparse validation only
    cfg = ssm_cfg(ns, a.head_dim, a.dropout)
    if a.name is None:
        rest += ["--name", f"SSM_d{cfg['dim']}L{cfg['n_layers']}N{cfg['d_state']}_s{a.seed}" + ("_DRY" if a.dry_run else "")]
        a = TD.parse(rest)
    return cfg, rest, a


def run_pretrain(argv, w, record_extra=None):
    cfg, rest, a = resolve_pretrain(argv, w)
    expected = SSM.build(**cfg).arch()
    if a.resume:                                         # before any run dir: same function (dropout aside)
        r = SSM.checkpoint_arch(a.resume)
        if r is None:
            raise SystemExit(f"--resume {a.resume} is not an {SSM.SSM_NAME} checkpoint")
        d = AF.arch_diff(r, expected)
        if d:
            raise SystemExit(f"--resume {a.resume}: arch differs: " + "; ".join(f"{k}: {v[0]} vs {v[1]}" for k, v in d.items()))
    record = dict(wrapper="train_ssm.py", stage="pretrain", argv=[str(Path(__file__).resolve())] + list(argv),
                  forwarded_argv=[TD_SCRIPT] + rest, ssm_cfg=cfg, arch=expected, objective=OBJECTIVE,
                  note="config.json 'args' hidden/layers/block/input are train_distill's unused GRU flags; "
                       "the model is config.json 'arch' (== this arch)", **(record_extra or {}))
    built = []

    def factory(**kw):
        if kw.get("input_variant", "stream") != "stream":
            raise SystemExit("the SSM takes the 'stream' input only")
        m = SSM.build(**cfg)
        built.append(m)
        return m

    proxy = AF.NLProxy(dict(ResConnectomeAuxiliaryGRU=factory, RunDir=AF.run_dir_with_record(record, "ssm.json")))
    saved_nl, saved_argv, saved_opt = TD.NL, sys.argv, TL.build_optimizer
    TD.NL, sys.argv, TL.build_optimizer = proxy, [TD_SCRIPT] + rest, SSM.build_optimizer
    try:
        run = TD.main(None)
    finally:
        TD.NL, sys.argv, TL.build_optimizer = saved_nl, saved_argv, saved_opt
    if len(built) != 1 or AF.arch_diff(built[0].arch(), expected):
        raise RuntimeError("train_distill did not build exactly the expected SSDStack")
    m = built[0]
    run.log(f"SSDStack {m.arch()} params {m.param_breakdown()} step MACs/row {m.step_macs()['total']:,}")
    return run


# ----------------------------------------------------------------------------------------------- fine-tune
def resolve_ft(argv, w, default_name=None):
    _refuse(argv, REFUSED_FT, "ft")
    rest = list(argv)
    if not w.no_recipe:
        skip = ("--fold",) if (_given(rest, "--fold") or _given(rest, "--final")) else ()
        rest = with_recipe(rest, RECIPE_FT, skip)
    rest = _force(rest, "--no-export")
    a = _parse_with(FV.parse, FV_SCRIPT, rest)
    if a.name is None:
        split = "final" if a.final else ("H" if str(a.fold).upper() == "H" else f"k{a.folds}f{a.fold}")
        rest += ["--name", (default_name or "ftSSM") + f"_{split}" + ("_DRY" if a.dry_run else "")]
        a = _parse_with(FV.parse, FV_SCRIPT, rest)
    return rest, a


def run_ft(argv, w, default_name=None, record_extra=None):
    rest, a = resolve_ft(argv, w, default_name)
    init_path = Path(FV.ALIASES.get(a.init, a.init))
    iarch = SSM.checkpoint_arch(init_path)
    if iarch is None:
        raise SystemExit(f"--init {init_path} is not an {SSM.SSM_NAME} checkpoint (use ft_valid.py for GRUs)")
    if a.resume:
        rarch = SSM.checkpoint_arch(a.resume)
        d = AF.arch_diff(rarch, iarch) if rarch is not None else {"model": (None, SSM.SSM_NAME)}
        if d:
            raise SystemExit(f"--resume {a.resume}: arch differs from --init: {d}")
    record = dict(wrapper="train_ssm.py", stage="ft", argv=[str(Path(__file__).resolve())] + list(argv),
                  forwarded_argv=[FV_SCRIPT] + rest, init_arch=iarch, objective=OBJECTIVE, **(record_extra or {}))
    loaded = []

    def loader(path, weights="auto", dropout=0.10, device="cpu"):
        out = SSM.load_checkpoint_any(path, weights=weights, dropout=dropout, device=device)
        loaded.append(out[2]["format"])
        return out

    proxy = AF.NLProxy(dict(load_checkpoint=loader, RunDir=AF.run_dir_with_record(record, "ssm.json")))
    saved_nl, saved_argv, saved_opt = FV.NL, sys.argv, TL.build_optimizer
    FV.NL, sys.argv, TL.build_optimizer = proxy, [FV_SCRIPT] + rest, SSM.build_optimizer
    try:
        FV.main()
    finally:
        FV.NL, sys.argv, TL.build_optimizer = saved_nl, saved_argv, saved_opt
    if loaded != ["ssm"]:
        raise RuntimeError(f"ft_valid loaded {loaded}, expected one SSM checkpoint")
    return rest


# ----------------------------------------------------------------------------------------------- main
PASS_TO_FT = ("--seed", "--runs-root", "--no-amp", "--nondeterministic", "--dry-run", "--ram-cache-gb", "--prefetch",
              "--eval-batch", "--dropout", "--dry-train-seqs", "--dry-eval-seqs")


def _carry(argv, flags):
    """the given flags (with their values) from argv, for the ft half of 'all'."""
    out, i = [], 0
    store_true = {"--no-amp", "--nondeterministic", "--dry-run"}
    while i < len(argv):
        key = argv[i].split("=", 1)[0]
        if key in flags:
            if "=" in argv[i] or key in store_true:
                out.append(argv[i])
                i += 1
                continue
            out += argv[i:i + 2]
            i += 2
            continue
        i += 1
    return out


def last_checkpoint(run_path: Path) -> Path:
    cks = sorted(p for p in (Path(run_path) / "checkpoints").glob("epoch*.pt") if not p.name.endswith(".tmp"))
    if not cks:
        raise SystemExit(f"no checkpoint in {run_path}/checkpoints")
    return cks[-1]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        ssm_parser().print_help()
        wrapper_parser().print_help()
        return None
    stage, argv = argv[0], argv[1:]
    if stage not in ("pretrain", "ft", "all"):
        raise SystemExit(f"unknown stage {stage!r}: pretrain | ft | all")
    if any(t in ("-h", "--help") for t in argv):
        print(__doc__)
        if stage in ("pretrain", "all"):
            ssm_parser().print_help()
            TD.parse(["--help"])
        else:
            _parse_with(FV.parse, FV_SCRIPT, ["--help"])
        return None
    w, argv = wrapper_parser().parse_known_args(argv)
    if stage == "ft":
        if w.show:
            rest, _ = resolve_ft(argv, w)
            print("ft_valid.py " + " ".join(shlex.quote(t) for t in rest))
            return None
        return run_ft(argv, w)
    if stage == "pretrain":
        if w.show:
            cfg, rest, _ = resolve_pretrain(argv, w)
            print(f"SSDStack {cfg}\ntrain_distill.py " + " ".join(shlex.quote(t) for t in rest))
            return None
        return run_pretrain(argv, w)
    # all: pretrain, then fine-tune from its last checkpoint
    ft_argv = _carry(argv, PASS_TO_FT) + shlex.split(w.ft_extra)
    if w.show:
        cfg, rest, a = resolve_pretrain(argv, w)
        frest, _ = resolve_ft(["--init", "<pretrain run>/checkpoints/<last>.pt"] + ft_argv, w, "ft" + a.name)
        print(f"SSDStack {cfg}\n[1] train_distill.py " + " ".join(shlex.quote(t) for t in rest)
              + "\n[2] ft_valid.py " + " ".join(shlex.quote(t) for t in frest))
        return None
    run = run_pretrain(argv, w, record_extra=dict(chain="all"))
    ck = last_checkpoint(run.path)
    pre_name = Path(run.path).name.rsplit("_", 2)[0]
    run.log(f"chain: fine-tuning from {ck}")
    return run_ft(["--init", str(ck)] + ft_argv, w, default_name="ft" + pre_name,
                  record_extra=dict(chain="all", pretrain_run=str(run.path)))


if __name__ == "__main__":
    main()
