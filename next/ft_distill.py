"""Scored-row fine-tune on VALID with cross-fitted teacher labels: ft_valid.py + soft targets (softlabels.fit_soft).

Identical to ft_valid.py (same CLI, init / optimizer-state loading, splits, row weights
w = (|clip(y)|+w_floor) * (1[scored] + u*1[unscored]), norm 'batch' by default, schedule, EMA, evaluation on the
HARD labels -- with --fold H on H exactly like ft_valid --, checkpoints, export) except the level/Pearson target:
    yt = alpha * clip(y) + (1 - alpha) * clip(L)        (default alpha 0.2: target 0.2*y + 0.8*label)
    L  = labels[g]                                      (e.g. labels/xfit/valid_la_xfit.npy from ft_cola.py --assemble)
         or (1 - w_la) * labels[g] + w_la * labels_la[g] with --labels-la.
Before training the run REFUSES (exit) if any training sequence's label is missing (coverage 0 / NaN), non-finite,
or not cross-fitted: every producer of the label of g must be recorded (sidecar provenance) as never having trained
on g, nor on any evaluation sequence. So with the ft_cola labels --fold H works (fold models trained on R only);
--final and K-fold over all valid refuse (H has no cross-fitted label; a K-fold eval fold would leak into the labels
of the other folds through the fold models). Labels from train-only teachers (write_labels.py) are out-of-sample for
every valid sequence and are accepted for any split.
--alpha 1 reproduces ft_valid.py exactly (same first-batch loss; dry-run check 9).

Examples:
  python ft_distill.py --init runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt --fold H --lr 1e-4 \
      --labels labels/xfit/valid_la_xfit.npy --alpha 0.2 --dry-run
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import softlabels as SL       # noqa: E402
from ft_valid import ALIASES  # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="ckbest | epoch5 | cklatest | path to .pt")
    ap.add_argument("--init-weights", default="auto", choices=["auto", "ema", "raw"])
    ap.add_argument("--optimizer-state", default="load", choices=["load", "fresh"])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=str, help="fold index (with --folds) or 'H'")
    g.add_argument("--final", action="store_true", help="train on all 1,873 valid sequences")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=2026)
    ap.add_argument("--fold-file", default=None)
    # soft labels
    ap.add_argument("--labels", required=True, help="valid-kind label file (1873, 20000, 2), e.g. valid_la_xfit.npy")
    ap.add_argument("--labels-la", default=None, help="optional second valid label file, mixed with --w-la")
    ap.add_argument("--w-la", type=float, default=0.0, help="L = (1 - w_la) * labels + w_la * labels_la")
    ap.add_argument("--alpha", type=float, default=0.2, help="yt = alpha * y + (1 - alpha) * L (constant)")
    # loss
    ap.add_argument("--u", type=float, default=0.1)
    ap.add_argument("--w-floor", type=float, default=0.0)
    ap.add_argument("--lambda-corr", type=float, default=0.15)
    ap.add_argument("--aux", action="store_true")
    ap.add_argument("--lambda-jump", type=float, default=0.05)
    ap.add_argument("--lambda-delta", type=float, default=0.05)
    ap.add_argument("--norm", default="batch", choices=["batch", "chunk"])
    # optimisation
    ap.add_argument("--head-only", action="store_true")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=1000)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--nondeterministic", action="store_true")
    # io
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--base-cache", default="auto")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--eval-raw", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--resume", default=None)
    # dry run
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    ap.add_argument("--max-batches", type=int, default=0)
    a = ap.parse_args(argv)
    if not 0.0 <= a.alpha <= 1.0:
        ap.error("--alpha must be in [0, 1]")
    if not 0.0 <= a.w_la <= 1.0 or (a.w_la > 0 and not a.labels_la):
        ap.error("--w-la must be in [0, 1] and needs --labels-la when > 0")
    return a


def build_split(a):
    """== ft_valid.py's split logic. Returns (split, train_groups, eval_groups, fold_info, fold_record)."""
    if a.final:
        split = "final"
    elif a.fold.upper() == "H":
        split = "H"
    else:
        split = f"k{a.folds}f{int(a.fold)}"
    H = NL.heldout_groups()
    fold_info = dict(split=split)
    fr = None
    if split == "H":
        eval_groups = list(H)
        train_groups = [g for g in range(NL.N_VALID) if g not in set(H)]
    elif split == "final":
        train_groups = list(range(NL.N_VALID))
        eval_groups = list(H)
        fold_info["eval_is_in_sample"] = True
    else:
        if a.fold_file:
            fr = json.loads(Path(a.fold_file).read_text())
            if int(fr["K"]) != a.folds or len(fr["fold"]) != NL.N_VALID:
                raise SystemExit(f"{a.fold_file}: K={fr['K']} n={len(fr['fold'])} does not match --folds {a.folds}")
            fold_seed, fold_file = str(fr["seed"]), str(Path(a.fold_file).resolve())
        else:
            fr = NL.load_or_make_folds(a.folds, a.fold_seed)
            fold_seed = a.fold_seed
            fold_file = str(NL.TOOLKIT / "folds" / f"folds_K{a.folds}_seed{a.fold_seed}.json")
        fold = np.asarray(fr["fold"])
        i = int(a.fold)
        assert 0 <= i < a.folds
        eval_groups = [int(g) for g in np.where(fold == i)[0]]
        train_groups = [int(g) for g in np.where(fold != i)[0]]
        fold_info.update(K=a.folds, fold=i, fold_seed=fold_seed, fold_file=fold_file)
    assert not (set(eval_groups) & set(train_groups)) or split == "final"
    return split, train_groups, eval_groups, fold_info, fr


def main(argv=None):
    a = parse(argv)
    init_path = Path(ALIASES.get(a.init, a.init))
    comps = [(a.labels, 1.0 - a.w_la)] + ([(a.labels_la, a.w_la)] if a.labels_la and a.w_la > 0 else [])
    labels = SL.LabelSource({"valid": comps})            # opens + validates the files' shape/kind (no RNG)
    split, train_groups, eval_groups, fold_info, fr = build_split(a)
    name = a.name or f"ftd_{a.init if a.init in ALIASES else init_path.stem}_{split}_a{a.alpha:g}" \
        + ("_head" if a.head_only else "") + ("_DRY" if a.dry_run else "")
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"run dir {run.path}  device {device}")

    model, ck, meta = NL.load_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
    log(f"init {meta['path']} md5 {meta['md5']} format {meta['format']} weights {meta['weights_used']} "
        f"epoch {meta['epoch']} stored best_val_wp {meta['best_val_wp']} arch {meta['arch']}")

    H = NL.heldout_groups()
    if fr is not None:
        run.save_json("folds_copy.json", fr)
    if a.dry_run:
        train_groups = train_groups[: a.dry_train_seqs]
        eval_groups = eval_groups[: a.dry_eval_seqs]
    cls = NL.valid_classes()
    fold_info.update(n_train=len(train_groups), n_eval=len(eval_groups),
                     n_eval_in_H=int(sum(g in set(H) for g in eval_groups)),
                     eval_class_counts=np.bincount(cls[eval_groups], minlength=4).tolist(),
                     train_class_counts=np.bincount(cls[train_groups], minlength=4).tolist())
    run.save_json("split.json", dict(fold_info, train_groups=train_groups, eval_groups=eval_groups))
    log(f"split {split}: train {len(train_groups)} valid seqs, eval {len(eval_groups)} "
        f"({fold_info['n_eval_in_H']} in H); eval classes {fold_info['eval_class_counts']}")

    # ---- labels: refuse missing / non-finite / not cross-fitted (incl. producers that saw an eval sequence)
    items = [("valid", g) for g in train_groups]
    lcheck = SL.check_training_labels(labels, items, eval_groups, strict_valid=True, scan=True, log=log)
    run.save_json("labels_check.json", lcheck)

    base_cache = None
    if a.base_cache == "auto":
        key = {"ckbest": "ckbest", "epoch5": "epoch5", "cklatest": "cklatest"}.get(a.init)
        if key and meta["weights_used"] == ("ema" if key != "epoch5" else "raw"):
            base_cache = NL.find_base_cache(key)
    elif a.base_cache != "none":
        base_cache = Path(a.base_cache)
    log(f"base cache for comparison: {base_cache}")

    cfg = TL.TrainCfg(epochs=1 if a.dry_run else a.epochs, batch=min(a.batch, max(1, len(train_groups))) if a.dry_run else a.batch,
                      chunk=a.chunk_len, lr=a.lr, wd=a.wd, warmup_frac=a.warmup_frac, lr_floor=a.lr_floor,
                      sched=a.sched, clip=a.clip, ema_decay=a.ema_decay, amp=not a.no_amp, seed=a.seed,
                      head_only=a.head_only, u=a.u, prefetch=a.prefetch, ram_cache_gb=a.ram_cache_gb,
                      eval_batch=a.eval_batch, eval_raw=a.eval_raw, export=not a.no_export,
                      export_fp16_pkg=a.fp16_pkg, deterministic=not a.nondeterministic,
                      max_batches=1 if a.dry_run else a.max_batches, dry_run=a.dry_run)
    lcfg = NL.LossCfg(w_floor=a.w_floor, lambda_corr=a.lambda_corr,
                      lambda_jump=a.lambda_jump if a.aux else 0.0, lambda_delta=a.lambda_delta if a.aux else 0.0,
                      norm=a.norm)
    # the weights descend from --init and (when given) --resume: both chains are part of this run's provenance
    wprov, parents = SL.weights_parents([init_path, a.resume])
    lprov = SL.union_provenance(labels, items)
    tov = SL.provenance_union(train_groups, wprov, lprov)
    eval_leak = sorted(set(wprov or []) & set(eval_groups))
    log(f"weights provenance (--init{' + --resume' if a.resume else ''} chains): "
        f"{'UNKNOWN' if wprov is None else f'{len(wprov)} valid seqs'}; recorded trained_on_valid "
        f"{'unknown' if tov is None else len(tov)}")
    if eval_leak:
        log(f"WARNING: the --init/--resume weights trained on {len(eval_leak)} evaluation sequence(s) "
            f"(e.g. {eval_leak[:3]}): eval is in-sample")
    run.save_json("config.json", dict(argv=sys.argv if argv is None else argv, args=vars(a), train_cfg=asdict(cfg),
                                      loss_cfg=asdict(lcfg), init_meta=meta, base_cache=base_cache, repo=NL.REPO,
                                      soft_labels=dict(alpha=a.alpha, w_la=a.w_la, labels=labels.describe()),
                                      valid_provenance=dict(trained_on_valid=tov, parents=parents,
                                                            how="train groups + init/resume chains + label "
                                                                "producers")))
    reader = NL.SeqReader()
    resume_ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    extra = dict(init_meta=meta, split=fold_info, script="ft_distill.py", soft_labels=dict(alpha=a.alpha, w_la=a.w_la),
                 eval_flags=dict(eval_in_sample=(split == "final") or bool(eval_leak)))
    history, exp, dig = SL.fit_soft(run, model, device, reader, items, eval_groups, lcfg, cfg, ck,
                                    load_opt=(a.optimizer_state == "load"), base_cache=base_cache,
                                    ckpt_extra=extra, labels=labels, alpha=a.alpha, resume_ck=resume_ck)
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path))
    log("done")
    labels.close()
    return run


if __name__ == "__main__":
    main()
