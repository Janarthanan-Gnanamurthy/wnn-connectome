"""From-scratch soft-label (distillation) training: train_member.py + teacher labels written by write_labels.py.

Identical to train_member.py (same CLI, model, data, seeding, schedule, EMA, evaluation on H with HARD labels,
checkpoints, export) except for the level/Pearson target of every chunk (softlabels.fit_soft):
    label  L  = (1 - w_la) * causal_mean + w_la * la          (float32 from the fp16 label files, indexed by g)
    target yt = alpha * clip(y) + (1 - alpha) * clip(L)       (alpha constant, default 0 = pure teacher labels;
                                                               --alpha-end ramps it per step = teacher annealing)
Every weight ((|y|+floor)*s, |y|*s) and the jump/delta aux terms stay on the hard label y. --alpha 1 reproduces
train_member.py exactly (same first-batch loss and initial digest; test_softlabels checks 3-4, dry-run check 8).
The deployed student is the unchanged NL.ResConnectomeAuxiliaryGRU (labels enter only the loss).

Labels: --labels-causal / --labels-la for TRAIN sequences (e.g. labels/train_causal_mean.npy, labels/train_la.npy);
if valid sequences are trained on (default, as train_member.py: R = valid minus H) --labels-causal-valid /
--labels-la-valid are required and must be cross-fitted / out-of-sample (every producer known never to have trained on
that sequence nor on H). Before training every training sequence's label is checked (coverage, finite, no producer
trained on an evaluation sequence); the run refuses to start otherwise.

Examples:
  python train_distill.py --dry-run --no-include-valid --batch 32 --seed 42 --alpha 1.0 \
      --labels-causal labels/train_causal_mean.npy --labels-la labels/train_la.npy
  python train_distill.py --name D1_s42 --no-include-valid --batch 32 --seed 42 --fp16-pkg \
      --labels-causal labels/train_causal_mean.npy --labels-la labels/train_la.npy --w-la 0.5 --alpha 0.0
"""
from __future__ import annotations

import argparse
import random
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import softlabels as SL       # noqa: E402
from train_member import LOSS_PRESETS, compute_input_stats   # noqa: E402


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    # architecture (identical to train_member.py)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--input", default="stream", choices=list(NL.INPUT_VARIANTS))
    ap.add_argument("--ema-alphas", default=None,
                    help="multiscale: comma-separated EMA rates (default %s)" % ",".join(str(a) for a in NL.MS_DEFAULT_ALPHAS))
    ap.add_argument("--block", default="highway", choices=list(NL.BLOCK_TYPES))
    ap.add_argument("--slow-hidden", type=int, default=0,
                    help="> 0: 'Hold & Strike' two-speed GRU, slow lane of this width stepped only on a6 marker rows "
                         "(the fast lane is --layers x --hidden on every row)")
    ap.add_argument("--slow-layers", type=int, default=3, help="slow-lane highway blocks (with --slow-hidden)")
    ap.add_argument("--no-in-norm", action="store_true")
    ap.add_argument("--no-out-norm", action="store_true")
    ap.add_argument("--std-seqs", type=int, default=64, help="raw_std: train sequences used for mean/std")
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--wdrop", type=float, default=0.0,
                    help="2026-11-13 AWD weight-drop (DropConnect) on each GRU's weight_hh, per chunk (training only)")
    ap.add_argument("--locked-drop", action="store_true",
                    help="block output dropout uses one mask per (sequence, unit) per chunk (variational/locked)")
    ap.add_argument("--in-drop", type=float, default=0.0, help="locked dropout on the projected input (training only)")
    # data
    ap.add_argument("--no-include-valid", action="store_true", help="train on train.parquet only")
    ap.add_argument("--siam-layers", type=int, default=0,
                    help="2026-11-15 Siamese-instrument GRU: shared input projection + this many weight-tied tower "
                         "blocks (hidden/2 per instrument), then dense fusion blocks; 0 = off (NL.SiameseGRU)")
    ap.add_argument("--valid-scored-u", type=float, default=None)
    ap.add_argument("--max-train-seqs", type=int, default=0, help="smoke runs only")
    ap.add_argument("--drop-cols", default=None,
                    help="zero these raw feature columns in every sequence read (train, eval, export), e.g. 52:104 = the i1 block")
    # loss
    ap.add_argument("--loss", default="trainy", choices=sorted(LOSS_PRESETS))
    ap.add_argument("--w-floor", type=float, default=None)
    ap.add_argument("--lambda-corr", type=float, default=None)
    ap.add_argument("--lambda-jump", type=float, default=None)
    ap.add_argument("--lambda-delta", type=float, default=None)
    ap.add_argument("--norm", default=None, choices=["chunk", "batch"])
    ap.add_argument("--lambda-rank", type=float, default=None, help="pairwise ordering loss (NL.rank_loss); 0 = off")
    ap.add_argument("--rank-pairs", type=int, default=None)
    ap.add_argument("--rank-tau", type=float, default=None)
    ap.add_argument("--lambda-move-seq", type=float, default=None, help="per-sequence |m|-weighted Pearson loss on Move")
    ap.add_argument("--lambda-dir", type=float, default=None, help="scale-free big-move directional sign-margin loss")
    ap.add_argument("--dir-tau", type=float, default=None)
    ap.add_argument("--dir-min-move", type=float, default=None)
    ap.add_argument("--lambda-level", type=float, default=0.0,
                    help="level head (level.py LevelGRU): + lambda * cross-entropy of the true tick level on every row")
    ap.add_argument("--level-mid", type=int, default=128)
    ap.add_argument("--level-weight", default=None, choices=["uniform", "absy", "sqrty"],
                    help="row weights of the level loss: uniform | absy (|y|+floor, like the metric) | sqrty")
    ap.add_argument("--level-floor", type=float, default=None)
    ap.add_argument("--target-weights", default=None,
                    help="per-target loss weights 'w0,w1' (soft-label loss), e.g. '2,0' = a t0-only model; default 1,1")
    lt = ap.add_argument_group("Lattice Latch (latch.py): the model's own staircase output, trained end to end")
    lt.add_argument("--latch", action="store_true", help="LatchGRU on top of the level head (needs --lambda-level > 0)")
    lt.add_argument("--lambda-stair", type=float, default=0.5)
    lt.add_argument("--stair-floor", type=float, default=0.1)
    lt.add_argument("--stair-corr", type=float, default=0.15)
    lt.add_argument("--lambda-jumpk", type=float, default=0.1)
    lt.add_argument("--latch-rate", type=float, default=0.02, help="target revisions per row without a change marker")
    lt.add_argument("--latch-dual-lr", type=float, default=1.0)
    lt.add_argument("--latch-ramp", type=int, default=3000,
                    help="optimizer steps over which staircase/revision terms ramp in (the level head learns first)")
    lt.add_argument("--latch-gamma", type=float, default=1.0)
    lt.add_argument("--latch-floor", type=float, default=0.1)
    lt.add_argument("--latch-tau", type=float, default=0.5)
    lt.add_argument("--latch-band", type=int, default=4)
    lt.add_argument("--latch-mid", type=int, default=64)
    lt.add_argument("--latch-detach", action="store_true",
                    help="staircase gradients stop at the GRU: the backbone trains as without the latch")
    co = ap.add_argument_group("coarse specialist (coarse.py)")
    co.add_argument("--only-class", type=int, default=None, help="train and evaluate on this tick class only (3 = coarse)")
    co.add_argument("--coarse-joint", action="store_true", help="joint (fair-price, spread) state head + score-optimal readout")
    co.add_argument("--lambda-joint", type=float, default=0.3)
    co.add_argument("--joint-mid", type=int, default=128)
    co.add_argument("--coarse-mix", action="store_true",
                    help="ALL-CLASS model + coarse joint head, blended by a tick-class head: y = P(coarse) readout + (1-P) head_direct")
    co.add_argument("--lambda-class", type=float, default=0.1)
    co.add_argument("--adapter-heads", action="store_true",
                    help="ALL-CLASS model: shared head + small per-tick-class corrections (zero-init), L2-penalised")
    co.add_argument("--lambda-adapt", type=float, default=0.2)
    co.add_argument("--adapter-mid", type=int, default=32)
    co.add_argument("--group-heads", action="store_true",
                    help="ALL-CLASS model with one regression head per tick class, blended by a tick-class head")
    mt = ap.add_argument_group("MTP (mtp.py): heads that forecast the HARD targets / inputs k rows ahead")
    mt.add_argument("--mtp", action="store_true")
    mt.add_argument("--mtp-offsets", default="8,32,128")
    mt.add_argument("--mtp-weights", default="0.5,0.3,0.2")
    mt.add_argument("--lambda-mtp", type=float, default=0.2)
    mt.add_argument("--mtp-x-offsets", default="8,32")
    mt.add_argument("--lambda-mtp-x", type=float, default=0.05)
    mt.add_argument("--mtp-mid", type=int, default=64)
    mt.add_argument("--mtp-scale-seqs", type=int, default=24)
    # soft labels
    ap.add_argument("--labels-causal", default=None, help="train-kind causal-mean labels (n_train, 20000, 2)")
    ap.add_argument("--labels-la", default=None, help="train-kind look-ahead labels")
    ap.add_argument("--labels-causal-valid", default=None, help="valid-kind causal labels (only with valid items)")
    ap.add_argument("--labels-la-valid", default=None, help="valid-kind look-ahead labels (only with valid items)")
    ap.add_argument("--la-schedule", default=None,
                    help="teacher curriculum: 'EPOCHS=PATH;EPOCHS=PATH', e.g. '1-2=labels/a.npy;3=labels/b.npy;4-5=labels/c.npy' "
                         "-- the look-ahead label file per epoch (train items only; same causal labels and w_la); "
                         "epochs not listed use --labels-la")
    # instrument-swap recipe (research/clean_v2_20261111/DESIGN.md): extra train items of kind 'trainswap'
    ap.add_argument("--swap-frac", type=float, default=0.0,
                    help="add this fraction of the train sequences again with i0 <-> i1 swapped (kind 'trainswap')")
    ap.add_argument("--swap-seed", type=int, default=7, help="which swapped sequences are drawn (fixed subset)")
    ap.add_argument("--labels-causal-swap", default=None, help="causal labels of the swapped train sequences")
    ap.add_argument("--labels-la-swap", default=None, help="look-ahead labels of the swapped train sequences")
    ap.add_argument("--w-la", type=float, default=0.5, help="L = (1 - w_la) * causal + w_la * la")
    ap.add_argument("--alpha", type=float, default=0.0, help="yt = alpha * y + (1 - alpha) * L (constant)")
    ap.add_argument("--alpha-end", type=float, default=None,
                    help="teacher annealing (2026-11-11): alpha ramps linearly per optimizer step from --alpha to this "
                         "value over the whole run (e.g. --alpha 0 --alpha-end 1: teacher early, true targets late)")
    ap.add_argument("--prev-aux", type=float, default=0.0,
                    help="2026-11-12 previous-level aux head loss weight (labels from the TRUE targets, trainloop.prev_level_labels); 0 = off")
    ap.add_argument("--gta-tau", type=float, default=None,
                    help="2026-11-12 GATED TRUTH ANNEALING: per-hold truth gate width (target units); None = off. "
                         "yt = (1 - lam*g)*L + lam*g*y, g = exp(-d^2/2tau^2), d = |true hold level - hold mean of L|")
    ap.add_argument("--gta-lam", type=float, default=0.7, help="GTA: final truth share lam")
    ap.add_argument("--gta-start", type=float, default=0.4, help="GTA: lam = 0 until this fraction of the steps")
    ap.add_argument("--gta-end", type=float, default=0.85, help="GTA: lam reaches --gta-lam at this fraction")
    ap.add_argument("--gta-cc", type=float, default=0.3, help="GTA: change-consistency loss weight (x lam/lam_max)")
    ap.add_argument("--wsd-decay", type=float, default=0.15, help="--sched wsd: fraction of steps in the final decay")
    ap.add_argument("--hl-bins", type=int, default=0,
                    help="2026-11-12 HL-Gauss output: head_direct predicts a distribution over this many bins on "
                         "[--hl-vmin, --hl-vmax]; output = its mean; level loss = cross-entropy of the HL-Gauss target. 0 = off")
    ap.add_argument("--hl-vmin", type=float, default=-2.25)
    ap.add_argument("--hl-vmax", type=float, default=2.25)
    ap.add_argument("--hl-sigma", type=float, default=0.75, help="HL-Gauss target std in bin widths")
    ap.add_argument("--hl-weight", type=float, default=1.0, help="weight of the HL-Gauss cross-entropy (replaces the MSE)")
    ap.add_argument("--route-truth", default="0",
                    help="2026-11-12 GRADIENT-ROUTED MIXED LOSS: loss = (1-a)*soft_loss + a*truth_loss, the truth term "
                         "computed on the output head over the backbone features; 0 = off (e.g. 0.75); per target "
                         "'a_t0,a_t1' (e.g. '0.75,0': truth on t0 only, t1 pure soft labels)")
    ap.add_argument("--route-gate-tau", type=float, default=None,
                    help="routed truth: weight the truth term per target by the per-hold gate (tau in target units, e.g. 0.4)")
    ap.add_argument("--route-gamma", type=float, default=0.0,
                    help="share of the truth gradient that reaches the backbone (0 = stop-gradient)")
    ap.add_argument("--no-label-scan", action="store_true",
                    help="skip the up-front finite scan of every training label (the per-batch guard still applies)")
    # optimisation (defaults = trainy)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--crop-max", type=int, default=0,
                    help="random-crop augmentation (2026-11-10): each batch starts at a random row offset in [0, crop_max]")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--interleave", type=int, default=1,
                    help="2026-11-13 interleaved TBPTT: round-robin the chunks of K batches (1 = the old loop)")
    ap.add_argument("--stop-after", type=int, default=0,
                    help="stop after this epoch (the lr schedule stays sized for --epochs)")
    ap.add_argument("--chunk-len", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant", "wsd"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--nondeterministic", action="store_true")
    # io
    ap.add_argument("--base-cache", default="auto")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--resume", default=None, help="train_distill checkpoint to resume (continues in a NEW run dir)")
    # dry run
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    a = ap.parse_args(argv)
    if not 0.0 <= a.alpha <= 1.0:
        ap.error("--alpha must be in [0, 1]")
    if a.gta_tau is not None:
        if a.gta_tau <= 0 or not 0.0 <= a.gta_start < a.gta_end <= 1.0 or not 0.0 < a.gta_lam <= 1.0:
            raise SystemExit("GTA needs --gta-tau > 0, 0 <= --gta-start < --gta-end <= 1, 0 < --gta-lam <= 1")
        if a.alpha != 0.0 or a.alpha_end is not None:
            raise SystemExit("GTA replaces --alpha / --alpha-end: keep --alpha 0 and no --alpha-end")
        if a.swap_frac > 0:
            raise SystemExit("GTA needs the TRUE targets: not with --swap-frac (swapped sequences have no true target)")
    _rt = [float(v) for v in str(a.route_truth).split(",")]
    a.route_truth = (_rt[0], _rt[0]) if len(_rt) == 1 else (_rt[0], _rt[1])
    if max(a.route_truth) > 0:
        if not all(0.0 <= v < 1.0 for v in a.route_truth) or not 0.0 <= a.route_gamma <= 1.0:
            raise SystemExit("--route-truth values must be in [0, 1) and --route-gamma in [0, 1]")
        if a.alpha != 0.0 or a.alpha_end is not None or a.swap_frac > 0 or a.gta_tau is not None:
            raise SystemExit("--route-truth: keep --alpha 0, no --alpha-end / --swap-frac / GTA")
    if a.alpha_end is not None and not 0.0 <= a.alpha_end <= 1.0:
        ap.error("--alpha-end must be in [0, 1]")
    if not 0.0 <= a.w_la <= 1.0:
        ap.error("--w-la must be in [0, 1]")
    return a


def main(argv=None):
    a = parse(argv)
    lc = dict(LOSS_PRESETS[a.loss])
    for k, v in (("w_floor", a.w_floor), ("lambda_corr", a.lambda_corr), ("lambda_jump", a.lambda_jump),
                 ("lambda_delta", a.lambda_delta), ("norm", a.norm), ("lambda_rank", a.lambda_rank),
                 ("rank_pairs", a.rank_pairs), ("rank_tau", a.rank_tau), ("lambda_move_seq", a.lambda_move_seq),
                 ("lambda_dir", a.lambda_dir), ("dir_tau", a.dir_tau), ("dir_min_move", a.dir_min_move),
                 ("lambda_level", a.lambda_level or None),
                 ("level_weight", a.level_weight), ("level_floor", a.level_floor)):
        if v is not None:
            lc[k] = v
    if a.target_weights:
        lc["target_weights"] = tuple(float(x) for x in a.target_weights.split(","))
        assert len(lc["target_weights"]) == 2
    if a.latch:
        if a.lambda_level <= 0:
            raise SystemExit("--latch needs the level head: pass --lambda-level > 0 (e.g. 0.1, the LV256 recipe)")
        lc.update(lambda_stair=a.lambda_stair, stair_floor=a.stair_floor, stair_corr=a.stair_corr,
                  lambda_jumpk=a.lambda_jumpk, latch_rate=a.latch_rate, latch_dual_lr=a.latch_dual_lr,
                  latch_ramp=a.latch_ramp)
    lc.update(hl_weight=a.hl_weight, hl_sigma=a.hl_sigma)
    lcfg = NL.LossCfg(**lc)
    if a.ema_alphas is not None and a.input != "multiscale":
        raise SystemExit("--ema-alphas needs --input multiscale")
    alphas = [float(x) for x in a.ema_alphas.split(",")] if a.ema_alphas else None
    # labels first (cheap, no RNG): fail before creating a run dir
    def comps(causal, la, flag):
        out = []
        for p, w, f in ((causal, 1.0 - a.w_la, f"--labels-causal{flag}"), (la, a.w_la, f"--labels-la{flag}")):
            if w != 0.0:
                if not p:
                    raise SystemExit(f"{f} is required (its weight is {w:g} with --w-la {a.w_la:g})")
                out.append((p, w))
        return out

    spec = {"train": comps(a.labels_causal, a.labels_la, "")}
    if a.swap_frac > 0:
        spec["trainswap"] = comps(a.labels_causal_swap, a.labels_la_swap, "-swap")
    if not a.no_include_valid:
        spec["valid"] = comps(a.labels_causal_valid, a.labels_la_valid, "-valid")
    labels = SL.LabelSource(spec)
    schedule, sched_desc = {}, None
    if a.la_schedule:
        if not a.no_include_valid:
            raise SystemExit("--la-schedule supports train-only runs (--no-include-valid)")
        by_path = {}
        sched_desc = []
        for part in a.la_schedule.split(";"):
            eps, _, path = part.strip().partition("=")
            lo, _, hi = eps.partition("-")
            lo, hi = int(lo), int(hi or lo)
            if path not in by_path:
                by_path[path] = SL.LabelSource({"train": comps(a.labels_causal, path, "")})
            for e in range(lo, hi + 1):
                if e in schedule:
                    raise SystemExit(f"--la-schedule lists epoch {e} twice")
                schedule[e] = by_path[path]
            sched_desc.append(dict(epochs=[lo, hi], la=path))
    vtag =a.input + ("" if a.block == "highway" else f"_{a.block}") + ("_noout" if a.no_out_norm else "")
    atag = f"a{a.alpha:g}" + ("" if a.alpha_end is None else f"to{a.alpha_end:g}")
    name = a.name or f"distill_h{a.hidden}x{a.layers}_{vtag}_{atag}_wla{a.w_la:g}_s{a.seed}" + ("_DRY" if a.dry_run else "")
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = NL.SeqReader()
    NL.DROP_COLS = NL.parse_drop_cols(a.drop_cols)
    if NL.DROP_COLS is not None:
        log(f"feature ablation: raw columns {a.drop_cols} zeroed in every sequence read ("
            f"{NL.FEATURE_COLUMNS[NL.DROP_COLS][0] if isinstance(NL.DROP_COLS, slice) else NL.DROP_COLS}..)")
    base_kw = dict(hidden_dim=a.hidden, head_dim=a.head_dim, dropout=a.dropout, n_layers=a.layers,
                   input_variant=a.input, use_in_norm=not a.no_in_norm, ema_alphas=alphas, block=a.block,
                   use_out_norm=not a.no_out_norm)
    if a.hl_bins > 0:
        if a.slow_hidden > 0:
            raise SystemExit("--hl-bins: plain model only (not the two-speed GRU)")
        base_kw.update(hl_bins=a.hl_bins, hl_vmin=a.hl_vmin, hl_vmax=a.hl_vmax)
    if a.slow_hidden > 0:                                 # 'Hold & Strike' event-driven two-speed GRU
        model = NL.TwoSpeedGRU(slow_hidden=a.slow_hidden, slow_layers=a.slow_layers, **base_kw)
        mc = model.macs_per_row()
        log(f"two-speed GRU: fast {a.layers}x{a.hidden} every row, slow {a.slow_layers}x{a.slow_hidden} on marker rows; "
            f"MACs/row fast {mc['fast']/1e6:.2f}M + slow {mc['slow']/1e6:.2f}M x 0.168 + heads -> {mc['per_row']/1e6:.2f}M")
    elif a.siam_layers > 0:                               # Siamese-instrument GRU (dense-equivalent: siam_to_dense.py)
        model = NL.SiameseGRU(siam_layers=a.siam_layers, **base_kw)
        log(f"SIAMESE GRU: shared input projection + {a.siam_layers} weight-tied tower block(s) of {a.hidden // 2} per "
            f"instrument, then {a.layers - a.siam_layers} dense fusion block(s) of {a.hidden}")
    else:
        model = NL.ResConnectomeAuxiliaryGRU(**base_kw)
    coarse_arch = None
    if a.coarse_joint or a.coarse_mix or a.group_heads or a.adapter_heads:
        import coarse as CO
        if a.lambda_level > 0 or a.latch or a.mtp or (a.coarse_joint + a.coarse_mix + a.group_heads + a.adapter_heads) > 1:
            raise SystemExit("--coarse-joint / --coarse-mix / --group-heads / --adapter-heads: plain model only, pick one")
        if a.adapter_heads:
            model = CO.adapter_from_base(model, adapter_mid=a.adapter_mid)
            model.lambda_class, model.lambda_adapt = a.lambda_class, a.lambda_adapt
            log(f"ADAPTER HEADS: shared head + per-class corrections (mid {a.adapter_mid}, zero-init, L2 {a.lambda_adapt}), "
                f"routed by a tick-class head (lambda {a.lambda_class})")
        elif a.group_heads:
            model = CO.group_from_base(model)
            model.lambda_class = a.lambda_class
            log(f"GROUP HEADS: one regression head per tick class, blended by a tick-class head (lambda {a.lambda_class})")
        else:
            model = CO.mix_from_base(model, joint_mid=a.joint_mid) if a.coarse_mix else CO.from_base(model, joint_mid=a.joint_mid)
        model.lambda_joint = a.lambda_joint
        if a.coarse_mix:
            model.lambda_class = a.lambda_class
            log(f"coarse MIX: all-class model, output = P(coarse) x joint readout + (1 - P(coarse)) x head_direct; "
                f"tick-class head lambda {a.lambda_class}")
        CO.MON["log"] = log
        coarse_arch = model.coarse_arch()
        log(f"coarse joint state head: {CO.NS} (t0, t1) tick-pair states, mid {a.joint_mid}, lambda_joint "
            f"{a.lambda_joint}; output = score-optimal readout")
    mtp_arch = None
    if a.mtp:
        import mtp as MTP
        if a.lambda_level > 0 or a.latch:
            raise SystemExit("--mtp combines only with the plain model")
        offs = [int(v) for v in a.mtp_offsets.split(",") if v.strip()]
        xoffs = [int(v) for v in a.mtp_x_offsets.split(",") if v.strip()]
        wy = np.asarray([float(v) for v in a.mtp_weights.split(",")], np.float64)
        assert len(wy) == len(offs)
        model = MTP.from_base(model, mtp_offsets=offs, mtp_x_offsets=xoffs, mtp_compare=False, mtp_mid=a.mtp_mid)
        model.mtp_lambda_y, model.mtp_lambda_x = a.lambda_mtp, a.lambda_mtp_x
        model.mtp_wy, model.mtp_floor = (wy / wy.sum()).tolist(), lcfg.w_floor
        if xoffs:
            pick = np.random.default_rng(a.seed).choice(reader.n_groups("train"), a.mtp_scale_seqs, replace=False)
            sc = MTP.fit_x_scale(model, reader, pick, kind="train")
            log(f"MTP input-change scale from {sc['n_seqs']} train seqs: valid dims {sc['valid_dims']}, median rms {sc['rms_median']}")
        MTP.MON["log"] = log
        mtp_arch = model.mtp_arch()
        log(f"MTP heads: hard targets at +{offs} rows (weights {model.mtp_wy}, lambda {a.lambda_mtp}, floor "
            f"{lcfg.w_floor}), input changes at +{xoffs} rows (lambda {a.lambda_mtp_x})")
    if a.lambda_level > 0:
        import level as LV
        model = LV.from_base(model, level_mid=a.level_mid)
        log(f"level head added (mid {a.level_mid}, lambda {a.lambda_level})")
    if a.latch:
        import latch as LT
        model = LT.latch_from_level(model, latch_mid=a.latch_mid, band=a.latch_band, gamma=a.latch_gamma,
                                    w_floor=a.latch_floor, tau=a.latch_tau)
        model.detach_backbone = a.latch_detach
        LT.install_eval_hook()
        log(f"Lattice Latch: {model.latch_config()} | loss stair {a.lambda_stair} (floor {a.stair_floor}, corr "
            f"{a.stair_corr}) jump-kernel {a.lambda_jumpk} revision-rate target {a.latch_rate} ramp {a.latch_ramp}")
    stats_info = None
    if a.input == "raw_std":
        mu, sd, gs = compute_input_stats(reader, 4 if a.dry_run else a.std_seqs, a.seed)
        with torch.no_grad():
            model.x_mean.copy_(torch.from_numpy(mu))
            model.x_std.copy_(torch.from_numpy(sd))
        stats_info = dict(groups=gs, mean_abs_mu=float(np.abs(mu).mean()), sd_range=[float(sd.min()), float(sd.max())])
        log(f"raw_std input stats from {len(gs)} train seqs: |mu| {stats_info['mean_abs_mu']:.3f} sd {stats_info['sd_range']}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"run dir {run.path} device {device} params {n_params:,} arch {model.arch()} loss {asdict(lcfg)}")

    H = NL.heldout_groups()
    items = [("train", g) for g in range(reader.n_groups("train"))]
    if not a.no_include_valid:
        items += [("valid", g) for g in range(NL.N_VALID) if g not in set(H)]
    if a.swap_frac > 0:
        n_tr = reader.n_groups("train")
        pick = sorted(random.Random(a.swap_seed).sample(range(n_tr), int(round(min(a.swap_frac, 1.0) * n_tr))))
        items += [("trainswap", g) for g in pick]
        log(f"instrument swap: {len(pick)} swapped train sequences added (frac {a.swap_frac:g}, seed {a.swap_seed})")
    eval_groups = list(H)
    if a.only_class is not None:
        import coarse as CO
        tcls, vcls = CO.train_classes(), NL.valid_classes()
        items = [(k, g) for k, g in items if (tcls[g] if k == "train" else vcls[g]) == a.only_class]
        eval_groups = [g for g in eval_groups if vcls[g] == a.only_class]
        log(f"class {a.only_class} only: {len(items)} training items, {len(eval_groups)} evaluation sequences")
    if a.max_train_seqs:
        rng = random.Random(a.seed)
        items = rng.sample(items, a.max_train_seqs)
    if a.dry_run:      # as train_member.py: one train + one valid sequence
        tr = [it for it in items if it[0] == "train"][: max(1, a.dry_train_seqs - 1)]
        va = [it for it in items if it[0] == "valid"][:1]
        sw = [it for it in items if it[0] == "trainswap"][:1]
        items = tr + va + sw
        eval_groups = eval_groups[: a.dry_eval_seqs]
    run.save_json("split.json", dict(n_train_items=len(items), n_train=sum(k == "train" for k, _ in items),
                                     n_valid_in_train=sum(k == "valid" for k, _ in items), eval_groups=eval_groups,
                                     items=items if len(items) < 50 else None))
    lcheck = SL.check_training_labels(labels, items, eval_groups, strict_valid=True, strict_train=False,
                                      scan=not a.no_label_scan, log=log)
    for ls in {id(v): v for v in schedule.values()}.values():
        lcheck = dict(lcheck, schedule=lcheck.get("schedule", []) + [
            SL.check_training_labels(ls, items, eval_groups, strict_valid=True, strict_train=False,
                                     scan=not a.no_label_scan, log=log)])
    run.save_json("labels_check.json", lcheck)
    base_cache = None
    if a.base_cache == "auto":
        base_cache = NL.find_base_cache("ckbest")
    elif a.base_cache != "none":
        base_cache = Path(a.base_cache)
    cfg = TL.TrainCfg(epochs=1 if a.dry_run else a.epochs, batch=min(a.batch, len(items)) if a.dry_run else a.batch,
                      chunk=a.chunk_len, lr=a.lr, wd=a.wd, warmup_frac=a.warmup_frac, lr_floor=a.lr_floor,
                      sched=(f"wsd{a.wsd_decay:g}" if a.sched == "wsd" else a.sched), clip=a.clip, ema_decay=a.ema_decay, amp=not a.no_amp, seed=a.seed,
                      u=a.valid_scored_u, prefetch=a.prefetch, ram_cache_gb=a.ram_cache_gb, eval_batch=a.eval_batch,
                      export=not a.no_export, export_fp16_pkg=a.fp16_pkg, deterministic=not a.nondeterministic,
                      max_batches=1 if a.dry_run else 0, dry_run=a.dry_run, crop_max=a.crop_max,
                      interleave=a.interleave, stop_after=a.stop_after)
    own_valid = sorted(int(g) for k, g in items if k == "valid")
    lprov = SL.provenance_union(SL.union_provenance(labels, items),
                                *[SL.union_provenance(ls, items) for ls in schedule.values()])
    # the --resume checkpoint's weights (and their whole chain) are part of this run's weights
    rprov, parents = SL.weights_parents([a.resume])
    tov = SL.provenance_union(own_valid, lprov, rprov)
    eval_leak = sorted(set(rprov or []) & set(eval_groups))
    if a.resume:
        log(f"--resume {a.resume}: its weights trained on "
            f"{'UNKNOWN valid sequences' if rprov is None else f'{len(rprov)} valid seqs'} -> recorded "
            f"trained_on_valid {'unknown' if tov is None else len(tov)}")
        if eval_leak:
            log(f"WARNING: the --resume weights trained on {len(eval_leak)} evaluation sequence(s) "
                f"(e.g. {eval_leak[:3]}): eval is in-sample")
    soft = dict(alpha=a.alpha, alpha_end=a.alpha_end, w_la=a.w_la, labels=labels.describe(), la_schedule=sched_desc,
                label_md5=None if len(items) > 50 else {str(lf.path): lf.md5() for v in labels.parts.values() for lf, _ in v})
    run.save_json("config.json", dict(argv=sys.argv if argv is None else argv, args=vars(a), train_cfg=asdict(cfg),
                                      loss_cfg=asdict(lcfg), arch=model.arch(), input_stats=stats_info, repo=NL.REPO,
                                      base_cache=base_cache, soft_labels=soft,
                                      valid_provenance=dict(trained_on_valid=tov, parents=parents,
                                                            how="valid items + the label producers' training sets "
                                                                "+ the --resume checkpoint's chain")))
    resume_ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    extra = dict(script="train_distill.py", input_stats=stats_info,
                 soft_labels=dict(alpha=a.alpha, w_la=a.w_la) if a.alpha_end is None else
                 dict(alpha=a.alpha, alpha_end=a.alpha_end, w_la=a.w_la),
                 gta=(dict(tau=a.gta_tau, lam=a.gta_lam, start=a.gta_start, end=a.gta_end, cc=a.gta_cc, sched=a.sched,
                           wsd_decay=a.wsd_decay) if a.gta_tau is not None else None),
                 eval_flags=dict(eval_set="H", eval_in_sample=bool(eval_leak)))
    if mtp_arch is not None:
        extra["mtp"] = mtp_arch
    if coarse_arch is not None:
        extra["coarse"] = coarse_arch
    NL.set_rnn_regularisation(model, wdrop=a.wdrop, locked=a.locked_drop, in_drop=a.in_drop, log=log)
    history, exp, dig = SL.fit_soft(run, model, device, reader, items, eval_groups, lcfg, cfg, None, load_opt=False,
                                    base_cache=base_cache, ckpt_extra=extra, labels=labels, alpha=a.alpha,
                                    resume_ck=resume_ck, label_schedule=schedule or None, alpha_end=a.alpha_end,
                                    gta=(dict(tau=a.gta_tau, lam=a.gta_lam, start=a.gta_start, end=a.gta_end, cc=a.gta_cc)
                                         if a.gta_tau is not None else None),
                                    route=(dict(a=a.route_truth, gamma=a.route_gamma, tau=a.route_gate_tau)
                                           if max(a.route_truth) > 0 else None),
                                    prev_aux=a.prev_aux)
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path))
    log("done")
    labels.close()
    for ls in {id(v): v for v in schedule.values()}.values():
        ls.close()
    return run


if __name__ == "__main__":
    main()
