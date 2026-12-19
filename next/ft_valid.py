"""Fine-tune a trained highway-ResGRU on VALID sequences only, with metric-matched row weights.

Row weight (steps >= 99):  w = (|clip(y,+-2)| + w_floor) * (1[scored] + u * 1[unscored])     (default floor 0, u 0.1)
Loss = weighted MSE (w) + lambda_corr * (1 - weighted Pearson, w=|y|*mult)  [+ trainy jump/delta aux with --aux]

Held-out protocol (choose one):
  --folds K --fold i  : K-fold cross-fitting over all 1,873 valid sequences, stratified by (tick class, in-H);
                        the fold-i sequences are never trained on; their predictions are saved as OOF
                        (run K jobs -> gate.py gives a full-valid OOF gate).
  --fold H            : hold out H (the 256 trainy held-out sequences), train on the other 1,617 (R).
  --final             : train on all 1,873 (the eval on H is then in-sample and flagged as such).

Safety: writes only to a new run dir runs/<name>_<timestamp>/; never touches artifacts_* / submission_* paths.
Examples:
  python ft_valid.py --init ckbest --fold H --dry-run          # forward-only check, no training
  python ft_valid.py --init ckbest --folds 5 --fold 0 --epochs 6 --lr 2e-4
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

ALIASES = {
    "ckbest": NL.REPO / "artifacts_resgru_auxiliary" / "checkpoint_best.pt",
    "cklatest": NL.REPO / "artifacts_resgru_auxiliary" / "checkpoint_latest.pt",
    "epoch5": NL.REPO / "artifacts_resgru_auxiliary" / "resgru_auxiliary_epoch5.pt",
}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", required=True, help="ckbest | epoch5 | cklatest | path to .pt")
    ap.add_argument("--init-weights", default="auto", choices=["auto", "ema", "raw"],
                    help="start from the EMA shadow (auto: if present) or the stored raw weights")
    ap.add_argument("--optimizer-state", default="load", choices=["load", "fresh"],
                    help="load AdamW moments from the init checkpoint when it has them (full FT only)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--fold", type=str, help="fold index (with --folds) or 'H'")
    g.add_argument("--final", action="store_true", help="train on all 1,873 valid sequences")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=2026)
    ap.add_argument("--fold-file", default=None,
                    help="precomputed fold JSON (keys K, seed, fold), e.g. review_ftprep/folds_K5_chain2026.json: "
                         "chain-grouped folds that keep temporally contiguous valid sequences in the same fold")
    # loss
    ap.add_argument("--u", type=float, default=0.1, help="weight of unscored rows (scored rows weigh 1)")
    ap.add_argument("--w-floor", type=float, default=0.0, help="added to |y| in the level weight (trainy used 0.10)")
    ap.add_argument("--class-weights", default=None,
                    help="per tick-class row-weight multipliers 'fine,u241,u469,coarse' (e.g. 0.5,1,1,1.5); "
                         "2026-11-09: the LB rewards the non-fine classes")
    ap.add_argument("--lambda-corr", type=float, default=0.15)
    ap.add_argument("--lambda-rank", type=float, default=0.0, help="pairwise ordering loss (NL.rank_loss); 0 = off")
    ap.add_argument("--rank-pairs", type=int, default=8192)
    ap.add_argument("--rank-tau", type=float, default=0.5)
    ap.add_argument("--lambda-move-seq", type=float, default=0.0,
                    help="per-sequence |m|-weighted Pearson loss on Move = (t0 - t1)/2; 0 = off")
    ap.add_argument("--lambda-dir", type=float, default=0.0,
                    help="scale-free big-move directional sign-margin loss on Move = (t0 - t1)/2; 0 = off")
    ap.add_argument("--dir-tau", type=float, default=0.35)
    ap.add_argument("--dir-min-move", type=float, default=1.20)
    ap.add_argument("--l2-sp", type=float, default=0.0,
                    help="L2-SP pretrain anchor penalty on backbone parameters (0.5 * l2_sp * ||theta - theta_init||^2)")
    ap.add_argument("--lambda-level", type=float, default=0.0,
                    help="level head (level.py): + lambda * cross-entropy of the true tick level; > 0 adds the head "
                         "and starts the optimizer fresh")
    ap.add_argument("--level-mid", type=int, default=128)
    ap.add_argument("--level-weight", default="uniform", choices=["uniform", "absy", "sqrty"])
    ap.add_argument("--proj", default="none", choices=["none", "hlgauss", "coral", "tea"],
                    help="projection bake-off head (level.AuxGRU) trained with --lambda-level instead of the softmax head")
    ap.add_argument("--level-proto", type=int, default=0,
                    help="> 0: hyperspherical-prototype level head of this dimension (level.ProtoGRU) instead of the softmax head")
    ap.add_argument("--level-floor", type=float, default=0.1)
    ap.add_argument("--lambda-seq", type=float, default=0.0,
                    help="level SEQUENCE model (level.py LevelSeqGRU): + lambda * causal filter NLL with learned "
                         "per-class level transitions; needs an init with the level head")
    lt = ap.add_argument_group("Lattice Latch (latch.py): the model's own staircase output, trained end to end")
    lt.add_argument("--latch", action="store_true",
                    help="LatchGRU: needs the softmax level head (init with it, or --lambda-level > 0 adds it)")
    lt.add_argument("--lambda-stair", type=float, default=1.0)
    lt.add_argument("--stair-floor", type=float, default=0.1)
    lt.add_argument("--stair-corr", type=float, default=0.15)
    lt.add_argument("--lambda-jumpk", type=float, default=0.1)
    lt.add_argument("--latch-rate", type=float, default=0.02, help="target revisions per row without a change marker")
    lt.add_argument("--latch-dual-lr", type=float, default=1.0)
    lt.add_argument("--latch-ramp", type=int, default=0, help="optimizer steps over which staircase/revision terms ramp in")
    lt.add_argument("--latch-gamma", type=float, default=None, help="decision weights |v|^gamma + floor (default 1, or the init's)")
    lt.add_argument("--latch-floor", type=float, default=None, help="(default 0.1, or the init's)")
    lt.add_argument("--latch-tau", type=float, default=None, help="gate temperature (default 0.5, or the init's)")
    lt.add_argument("--latch-band", type=int, default=4, help="jump kernel half-width in ticks (new latch heads only)")
    lt.add_argument("--latch-mid", type=int, default=64, help="hidden width of the jump / gate heads (new heads only)")
    lt.add_argument("--latch-detach", action="store_true",
                    help="staircase gradients stop at the GRU: the backbone trains as without the latch")
    lt.add_argument("--latch-conf-tau", type=float, default=None,
                    help="confidence-gated big commits: enter threshold on the level head's top probability (eval)")
    lt.add_argument("--latch-conf-keep", type=float, default=None, help="hold a big level while its probability >= keep")
    lt.add_argument("--latch-conf-big", type=float, default=1.0, help="big level: |value| >= this")
    lt.add_argument("--latch-conf-soft", type=float, default=0.05, help="soft-gate width (training)")
    lt.add_argument("--latch-conf-train", action="store_true", help="also apply the gate in training (soft gate in the loss)")
    lt.add_argument("--latch-conf-learn", action="store_true",
                    help="learn one gate threshold per tick class (conf_tau_logit, init 0.2) in training; implies the gate "
                         "in training and at evaluation")
    lt.add_argument("--latch-conf-keep-frac", type=float, default=None, help="keep threshold = this * tau (e.g. 0.5)")
    lt.add_argument("--latch-conf-grad-head", action="store_true",
                    help="let the gate's gradient reach the level head's probabilities (default: detached)")
    lt.add_argument("--latch-hit", type=float, default=0.0,
                    help="+ this * share of big target rows (|y| >= --latch-hit-big) whose committed level misses")
    lt.add_argument("--latch-hit-big", type=float, default=1.0)
    ap.add_argument("--aux", action="store_true", help="also train trainy's jump (0.05) and delta (0.05) heads")
    ap.add_argument("--lambda-jump", type=float, default=0.05)
    ap.add_argument("--lambda-delta", type=float, default=0.05)
    ap.add_argument("--norm", default="batch", choices=["batch", "chunk"])
    cg = ap.add_argument_group("coarse specialist (coarse.py)")
    cg.add_argument("--only-class", type=int, default=None, help="fine-tune and evaluate on this tick class only (3 = coarse)")
    cg.add_argument("--coarse-joint", action="store_true", help="joint (fair-price, spread) state head + score-optimal readout")
    cg.add_argument("--lambda-joint", type=float, default=0.3)
    cg.add_argument("--joint-mid", type=int, default=128)
    cg.add_argument("--coarse-mix", action="store_true", help="ALL-CLASS model + coarse joint head blended by a tick-class head")
    cg.add_argument("--lambda-class", type=float, default=0.1)
    cg.add_argument("--group-heads", action="store_true", help="ALL-CLASS model with one regression head per tick class")
    cg.add_argument("--adapter-heads", action="store_true", help="ALL-CLASS model: shared head + per-class corrections")
    cg.add_argument("--lambda-adapt", type=float, default=0.2)
    cg.add_argument("--adapter-mid", type=int, default=32)
    mt = ap.add_argument_group("MTP (mtp.py): heads that forecast the targets / inputs k rows ahead")
    mt.add_argument("--mtp", action="store_true", help="add the MTP heads (plain model only)")
    mt.add_argument("--mtp-offsets", default="8,32,128", help="target forecast offsets in rows")
    mt.add_argument("--mtp-weights", default="0.5,0.3,0.2", help="relative weights of the target forecasts (normalised)")
    mt.add_argument("--lambda-mtp", type=float, default=0.2, help="weight of the target-forecast loss")
    mt.add_argument("--mtp-x-offsets", default="8,32", help="input-change forecast offsets in rows ('' = none)")
    mt.add_argument("--lambda-mtp-x", type=float, default=0.05, help="weight of the input-change forecast loss")
    mt.add_argument("--mtp-compare", action="store_true",
                    help="Arm B: the output also sees the (detached) forecasts: y = head_direct(h) + head_cmp(...)")
    mt.add_argument("--mtp-mid", type=int, default=64)
    mt.add_argument("--mtp-scale-seqs", type=int, default=24, help="training sequences used for the input-change scale")
    # optimisation
    ap.add_argument("--head-only", action="store_true", help="train head_direct only (backbone frozen, eval mode)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--hl-weight", type=float, default=1.0,
                    help="HL-Gauss models: weight of the HL cross-entropy on the true targets; <= 0 -> squared error on the "
                         "HL output mean (2026-11-12 'HL pretrain + MSE fine-tune')")
    ap.add_argument("--hl-sigma", type=float, default=0.75, help="HL-Gauss target std in bin widths")
    ap.add_argument("--stop-after", type=int, default=0, help="stop after this epoch; the lr schedule keeps --epochs")
    ap.add_argument("--interleave", type=int, default=1,
                    help="2026-11-13 interleaved TBPTT: round-robin the chunks of K batches (1 = the old loop)")
    ap.add_argument("--self-beta", type=float, default=0.0,
                    help="2026-11-12 self-adaptive target (SAT/ELR, regression): after --self-warm epochs on the true "
                         "targets, target = (1-b)*y + b*p_ema with b ramping to this value over --self-ramp epochs; 0 = off")
    ap.add_argument("--self-warm", type=float, default=1.0, help="epochs on the true targets before the self target starts")
    ap.add_argument("--self-ramp", type=float, default=1.0, help="epochs over which b ramps from 0 to --self-beta")
    ap.add_argument("--prev-aux", type=float, default=0.0,
                    help="2026-11-12 previous-level auxiliary head loss weight (trainloop.prev_level_labels); 0 = off")
    ap.add_argument("--crop-max", type=int, default=0,
                    help="random-crop augmentation (2026-11-10): each batch starts at a random row offset in [0, crop_max]")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk-len", type=int, default=1000)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--wdrop", type=float, default=0.0,
                    help="2026-11-13 AWD weight-drop (DropConnect) on each GRU's weight_hh, per chunk (training only)")
    ap.add_argument("--locked-drop", action="store_true",
                    help="block output dropout uses one mask per (sequence, unit) per chunk (variational/locked)")
    ap.add_argument("--in-drop", type=float, default=0.0, help="locked dropout on the projected input (training only)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--nondeterministic", action="store_true", help="allow cudnn.benchmark (faster, not bitwise reproducible)")
    # io
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--base-cache", default="auto", help="auto | none | path to a (1873,20000,2) prediction .npy")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--eval-raw", action="store_true")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--resume", default=None, help="toolkit checkpoint to resume (continues in a NEW run dir)")
    # dry run
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    ap.add_argument("--max-batches", type=int, default=0)
    return ap.parse_args()


def main():
    a = parse()
    init_path = Path(ALIASES.get(a.init, a.init))
    if a.final:
        split = "final"
    elif a.fold.upper() == "H":
        split = "H"
    else:
        split = f"k{a.folds}f{int(a.fold)}"
    name = a.name or f"ft_{a.init if a.init in ALIASES else init_path.stem}_{split}" + ("_head" if a.head_only else "") + ("_DRY" if a.dry_run else "")
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"run dir {run.path}  device {device}")

    import level as LV
    import latch as LT
    is_pt = init_path.suffix == ".pt" and init_path.exists()
    init_has_latch = is_pt and LT.has_latch(init_path)
    init_has_level = is_pt and LV.has_level_head(init_path)
    if a.latch and (a.head_only or a.lambda_seq > 0 or a.proj != "none" or a.level_proto > 0):
        raise SystemExit("--latch does not combine with --head-only / --lambda-seq / --proj / --level-proto")
    import mtp as MTP
    import coarse as CO
    init_has_mtp = is_pt and MTP.has_mtp(init_path)
    init_has_coarse = is_pt and CO.has_coarse(init_path)
    if init_has_coarse:                     # a coarse joint-head checkpoint: keep its head and AdamW moments
        if not (a.coarse_joint or a.coarse_mix or a.group_heads or a.adapter_heads):
            raise SystemExit(f"{init_path} has the coarse joint head: pass --coarse-joint or --coarse-mix")
        model, ck, meta = CO.load_coarse_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
    elif init_has_mtp:                      # an MTP-pretrained checkpoint: keep its heads, input scale and AdamW moments
        if not a.mtp:
            raise SystemExit(f"{init_path} has MTP heads: pass --mtp")
        model, ck, meta = MTP.load_mtp_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
    elif init_has_latch:                    # a latch checkpoint (its level head, latch heads and optimizer moments)
        if not a.latch:
            raise SystemExit(f"{init_path} is a Lattice Latch checkpoint: pass --latch")
        model, ck, meta = LT.load_latch_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
        model.set_latch_cfg(gamma=a.latch_gamma, w_floor=a.latch_floor, tau=a.latch_tau)
    elif init_has_level:                    # pretrained WITH the level head: keep it (and its optimizer moments)
        model, ck, meta = LV.load_level_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
    else:
        model, ck, meta = NL.load_checkpoint(init_path, weights=a.init_weights, dropout=a.dropout)
    log(f"init {meta['path']} md5 {meta['md5']} format {meta['format']} weights {meta['weights_used']} "
        f"epoch {meta['epoch']} stored best_val_wp {meta['best_val_wp']} arch {meta['arch']}")
    if a.lambda_seq > 0:
        if not init_has_level:
            raise SystemExit("--lambda-seq needs an init checkpoint that already has the level head")
        model = LV.from_level(model)
        LV.SEQ_MODEL["model"] = model
        a.optimizer_state = "fresh"          # new transition parameters
        log(f"level sequence model: learned transitions, lambda_seq {a.lambda_seq}; optimizer starts fresh")
    if a.lambda_level > 0 and not init_has_level and a.proj != "none":
        model = LV.aux_from_base(model, a.proj)
        a.optimizer_state = "fresh"
        log(f"projection head {a.proj!r} (lambda {a.lambda_level}); optimizer starts fresh")
    elif a.lambda_level > 0 and not init_has_level and a.level_proto > 0:
        model = LV.proto_from_base(model, proto_d=a.level_proto)
        a.optimizer_state = "fresh"
        log(f"hyperspherical prototype level head (d {a.level_proto}, lambda {a.lambda_level}); optimizer starts fresh")
    elif a.lambda_level > 0 and not init_has_level:
        model = LV.from_base(model, level_mid=a.level_mid)
        a.optimizer_state = "fresh"          # the saved moments do not cover the new head
        log(f"level head added (mid {a.level_mid}, lambda {a.lambda_level}); optimizer starts fresh")
    if a.latch:
        if not init_has_latch:
            if type(model) is not LV.LevelGRU:
                raise SystemExit("--latch needs the softmax level head: an init with it, or --lambda-level > 0")
            model = LT.latch_from_level(model, latch_mid=a.latch_mid, band=a.latch_band,
                                        gamma=1.0 if a.latch_gamma is None else a.latch_gamma,
                                        w_floor=0.1 if a.latch_floor is None else a.latch_floor,
                                        tau=0.5 if a.latch_tau is None else a.latch_tau)
            a.optimizer_state = "fresh"      # new latch heads
        model.detach_backbone = a.latch_detach
        model.conf_tau, model.conf_keep, model.conf_big = a.latch_conf_tau, a.latch_conf_keep, a.latch_conf_big
        model.conf_learn, model.conf_keep_frac = a.latch_conf_learn, a.latch_conf_keep_frac
        model.conf_grad_head = a.latch_conf_grad_head
        model.conf_soft = a.latch_conf_soft
        model.conf_train = bool((a.latch_conf_train or a.latch_conf_learn) and (a.latch_conf_tau is not None or a.latch_conf_learn))
        if a.latch_conf_tau is not None or a.latch_conf_learn:
            tau_txt = ("learned per class, init " + ", ".join(f"{float(t):.3f}" for t in model.conf_taus())
                       if a.latch_conf_learn else str(a.latch_conf_tau))
            log(f"confidence gate: tau {tau_txt} keep {a.latch_conf_keep_frac if a.latch_conf_keep_frac is not None else a.latch_conf_keep}"
                f"{' (x tau)' if a.latch_conf_keep_frac is not None else ''} big {a.latch_conf_big} "
                f"{'in training (soft width ' + str(a.latch_conf_soft) + ', head ' + ('trained' if a.latch_conf_grad_head else 'detached') + ') and ' if model.conf_train else ''}"
                f"at evaluation | hit loss {a.latch_hit} (|y| >= {a.latch_hit_big})")
        if init_has_latch and meta.get("new_params"):        # checkpoint from before conf_tau_logit existed
            ck = dict(ck)
            ck["optimizer_state_dict"] = LT.remap_optimizer_state(ck["optimizer_state_dict"], model, set(ck["model_state_dict"]))
            log(f"init checkpoint lacks {meta['new_params']}: default values, AdamW moments kept for every other parameter")
        LT.install_eval_hook()
        log(f"Lattice Latch: {model.latch_config()} | loss stair {a.lambda_stair} (floor {a.stair_floor}, corr "
            f"{a.stair_corr}) jump-kernel {a.lambda_jumpk} revision-rate target {a.latch_rate} (dual lr "
            f"{a.latch_dual_lr}) ramp {a.latch_ramp} | optimizer {a.optimizer_state}")

    # ---- split
    H = NL.heldout_groups()
    fold_info = dict(split=split)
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
        run.save_json("folds_copy.json", fr)
    assert not (set(eval_groups) & set(train_groups)) or split == "final"
    if a.only_class is not None:
        vc = NL.valid_classes()
        train_groups = [g for g in train_groups if vc[g] == a.only_class]
        eval_groups = [g for g in eval_groups if vc[g] == a.only_class]
        fold_info["only_class"] = a.only_class
        log(f"class {a.only_class} only: train {len(train_groups)}, eval {len(eval_groups)}")
    if a.coarse_joint or a.coarse_mix or a.group_heads or a.adapter_heads:
        if a.latch or a.lambda_level > 0 or a.mtp or a.head_only or (a.coarse_joint + a.coarse_mix + a.group_heads + a.adapter_heads) > 1:
            raise SystemExit("--coarse-joint / --coarse-mix / --group-heads / --adapter-heads: plain model only, pick one")
        if init_has_coarse and (bool(getattr(model, "is_mix", False)) != bool(a.coarse_mix)
                                or bool(getattr(model, "is_group", False)) != bool(a.group_heads)
                                or bool(getattr(model, "is_adapter", False)) != bool(a.adapter_heads)):
            raise SystemExit("init checkpoint and --coarse-joint / --coarse-mix / --group-heads / --adapter-heads disagree")
        if not init_has_coarse:
            model = (CO.adapter_from_base(model, adapter_mid=a.adapter_mid) if a.adapter_heads else
                     CO.group_from_base(model) if a.group_heads else
                     CO.mix_from_base(model, joint_mid=a.joint_mid) if a.coarse_mix
                     else CO.from_base(model, joint_mid=a.joint_mid))
            if ck is not None and "optimizer_state_dict" in ck and a.optimizer_state == "load":
                ck = dict(ck)
                ck["optimizer_state_dict"] = LT.remap_optimizer_state(ck["optimizer_state_dict"], model,
                                                                      set(ck["model_state_dict"]))
        model.lambda_joint = a.lambda_joint
        if a.coarse_mix or a.group_heads or a.adapter_heads:
            model.lambda_class = a.lambda_class
        if a.adapter_heads:
            model.lambda_adapt = a.lambda_adapt
        CO.MON["log"] = log
        log(f"coarse joint state head ({'from the init checkpoint' if init_has_coarse else 'new'}), lambda_joint "
            f"{a.lambda_joint}; output = score-optimal readout")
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

    if a.mtp:
        if a.latch or a.lambda_level > 0 or a.lambda_seq > 0 or a.head_only or init_has_level or a.proj != "none":
            raise SystemExit("--mtp combines only with the plain model (no latch / level / seq / proj / head-only)")
        offs = [int(v) for v in a.mtp_offsets.split(",") if v.strip()]
        xoffs = [int(v) for v in a.mtp_x_offsets.split(",") if v.strip()]
        wy = np.asarray([float(v) for v in a.mtp_weights.split(",")], np.float64)
        assert len(wy) == len(offs), (a.mtp_weights, a.mtp_offsets)
        if init_has_mtp:
            want = dict(mtp_offsets=offs, mtp_x_offsets=xoffs, mtp_compare=a.mtp_compare, mtp_mid=a.mtp_mid)
            if model.mtp_arch() != want:
                raise SystemExit(f"--mtp-* flags {want} differ from the init checkpoint's heads {model.mtp_arch()}")
        else:
            model = MTP.from_base(model, mtp_offsets=offs, mtp_x_offsets=xoffs, mtp_compare=a.mtp_compare,
                                  mtp_mid=a.mtp_mid)
        model.mtp_lambda_y, model.mtp_lambda_x = a.lambda_mtp, a.lambda_mtp_x
        model.mtp_wy, model.mtp_floor = (wy / wy.sum()).tolist(), a.w_floor
        if init_has_mtp:
            log("MTP heads, input-change scale and AdamW moments come from the init checkpoint")
        elif xoffs:
            pick = np.random.default_rng(a.seed).choice(train_groups, min(a.mtp_scale_seqs, len(train_groups)),
                                                        replace=False)
            sc = MTP.fit_x_scale(model, NL.SeqReader(), pick)
            log(f"MTP input-change scale from {sc['n_seqs']} training seqs: valid dims {sc['valid_dims']}, "
                f"median rms {sc['rms_median']}")
        MTP.MON["log"] = log
        if ck is not None and "optimizer_state_dict" in ck and a.optimizer_state == "load":
            ck = dict(ck)
            ck["optimizer_state_dict"] = LT.remap_optimizer_state(ck["optimizer_state_dict"], model,
                                                                  set(ck["model_state_dict"]))
        log(f"MTP heads: targets at +{offs} rows (weights {model.mtp_wy}, lambda {a.lambda_mtp}), input changes at "
            f"+{xoffs} rows (lambda {a.lambda_mtp_x}), compare head {'ON (Arm B)' if a.mtp_compare else 'off (Arm A)'}; "
            + ("AdamW moments from the init checkpoint (all weights)" if init_has_mtp else
               "AdamW moments kept for the base, fresh for the new heads"))

    # ---- base cache for the in-run comparison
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
                      max_batches=1 if a.dry_run else a.max_batches, dry_run=a.dry_run,
                      class_mult=[float(v) for v in a.class_weights.split(",")] if a.class_weights else None,
                      stop_after=a.stop_after, crop_max=a.crop_max, l2_sp=a.l2_sp,
                      self_beta=a.self_beta, self_warm=a.self_warm, self_ramp=a.self_ramp, prev_aux=a.prev_aux,
                      interleave=a.interleave)
    if cfg.class_mult is not None:
        assert len(cfg.class_mult) == 4 and min(cfg.class_mult) > 0, cfg.class_mult
        log(f"class-weighted fine-tune: row weights x {cfg.class_mult} for tick classes [fine, u.241, u.469, coarse]")
    lcfg = NL.LossCfg(w_floor=a.w_floor, lambda_corr=a.lambda_corr, hl_weight=a.hl_weight, hl_sigma=a.hl_sigma,
                      lambda_jump=a.lambda_jump if a.aux else 0.0, lambda_delta=a.lambda_delta if a.aux else 0.0,
                      norm=a.norm, lambda_rank=a.lambda_rank, rank_pairs=a.rank_pairs, rank_tau=a.rank_tau,
                      lambda_move_seq=a.lambda_move_seq, lambda_dir=a.lambda_dir, dir_tau=a.dir_tau,
                      dir_min_move=a.dir_min_move,
                      lambda_level=a.lambda_level, lambda_seq=a.lambda_seq, level_weight=a.level_weight,
                      level_floor=a.level_floor,
                      **(dict(lambda_stair=a.lambda_stair, stair_floor=a.stair_floor, stair_corr=a.stair_corr,
                              lambda_jumpk=a.lambda_jumpk, latch_rate=a.latch_rate, latch_dual_lr=a.latch_dual_lr,
                              latch_ramp=a.latch_ramp, latch_hit=a.latch_hit, latch_hit_big=a.latch_hit_big)
                         if a.latch else {}))
    run.save_json("config.json", dict(argv=sys.argv, args=vars(a), train_cfg=asdict(cfg), loss_cfg=asdict(lcfg),
                                      init_meta=meta, base_cache=base_cache, repo=NL.REPO))
    reader = NL.SeqReader()
    items = [("valid", g) for g in train_groups]
    resume_ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    extra = dict(init_meta=meta, split=fold_info, script="ft_valid.py",
                 eval_flags=dict(eval_in_sample=(split == "final")))
    if a.mtp:
        extra["mtp"] = model.mtp_arch()
    if a.coarse_joint or a.coarse_mix or a.group_heads or a.adapter_heads:
        extra["coarse"] = model.coarse_arch()
    NL.set_rnn_regularisation(model, wdrop=a.wdrop, locked=a.locked_drop, in_drop=a.in_drop, log=log)
    history, exp, dig = TL.fit(run, model, device, reader, items, eval_groups, lcfg, cfg, ck,
                               load_opt=(a.optimizer_state == "load"), base_cache=base_cache,
                               ckpt_extra=extra, resume_ck=resume_ck)
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path))
    log("done")


if __name__ == "__main__":
    main()
