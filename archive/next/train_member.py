"""From-scratch training of (diverse) ensemble members with the safe-artifact framework.

Defaults reproduce the 0.65662 recipe = src/trainy.py run with --epochs 5 (recipe report section 3):
  data      : all 10,607 train sequences + the 1,617 valid sequences outside H, uniform weight on steps >= 99
              (trainy.py:811-821, 897-899); H (256) is the per-epoch evaluation set (trainy.py:381-382, 989-997)
  features  : [x, dx, x - ema_0.1]                                        (trainy.py:58-76)
  model     : 336 -> LN -> Linear 128 -> 2 highway GRU blocks -> LN -> heads (trainy.py:83-206)
  loss      : level (|y|+0.10)-weighted MSE + 0.05 jump BCE (pos_weight 3.5) + 0.05 delta Huber + 0.15 (1-wPearson)
              per 1000-step chunk                                         (trainy.py:255-347, defaults 783-789)
  optimiser : AdamW lr 4e-4, wd 1e-2 on all params, betas (0.9, 0.98), clip 1.0, AMP fp16 (trainy.py:840-846, 961-969)
  schedule  : 5% linear warm-up, cosine to a 3% floor over epochs*batches*20 steps (trainy.py:848-857)
  batching  : 16 full 20k sequences per batch, TBPTT chunks of 1000, hidden carried & detached (trainy.py:910-976)
  EMA       : decay 0.999 with (1+t)/(10+t) warm-up; EMA weights are evaluated and exported (trainy.py:394-416, 990-991)
Known, deliberate differences: torch/numpy seeded (trainy had no torch seed); per-epoch shuffle uses
Random(seed*1000+epoch) on the original order (trainy reshuffles in place with Random(42+epoch)); EMA features use
a blocked parallel scan (|diff| <= 1.5e-6 vs the recurrence; trainy's own loop differs from solution.py by 2.4e-6);
no alpha/beta/jump-filter grid on H (it gained +2.4e-5 for epoch5 and overfits H) -> exported with alpha=1, beta=0.

Diversity options: --hidden 128/192/256, --layers, --input stream|raw_std|multiscale (raw_std, jy447: (x-mean)/std
of 64 train sequences, clamp +-8; multiscale: [x, dx, x-ema(a) for a in --ema-alphas], default 0.1,0.01,0.002),
--block highway|plain (plain: GRU stack without per-block LayerNorm / highway gate), --no-in-norm, --no-out-norm,
--loss trainy|wmse|wmse_pearson, --valid-scored-u (scored-row weighting on valid sequences),
--no-include-valid (train-only base, e.g. for a clean full-valid K-fold fine-tune gate), --seed.
Every variant is exported/packaged automatically (export/candidate_c2 = engine2 C package; the legacy
export/candidate_c is also written for stream/highway models). The checkpoint carries 'arch'.

Examples:
  python train_member.py --dry-run                                  # forward-only check, no training
  python train_member.py --name repro128 --epochs 5                 # ~ the 0.65662 recipe
  python train_member.py --name h256raw --hidden 256 --input raw_std --no-in-norm --loss wmse_pearson --seed 7
  python train_member.py --name ms128 --input multiscale --ema-alphas 0.1,0.01,0.002 --seed 11
  python train_member.py --name rawplain128 --input raw_std --block plain --seed 12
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

LOSS_PRESETS = {
    "trainy": dict(w_floor=0.10, lambda_jump=0.05, lambda_delta=0.05, lambda_corr=0.15, norm="chunk"),
    "wmse": dict(w_floor=0.10, lambda_jump=0.0, lambda_delta=0.0, lambda_corr=0.0, norm="chunk"),
    "wmse_pearson": dict(w_floor=0.10, lambda_jump=0.0, lambda_delta=0.0, lambda_corr=0.15, norm="chunk"),
    # 2026-11-10 metric-exact presets (= what ft_valid already uses by default): weights |clip(y)| with no floor,
    # one denominator per batch instead of per 1000-row chunk, no aux heads; 'metric' keeps the 0.15 Pearson term,
    # 'metric_mse' is the pure weighted MSE (its minimiser is the weighted-Pearson-optimal predictor up to an affine map).
    "metric": dict(w_floor=0.0, lambda_jump=0.0, lambda_delta=0.0, lambda_corr=0.15, norm="batch"),
    "metric_mse": dict(w_floor=0.0, lambda_jump=0.0, lambda_delta=0.0, lambda_corr=0.0, norm="batch"),
}


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    # architecture
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--input", default="stream", choices=list(NL.INPUT_VARIANTS))
    ap.add_argument("--ema-alphas", default=None,
                    help="multiscale: comma-separated EMA rates (default %s)" % ",".join(str(a) for a in NL.MS_DEFAULT_ALPHAS))
    ap.add_argument("--block", default="highway", choices=list(NL.BLOCK_TYPES),
                    help="highway (trainy) | plain (GRU stack, no per-block LayerNorm / gate)")
    ap.add_argument("--no-in-norm", action="store_true", help="drop the input LayerNorm (jy447 used none)")
    ap.add_argument("--no-out-norm", action="store_true", help="drop the final LayerNorm (with --block plain: no norms)")
    ap.add_argument("--std-seqs", type=int, default=64, help="raw_std: train sequences used for mean/std")
    ap.add_argument("--dropout", type=float, default=0.10)
    # data
    ap.add_argument("--no-include-valid", action="store_true", help="train on train.parquet only")
    ap.add_argument("--valid-scored-u", type=float, default=None,
                    help="weight rows of valid sequences by 1[scored] + u*1[unscored] (default: uniform as trainy)")
    ap.add_argument("--max-train-seqs", type=int, default=0, help="smoke runs only")
    # loss
    ap.add_argument("--loss", default="trainy", choices=sorted(LOSS_PRESETS))
    ap.add_argument("--w-floor", type=float, default=None, help="eps in w=|y|+eps (preset: 0.10)")
    ap.add_argument("--lambda-corr", type=float, default=None)
    ap.add_argument("--lambda-jump", type=float, default=None)
    ap.add_argument("--lambda-delta", type=float, default=None)
    ap.add_argument("--norm", default=None, choices=["chunk", "batch"])
    # optimisation (defaults = trainy)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk-len", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--sched", default="cosine", choices=["cosine", "constant"])
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--nondeterministic", action="store_true")
    # io
    ap.add_argument("--base-cache", default="auto", help="auto (ckbest cache, compared on H) | none | path")
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--resume", default=None, help="toolkit checkpoint to resume (continues in a NEW run dir)")
    # dry run
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    return ap.parse_args()


def compute_input_stats(reader: NL.SeqReader, n: int, seed: int):
    gs = sorted(random.Random(seed).sample(range(reader.n_groups("train")), n))
    s1 = np.zeros(112)
    s2 = np.zeros(112)
    cnt = 0
    for g in gs:
        X, _, _ = reader.read("train", g, targets=False)
        X = X.astype(np.float64)
        s1 += X.sum(0)
        s2 += (X * X).sum(0)
        cnt += X.shape[0]
    mu = s1 / cnt
    sd = np.sqrt(np.maximum(s2 / cnt - mu * mu, 1e-12))
    return mu.astype(np.float32), np.maximum(sd, 1e-3).astype(np.float32), gs


def main():
    a = parse()
    lc = dict(LOSS_PRESETS[a.loss])
    for k, v in (("w_floor", a.w_floor), ("lambda_corr", a.lambda_corr), ("lambda_jump", a.lambda_jump),
                 ("lambda_delta", a.lambda_delta), ("norm", a.norm)):
        if v is not None:
            lc[k] = v
    lcfg = NL.LossCfg(**lc)
    if a.ema_alphas is not None and a.input != "multiscale":
        raise SystemExit("--ema-alphas needs --input multiscale")
    alphas = [float(x) for x in a.ema_alphas.split(",")] if a.ema_alphas else None
    vtag = a.input + ("" if a.block == "highway" else f"_{a.block}") + ("_noout" if a.no_out_norm else "")
    name = a.name or f"member_h{a.hidden}x{a.layers}_{vtag}_{a.loss}_s{a.seed}" + ("_DRY" if a.dry_run else "")
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reader = NL.SeqReader()
    model = NL.ResConnectomeAuxiliaryGRU(hidden_dim=a.hidden, head_dim=a.head_dim, dropout=a.dropout,
                                         n_layers=a.layers, input_variant=a.input, use_in_norm=not a.no_in_norm,
                                         ema_alphas=alphas, block=a.block, use_out_norm=not a.no_out_norm)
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
    if a.max_train_seqs:
        rng = random.Random(a.seed)
        items = rng.sample(items, a.max_train_seqs)
    eval_groups = list(H)
    if a.dry_run:      # one train + one valid sequence (exercises both readers and the scored weighting)
        tr = [it for it in items if it[0] == "train"][: max(1, a.dry_train_seqs - 1)]
        va = [it for it in items if it[0] == "valid"][:1]
        items = tr + va
        eval_groups = eval_groups[: a.dry_eval_seqs]
    run.save_json("split.json", dict(n_train_items=len(items), n_train=sum(k == "train" for k, _ in items),
                                     n_valid_in_train=sum(k == "valid" for k, _ in items), eval_groups=eval_groups,
                                     items=items if len(items) < 50 else None))
    base_cache = None
    if a.base_cache == "auto":
        base_cache = NL.find_base_cache("ckbest")
    elif a.base_cache != "none":
        base_cache = Path(a.base_cache)
    cfg = TL.TrainCfg(epochs=1 if a.dry_run else a.epochs, batch=min(a.batch, len(items)) if a.dry_run else a.batch,
                      chunk=a.chunk_len, lr=a.lr, wd=a.wd, warmup_frac=a.warmup_frac, lr_floor=a.lr_floor,
                      sched=a.sched, clip=a.clip, ema_decay=a.ema_decay, amp=not a.no_amp, seed=a.seed,
                      u=a.valid_scored_u, prefetch=a.prefetch, ram_cache_gb=a.ram_cache_gb, eval_batch=a.eval_batch,
                      export=not a.no_export, export_fp16_pkg=a.fp16_pkg, deterministic=not a.nondeterministic,
                      max_batches=1 if a.dry_run else 0, dry_run=a.dry_run)
    run.save_json("config.json", dict(argv=sys.argv, args=vars(a), train_cfg=asdict(cfg), loss_cfg=asdict(lcfg),
                                      arch=model.arch(), input_stats=stats_info, repo=NL.REPO, base_cache=base_cache))
    resume_ck = torch.load(a.resume, map_location="cpu", weights_only=False) if a.resume else None
    extra = dict(script="train_member.py", input_stats=stats_info,
                 eval_flags=dict(eval_set="H", eval_in_sample=False))
    history, exp, dig = TL.fit(run, model, device, reader, items, eval_groups, lcfg, cfg, None, load_opt=False,
                               base_cache=base_cache, ckpt_extra=extra, resume_ck=resume_ck)
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path))
    log("done")


if __name__ == "__main__":
    main()
