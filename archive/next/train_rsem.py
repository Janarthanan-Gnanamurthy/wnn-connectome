"""Train the regime-switching event model (rsem.py).

  --split train : pretrain on train.parquet (soft labels = (1-w_la) causal + w_la look-ahead, as train_distill.py:
                  the readout's level/Pearson target is alpha*clip(y) + (1-alpha)*clip(L); every head loss and every
                  weight uses the hard y), evaluate on H each epoch.
  --split H     : scored-row fine-tune on R (valid minus H; scored rows 1, unscored u; hard labels), evaluate on H.

Loss per chunk (all weights carry the row multiplier srow):
  L = compute_loss_soft(p)                          |y|-weighted MSE + lambda_corr (1 - weighted Pearson), the toolkit loss
    + lambda_ce  * lattice CE (HL-Gauss target around the hard tick, or with --ce-target teacher around the teacher's
                   soft label (split train only); weights |y|+0.1)
    + lambda_chg * BCE(change | marker row)  + lambda_haz * BCE(next change within 10/50/250 rows)
    + lambda_jmp * CE(jump size in ticks | change row)
    + lambda_ent * mean regime entropy        + lambda_sw * mean regime switch rate
    + lambda_bal * KL(batch regime usage || uniform)   (sharp per row, sticky in time, all regimes used)
Writes only to a new runs/<name>_<timestamp>/ (NL.RunDir). Nothing is exported or submitted.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import lbf                    # noqa: E402
import rsem                   # noqa: E402
import softlabels as SL       # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["H", "train"], required=True)
    ap.add_argument("--init", default=None, help="train_rsem checkpoint (EMA weights) to start from")
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--regimes", type=int, default=6, help="0 = no regime filter")
    ap.add_argument("--head-mid", type=int, default=192)
    ap.add_argument("--epochs", type=int, default=7)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--u", type=float, default=0.1, help="unscored-row weight on valid (split H)")
    ap.add_argument("--w-floor", type=float, default=0.0)
    ap.add_argument("--lambda-corr", type=float, default=0.15)
    ap.add_argument("--lambda-ce", type=float, default=0.1)
    ap.add_argument("--lambda-chg", type=float, default=0.05)
    ap.add_argument("--lambda-haz", type=float, default=0.05)
    ap.add_argument("--lambda-jmp", type=float, default=0.05)
    ap.add_argument("--lambda-ent", type=float, default=0.01)
    ap.add_argument("--lambda-sw", type=float, default=0.01)
    ap.add_argument("--lambda-bal", type=float, default=0.05, help="KL(regime usage in the batch || uniform)")
    ap.add_argument("--sigma", type=float, default=0.75)
    ap.add_argument("--ce-target", choices=["hard", "teacher"], default="hard",
                    help="split train: lattice CE against the hard tick or a Gaussian around the teacher's soft label")
    ap.add_argument("--labels-causal", default=None)
    ap.add_argument("--labels-la", default=None)
    ap.add_argument("--w-la", type=float, default=0.5)
    ap.add_argument("--alpha", type=float, default=0.0, help="split train: weight of the hard label in the target")
    ap.add_argument("--norm", default="batch", choices=["batch", "chunk"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--max-train-seqs", type=int, default=0)
    ap.add_argument("--eval-seqs", type=int, default=0)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--runs-root", default=None)
    return ap.parse_args()


def build_model(a, log):
    if a.init:
        ck = torch.load(a.init, map_location="cpu", weights_only=False)
        model = rsem.RSEM(**ck["arch"])
        model.load_state_dict(ck["ema_state_dict"] if "ema_state_dict" in ck else ck["model_state_dict"])
        log(f"init from {a.init} (arch {ck['arch']})")
        return model
    model = rsem.RSEM(hidden=a.hidden, n_layers=a.layers, regimes=a.regimes, head_mid=a.head_mid)
    log(f"from scratch, arch {model.arch()}")
    return model


@torch.no_grad()
def predict(model, reader, groups, device, chunk=1000, batch=32):
    model.eval()
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    n = len(groups)
    P = np.zeros((n, NL.SEQ_LEN, 2), np.float32)
    Y = np.zeros((n, NL.SEQ_LEN, 2), np.float32)
    M = np.zeros((n, NL.SEQ_LEN), bool)
    stats = dict(kappa=None, alpha_entropy=[], switch=[], p_lat_share=None)
    loader = NL.BatchLoader(reader, [("valid", int(g)) for g in groups], batch, shuffle_seed=None, prefetch=1)
    i0 = 0
    try:
        for b in loader:
            X = b["X"]
            B = X.shape[0]
            Xt = torch.from_numpy(X)
            Et = torch.from_numpy(NL.ema_exact_np(X))
            mk = lbf.marker_from_raw(Xt)
            st = model.zero_state(B, device)
            outs = []
            for s in range(0, NL.SEQ_LEN, chunk):
                fc = lbf.chunk_stream_feats(Xt, Et, s, s + chunk).to(device)
                out, st = model.forward_seq(fc, mk[:, s:s + chunk].to(device), st, s)
                outs.append(out["p"].float().cpu().numpy())
                if out["alpha"] is not None and i0 == 0:
                    al = out["alpha"]
                    stats["alpha_entropy"].append(float((-(al * torch.log(al.clamp_min(1e-12))).sum(-1)).mean()))
                    stats["switch"].append(float((1 - (al[:, 1:] * al[:, :-1]).sum(-1)).mean()))
            P[i0:i0 + B] = np.concatenate(outs, 1)
            Y[i0:i0 + B] = b["Y"]
            M[i0:i0 + B] = b["S"]
            i0 += B
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
    stats["kappa"] = torch.sigmoid(model.heads.kappa).tolist()
    stats["alpha_entropy"] = float(np.mean(stats["alpha_entropy"])) if stats["alpha_entropy"] else None
    stats["switch"] = float(np.mean(stats["switch"])) if stats["switch"] else None
    return P, Y, M, stats


def main():
    a = parse()
    labels = None
    if a.split == "train":
        labels = SL.LabelSource.mixed("train", a.labels_causal, a.labels_la, a.w_la)
    run = NL.RunDir(a.name, a.runs_root)
    log = run.log
    NL.seed_everything(a.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"run dir {run.path} device {device} argv {sys.argv}")
    model = build_model(a, log).to(device)
    H = NL.heldout_groups()
    eval_groups = list(H)[: a.eval_seqs] if a.eval_seqs else list(H)
    reader = NL.SeqReader()
    if a.split == "H":
        items = [("valid", g) for g in range(NL.N_VALID) if g not in set(H)]
    else:
        items = [("train", g) for g in range(reader.n_groups("train"))]
    if a.max_train_seqs:
        items = items[: a.max_train_seqs]
    vcls = NL.valid_classes()
    run.save_json("config.json", dict(argv=sys.argv, args=vars(a), n_items=len(items), eval_groups=eval_groups,
                                      arch=model.arch(), labels=labels.describe() if labels else None))
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.98), eps=1e-8,
                            fused=(device.type == "cuda"))
    n_batches = math.ceil(len(items) / a.batch)
    if a.max_batches:
        n_batches = min(n_batches, a.max_batches)
    chunks = NL.SEQ_LEN // a.chunk
    total = a.epochs * n_batches * chunks
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(total, a.warmup_frac, a.lr_floor, "cosine"))
    use_amp = (not a.no_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = NL.ModelEMA(model, a.ema_decay)
    lcfg = NL.LossCfg(w_floor=a.w_floor, lambda_corr=a.lambda_corr, lambda_jump=0.0, lambda_delta=0.0, norm=a.norm)
    lam = dict(ce=a.lambda_ce, chg=a.lambda_chg, haz=a.lambda_haz, jmp=a.lambda_jmp, ent=a.lambda_ent, sw=a.lambda_sw,
               bal=a.lambda_bal)
    log(f"items {len(items)} batches/epoch {n_batches} total steps {total} trainable {sum(p.numel() for p in trainable):,} "
        f"lambdas {lam}")
    gstep = 0
    best = -1.0
    keys = ["total", "read", "corr"] + list(lam)
    for epoch in range(1, a.epochs + 1):
        model.train()
        if labels is not None:
            loader = SL.SoftBatchLoader(reader, items, a.batch, labels, shuffle_seed=a.seed * 1000 + epoch, prefetch=2)
        else:
            loader = NL.BatchLoader(reader, items, a.batch, shuffle_seed=a.seed * 1000 + epoch, prefetch=2)
        t_ep = time.time()
        sums = {k: 0.0 for k in keys}
        nb = 0
        for b in loader:
            if a.max_batches and nb >= a.max_batches:
                break
            X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
            Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
            Sm = torch.from_numpy(b["S"]).to(device, non_blocking=True)
            has_s = torch.from_numpy(b["has_scored"]).to(device)
            Lsoft = torch.from_numpy(b["L"]).to(device, non_blocking=True) if labels is not None else None
            cls_np = (np.array([vcls[g] for _, g in b["items"]]) if a.split == "H" else lbf.unit_classes_from_Y(b["Y"]))
            lab_np = rsem.event_labels(b["Y"], cls_np)
            lab = {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in lab_np.items()}
            cls_ok = torch.from_numpy(cls_np >= 0).to(device)
            cls_t = torch.from_numpy(np.maximum(cls_np, 0)).long().to(device)
            Bn = X.shape[0]
            E = NL.ema_fast_torch(X)
            mk = lbf.marker_from_raw(X)
            srow = NL.row_multiplier(Sm, has_s, a.u if a.split == "H" else None)
            bws = NL.level_weight(Y, srow, lcfg.w_floor).sum(dim=(0, 1)) / chunks if a.norm == "batch" else None
            st = model.zero_state(Bn, device)
            bl = {k: 0.0 for k in keys}
            for c in range(chunks):
                sl = slice(c * a.chunk, (c + 1) * a.chunk)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    fc = lbf.chunk_stream_feats(X, E, sl.start, sl.stop)
                    out, nst = model.forward_seq(fc, mk[:, sl], st, sl.start)
                with torch.autocast(device_type=device.type, enabled=False):
                    yt = None if Lsoft is None else SL.mix_targets(Y[:, sl], Lsoft[:, sl], a.alpha)
                    read, parts = SL.compute_loss_soft(out["p"].float(), None, None, Y[:, sl], yt, srow[:, sl], lcfg, bws,
                                                       want_hard=False)
                    labc = {k: v[:, sl] for k, v in lab.items()}
                    ctr = yt if (a.ce_target == "teacher" and yt is not None) else None
                    aux = rsem.aux_losses(out, Y[:, sl], srow[:, sl], mk[:, sl], cls_t, cls_ok, labc, a.sigma, ce_center=ctr)
                    loss = read + sum(lam[k] * aux[k] for k in lam)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss epoch {epoch} batch {nb} chunk {c}: "
                                             f"{ {k: float(v) for k, v in aux.items()} } read {float(read)}")
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                if before <= scaler.get_scale():
                    sched.step()
                ema.update(gstep)
                gstep += 1
                st = rsem.detach_state(nst)
                bl["total"] += float(loss); bl["read"] += float(read); bl["corr"] += float(parts["corr"])
                for k in lam:
                    bl[k] += float(aux[k])
            for k in sums:
                sums[k] += bl[k] / chunks
            nb += 1
            if nb % a.log_every == 0 or nb == n_batches:
                el = time.time() - t_ep
                log(f"epoch {epoch}/{a.epochs} batch {nb}/{n_batches} " + " ".join(f"{k} {sums[k]/nb:.4f}" for k in keys)
                    + f" kappa {torch.sigmoid(model.heads.kappa).detach().cpu().numpy().round(3).tolist()}"
                    + f" lr {sched.get_last_lr()[0]:.2e} {el/nb:.2f}s/batch gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB")
            del X, E, Y, Sm, Lsoft
        m = copy.deepcopy(model)
        ema.apply_to(m)
        t0 = time.time()
        P, Yh, Mh, stats = predict(m, reader, eval_groups, device, a.chunk, batch=a.eval_batch)
        res = NL.wp_official(Yh, P, Mh)
        rec = dict(epoch=epoch, eval_seconds=round(time.time() - t0, 1), train_seconds=round(time.time() - t_ep, 1),
                   train_loss={k: v / max(1, nb) for k, v in sums.items()}, eval_stats=stats, **res)
        log(f"epoch {epoch} eval ({len(eval_groups)} H seqs, EMA): WP {res['wp']:.6f} (t0 {res['t0']:.6f} t1 {res['t1']:.6f}) "
            f"kappa {np.round(stats['kappa'], 3).tolist()} regime entropy {stats['alpha_entropy']} switch {stats['switch']}")
        run.append_metrics(rec)
        run.save_npy(f"oof/ema_epoch{epoch:02d}_pred.npy", P)
        run.save_torch(f"checkpoints/epoch{epoch:03d}.pt", dict(
            epoch=epoch, model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ema_state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()},
            arch=model.arch(), args=vars(a), metrics=rec))
        best = max(best, res["wp"])
        del m, P
        if device.type == "cuda":
            torch.cuda.empty_cache()
    run.save_json("summary.json", dict(best_wp=best))
    if labels is not None:
        labels.close()
    log("done")


if __name__ == "__main__":
    main()
