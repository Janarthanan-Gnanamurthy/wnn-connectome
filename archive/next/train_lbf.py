"""Train the lattice belief head (lbf.py) on a highway-ResGRU backbone.

Loss per chunk = NL.compute_loss(f) [w-MSE + lambda_corr*(1-wPearson), the toolkit loss on the tilted-mean readout]
               + lambda_ce * weighted lattice cross-entropy (weights (|clip y| + 0.1) * row multiplier).

Splits:
  --split H      : train on R (valid minus H; scored rows 1, unscored u) and evaluate on H   (fine-tune / probe)
  --split train  : train on train.parquet only, evaluate on H                               (train-only base)
Backbone: --init <toolkit checkpoint> (EMA weights) or --hidden ... from scratch. --frozen trains the head only.
Writes only to a new runs/<name>_<timestamp>/ directory (NL.RunDir). Nothing is exported or submitted.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402
import lbf                    # noqa: E402


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", choices=["H", "train"], required=True)
    ap.add_argument("--init", default=None, help="toolkit checkpoint for the backbone (EMA weights if present)")
    ap.add_argument("--init-head", default=None, help="train_lbf checkpoint: load backbone AND lattice head")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--mode", choices=["hold", "cls"], default="hold")
    ap.add_argument("--head-mid", type=int, default=128)
    ap.add_argument("--frozen", action="store_true", help="freeze the backbone (head-only probe)")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4, help="backbone lr")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.05)
    ap.add_argument("--lr-floor", type=float, default=0.03)
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--u", type=float, default=0.1, help="unscored-row weight on valid sequences")
    ap.add_argument("--w-floor", type=float, default=0.0)
    ap.add_argument("--lambda-corr", type=float, default=0.15)
    ap.add_argument("--lambda-ce", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=0.75, help="HL-Gauss smoothing (ticks) of the CE target")
    ap.add_argument("--norm", default="batch", choices=["batch", "chunk"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--max-train-seqs", type=int, default=0)
    ap.add_argument("--eval-seqs", type=int, default=0, help=">0: evaluate on the first n H sequences only")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--min-free-mb", type=int, default=1200,
                    help="before each batch wait (20 s steps) while the GPU has less free memory than this (shared GPU)")
    ap.add_argument("--base-cache", default=None, help="(1873,20000,2) .npy to compare with on H (paired bootstrap)")
    return ap.parse_args()


def build_model(a, device, log):
    if a.init_head:
        ck = torch.load(a.init_head, map_location="cpu", weights_only=False)
        bb = NL.ResConnectomeAuxiliaryGRU(**ck["bb_arch"])
        model = lbf.LBFModel(bb, mode=ck["head_arch"]["mode"], mid=ck["head_arch"]["mid"])
        sd = ck["ema_state_dict"] if "ema_state_dict" in ck else ck["model_state_dict"]
        model.load_state_dict(sd)
        if ck["head_arch"]["mode"] != a.mode:
            log(f"note: head mode from checkpoint ({ck['head_arch']['mode']}) overrides --mode {a.mode}")
        log(f"init backbone+head from {a.init_head}")
        return model
    if a.init:
        bb, _, meta = NL.load_checkpoint(a.init, weights="auto")
        log(f"init backbone from {meta['path']} ({meta['weights_used']}, arch {meta['arch']})")
    else:
        bb = NL.ResConnectomeAuxiliaryGRU(hidden_dim=a.hidden)
        log(f"backbone from scratch hidden {a.hidden}")
    return lbf.LBFModel(bb, mode=a.mode, mid=a.head_mid)


def gpu_free_mb() -> float:
    """GLOBAL free GPU memory from nvidia-smi (cudaMemGetInfo is per-process under WDDM); inf if unavailable."""
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=20).stdout.split(",")
        return float(out[1]) - float(out[0])
    except Exception:  # noqa: BLE001
        return float("inf")


@torch.no_grad()
def predict(model, reader, groups, device, chunk=1000, batch=32):
    """Exact-feature fp32 inference (stream EMA as in solution.py). Returns P,Y,M like NL.predict_groups."""
    model.eval()
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    n = len(groups)
    P = np.zeros((n, NL.SEQ_LEN, 2), np.float32)
    Y = np.zeros((n, NL.SEQ_LEN, 2), np.float32)
    M = np.zeros((n, NL.SEQ_LEN), bool)
    loader = NL.BatchLoader(reader, [("valid", int(g)) for g in groups], batch, shuffle_seed=None, prefetch=1)
    i0 = 0
    try:
        for b in loader:
            X = b["X"]
            B = X.shape[0]
            Xt = torch.from_numpy(X)
            Et = torch.from_numpy(NL.ema_exact_np(X))           # exact float32 EMA (CPU); features built per chunk
            mk = lbf.marker_from_raw(Xt)
            st = model.zero_state(B, device)
            outs = []
            for s in range(0, NL.SEQ_LEN, chunk):
                fc = lbf.chunk_stream_feats(Xt, Et, s, s + chunk).to(device)
                f, _, st = model.forward_seq(fc, mk[:, s:s + chunk].to(device), st)
                outs.append(f.float().cpu().numpy())
            P[i0:i0 + B] = np.concatenate(outs, 1)
            Y[i0:i0 + B] = b["Y"]
            M[i0:i0 + B] = b["S"]
            i0 += B
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev
    return P, Y, M


def main():
    a = parse()
    run = NL.RunDir(a.name)
    log = run.log
    NL.seed_everything(a.seed, deterministic=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"run dir {run.path} device {device} argv {sys.argv}")
    model = build_model(a, device, log).to(device)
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
                                      bb_arch=model.bb.arch(), head_arch=model.head.arch()))

    head_params = list(model.head.parameters())
    bb_params = list(model.bb.parameters())
    if a.frozen:
        for p in bb_params:
            p.requires_grad = False
        groups = [dict(params=head_params, lr=a.head_lr)]
    else:
        groups = [dict(params=bb_params, lr=a.lr), dict(params=head_params, lr=a.head_lr)]
    opt = torch.optim.AdamW(groups, weight_decay=a.wd, betas=(0.9, 0.98), eps=1e-8, fused=(device.type == "cuda"))
    n_batches = math.ceil(len(items) / a.batch)
    if a.max_batches:
        n_batches = min(n_batches, a.max_batches)
    chunks = NL.SEQ_LEN // a.chunk
    total = a.epochs * n_batches * chunks
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(total, a.warmup_frac, a.lr_floor, "cosine"))
    scaler = torch.amp.GradScaler("cuda", enabled=(not a.no_amp and device.type == "cuda"))
    ema = NL.ModelEMA(model, a.ema_decay)
    lcfg = NL.LossCfg(w_floor=a.w_floor, lambda_corr=a.lambda_corr, lambda_jump=0.0, lambda_delta=0.0, norm=a.norm)
    trainable = [p for p in model.parameters() if p.requires_grad]
    log(f"items {len(items)} batches/epoch {n_batches} total steps {total} trainable {sum(p.numel() for p in trainable):,}")
    base = np.load(a.base_cache, mmap_mode="r") if a.base_cache else None
    gstep = 0
    best = -1.0
    for epoch in range(1, a.epochs + 1):
        model.train()
        if a.frozen:
            model.bb.eval()
        loader = NL.BatchLoader(reader, items, a.batch, shuffle_seed=a.seed * 1000 + epoch, prefetch=2)
        t_ep = time.time()
        sums = dict(total=0.0, level=0.0, corr=0.0, ce=0.0)
        nb = 0
        for b in loader:
            if a.max_batches and nb >= a.max_batches:
                break
            if device.type == "cuda" and a.min_free_mb > 0:
                waited = 0
                torch.cuda.empty_cache()
                while gpu_free_mb() < a.min_free_mb and waited < 3600:
                    if waited == 0:
                        log(f"GPU free {gpu_free_mb():.0f} MB < {a.min_free_mb} MB (global, nvidia-smi): yielding")
                    time.sleep(20)
                    waited += 20
                if waited:
                    log(f"resumed after {waited} s")
            X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
            Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
            Sm = torch.from_numpy(b["S"]).to(device, non_blocking=True)
            has_s = torch.from_numpy(b["has_scored"]).to(device)
            if a.split == "H":
                cls_np = np.array([vcls[g] for _, g in b["items"]])
            else:
                cls_np = lbf.unit_classes_from_Y(b["Y"])
            cls_ok = torch.from_numpy(cls_np >= 0).to(device)
            cls_t = torch.from_numpy(np.maximum(cls_np, 0)).long().to(device)
            Bn = X.shape[0]
            E = NL.ema_fast_torch(X)                          # full-sequence EMA once; features built per chunk
            mk = lbf.marker_from_raw(X)
            srow = NL.row_multiplier(Sm, has_s, a.u if a.split == "H" else None)
            bws = NL.level_weight(Y, srow, lcfg.w_floor).sum(dim=(0, 1)) / chunks if a.norm == "batch" else None
            st = model.zero_state(Bn, device)
            bl = dict(total=0.0, level=0.0, corr=0.0, ce=0.0)
            for c in range(chunks):
                sl = slice(c * a.chunk, (c + 1) * a.chunk)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(not a.no_amp and device.type == "cuda")):
                    fc = lbf.chunk_stream_feats(X, E, sl.start, sl.stop)
                    f, logb, nst = model.forward_seq(fc, mk[:, sl], st, frozen_backbone=a.frozen)
                    loss_pt, parts = NL.compute_loss(f, None, None, Y[:, sl], srow[:, sl], lcfg, bws)
                    q = lbf.lattice_targets(Y[:, sl], cls_t, a.sigma)
                    wce = (Y[:, sl].clamp(-2, 2).abs() + 0.1) * (srow[:, sl] * cls_ok[:, None].float())[..., None]
                    ce = lbf.lattice_ce(logb, q, wce)
                    loss = loss_pt + a.lambda_ce * ce
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss epoch {epoch} batch {nb} chunk {c}")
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
                st = ([h.detach() for h in nst[0]], nst[1].detach())
                bl["total"] += float(loss); bl["level"] += float(parts["level"]); bl["corr"] += float(parts["corr"]); bl["ce"] += float(ce)
            for k in sums:
                sums[k] += bl[k] / chunks
            nb += 1
            if nb % a.log_every == 0 or nb == n_batches:
                el = time.time() - t_ep
                log(f"epoch {epoch}/{a.epochs} batch {nb}/{n_batches} loss {sums['total']/nb:.5f} level {sums['level']/nb:.5f} "
                    f"corr {sums['corr']/nb:.4f} ce {sums['ce']/nb:.4f} lr {sched.get_last_lr()[0]:.2e} {el/nb:.2f}s/batch "
                    f"gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB")
            del X, E, Y, Sm
        m = copy.deepcopy(model)
        ema.apply_to(m)
        t0 = time.time()
        P, Yh, Mh = predict(m, reader, eval_groups, device, a.chunk, batch=16)
        res = NL.wp_official(Yh, P, Mh)
        rec = dict(epoch=epoch, eval_seconds=round(time.time() - t0, 1), train_seconds=round(time.time() - t_ep, 1),
                   train_loss={k: v / max(1, nb) for k, v in sums.items()}, **res)
        with torch.no_grad():                     # learned decays on the first eval batch (diagnostic)
            if model.head.mode == "hold":
                pass
        if base is not None:
            Bp = np.stack([np.asarray(base[g]) for g in eval_groups]).astype(np.float32)
            rec["vs_base"] = NL.paired_bootstrap(NL.seq_moments(Yh, P, Mh), NL.seq_moments(Yh, Bp, Mh), 1000)
        log(f"epoch {epoch} eval ({len(eval_groups)} H seqs, EMA): WP {res['wp']:.6f} (t0 {res['t0']:.6f} t1 {res['t1']:.6f})"
            + (f" | vs base d={rec['vs_base']['delta']:+.5f} CI {rec['vs_base']['ci95']}" if base is not None else ""))
        run.append_metrics(rec)
        run.save_npy(f"oof/ema_epoch{epoch:02d}_pred.npy", P)
        run.save_torch(f"checkpoints/epoch{epoch:03d}.pt", dict(
            epoch=epoch, model_state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
            ema_state_dict={k: v.detach().cpu() for k, v in m.state_dict().items()},
            bb_arch=model.bb.arch(), head_arch=model.head.arch(), args=vars(a), metrics=rec))
        best = max(best, res["wp"])
        del m, P
        torch.cuda.empty_cache()
    run.save_json("summary.json", dict(best_wp=best))
    log("done")


if __name__ == "__main__":
    main()
