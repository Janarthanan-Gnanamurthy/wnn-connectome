"""Forward-only timing (NO backward, NO optimizer step) to estimate training wall-clock.

Calibration: trainy.py took ~42 min/epoch for 12,224 sequences at batch 16 = 764 batches -> ~3.30 s/batch,
with reading (use_threads=False, all columns), its python EMA loop, forward, backward and optimizer all
sequential in the main thread. We time read + loop + forward of the same trainy batch and attribute the rest to
backward+step: k = (3.30 - read - feat) / fwd = (fwd + bwd + step) / fwd. That k is then applied to the forward
time of other configs (hidden 128/192/256, batch 16/32, head-only) of the toolkit pipeline (prefetched reads,
blocked EMA scan). The GPU/CPU are shared with other agents: numbers are indicative (load is logged).
"""
from __future__ import annotations

import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nextlib as NL          # noqa: E402

TRAINY_S_PER_BATCH = 42 * 60 / 764


def gpu_util():
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
                           capture_output=True, text=True)
        return r.stdout.strip()
    except Exception:  # noqa: BLE001
        return "?"


def fwd_time(model, feats, chunk=1000, mode="full", reps=2, grad=False):
    dev = feats.device
    B = feats.shape[0]
    best = 1e9
    for _ in range(reps):
        torch.cuda.synchronize()
        t0 = time.time()
        hs = model.zero_hidden(B, dev)
        ctx = torch.enable_grad if grad else torch.no_grad
        with ctx(), torch.autocast("cuda", dtype=torch.float16):
            for s in range(0, NL.SEQ_LEN, chunk):
                if mode == "head":
                    with torch.no_grad():
                        h, hs = model.backbone(feats[:, s:s + chunk], hs)
                    y = model.head_direct(h)
                else:
                    y, p, d, hs = model.forward_seq(feats[:, s:s + chunk], hs)
                    hs = [x.detach() for x in hs]
                float(y.float().sum())      # one sync per chunk like trainy's loss.item()
        torch.cuda.synchronize()
        best = min(best, time.time() - t0)
    return best


def main():
    run = NL.RunDir("bench_forward")
    log = run.log
    NL.seed_everything(0, deterministic=False)
    dev = torch.device("cuda")
    reader = NL.SeqReader()
    out = dict(gpu_before=gpu_util(), trainy_s_per_batch=TRAINY_S_PER_BATCH)
    rng = random.Random(1)
    tg = rng.sample(range(reader.n_groups("train")), 16)
    # --- trainy-style read (sequential, all columns, use_threads=False)
    spec = importlib.util.spec_from_file_location("trainy_ref", str(NL.REPO / "src" / "trainy.py"))
    T = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(T)
    t0 = time.time()
    feats_list = []
    for g in tg:
        f, _, _ = T.read_sequence(reader.pf["train"], g, with_scored=False)
        feats_list.append(f)
    t_read_trainy = time.time() - t0
    X = torch.from_numpy(np.stack(feats_list)).to(dev)
    torch.cuda.synchronize()
    t0 = time.time()
    sf = T.compute_sequence_stream_features(X)
    torch.cuda.synchronize()
    t_feat_trainy = time.time() - t0
    m128 = NL.ResConnectomeAuxiliaryGRU().to(dev).train()
    t_fwd_128_16 = fwd_time(m128, sf)
    rem = TRAINY_S_PER_BATCH - t_read_trainy - t_feat_trainy
    k = rem / t_fwd_128_16
    out.update(trainy_read_16=t_read_trainy, trainy_feat_loop_16=t_feat_trainy, fwd_128_b16=t_fwd_128_16,
               k_train_over_fwd=k)
    log(f"trainy batch: read {t_read_trainy:.2f}s feat-loop {t_feat_trainy:.2f}s fwd {t_fwd_128_16:.2f}s "
        f"-> remaining {rem:.2f}s -> k=(fwd+bwd+step)/fwd={k:.2f}")
    # --- toolkit read speed (prefetch thread, selected columns)
    t0 = time.time()
    for g in tg[:8]:
        reader.read("train", g)
    t_read_train = (time.time() - t0) / 8
    vg = rng.sample(range(NL.N_VALID), 8)
    t0 = time.time()
    for g in vg:
        reader.read("valid", g)
    t_read_valid = (time.time() - t0) / 8
    out.update(read_s_per_seq_train=t_read_train, read_s_per_seq_valid=t_read_valid)
    log(f"toolkit read: train {t_read_train:.3f}s/seq valid {t_read_valid:.3f}s/seq")
    # --- fast features
    res = []
    for B in (16, 32):
        Xb = X.repeat(2, 1, 1)[:B] if B > 16 else X
        torch.cuda.synchronize()
        t0 = time.time()
        f2 = NL.model_inputs(Xb, "stream")
        torch.cuda.synchronize()
        t_feat = time.time() - t0
        for H in (128, 192, 256):
            m = NL.ResConnectomeAuxiliaryGRU(hidden_dim=H).to(dev).train()
            tf = fwd_time(m, f2)
            th = fwd_time(m, f2, mode="head") if H == 128 else None
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            hs = m.zero_hidden(B, dev)
            with torch.autocast("cuda", dtype=torch.float16):     # graph built, never backpropagated
                y, p, d, _ = m.forward_seq(f2[:, :1000], hs)
                loss = y.float().square().mean() + p.float().mean() + d.float().mean()
            act_gb = (torch.cuda.max_memory_allocated() - base_mem) / 2 ** 30
            del y, p, d, loss
            rec = dict(B=B, H=H, feat_fast=t_feat, fwd=tf, head_only_fwd=th, act_mem_gb_chunk=act_gb,
                       est_train_s_per_batch=t_feat + k * tf,
                       est_head_only_s_per_batch=(t_feat + 1.15 * th) if th else None)
            res.append(rec)
            log(json.dumps(rec))
            del m
        del f2
        torch.cuda.empty_cache()
    out["configs"] = res

    def est(nseq, B, H, head=False, read=t_read_valid):
        r = next(x for x in res if x["B"] == B and x["H"] == H)
        comp = r["est_head_only_s_per_batch"] if head else r["est_train_s_per_batch"]
        per_batch = max(comp, read * B)            # reads overlap with compute (prefetch thread)
        return math.ceil(nseq / B) * per_batch / 60
    eval_min_375 = None
    lg = NL.LOCAL_CACHE / "epoch5.json"
    if lg.exists():
        sec = json.loads(lg.read_text())["seconds"]
        eval_min_375 = sec / 1873 * 375 / 60
        out["eval_full_valid_seconds_measured"] = sec
    est_tab = {
        "ft_full_R1617_b32_h128_min_per_epoch": est(1617, 32, 128),
        "ft_full_fold1498_b32_h128_min_per_epoch": est(1498, 32, 128),
        "ft_head_fold1498_b32_h128_min_per_epoch": est(1498, 32, 128, head=True),
        "scratch_12224_b16_h128_min_per_epoch": est(12224, 16, 128, read=t_read_train),
        "scratch_12224_b16_h192_min_per_epoch": est(12224, 16, 192, read=t_read_train),
        "scratch_12224_b16_h256_min_per_epoch": est(12224, 16, 256, read=t_read_train),
        "scratch_12224_b32_h256_min_per_epoch": est(12224, 32, 256, read=t_read_train),
        "eval_375_seqs_min": eval_min_375,
    }
    out["estimates_minutes"] = est_tab
    out["gpu_after"] = gpu_util()
    for k_, v in est_tab.items():
        log(f"{k_}: {v if v is None else round(v, 1)}")
    run.save_json("bench.json", out)
    log(f"saved {run.path}")


if __name__ == "__main__":
    main()
