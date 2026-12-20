"""Checks 1-7 for the soft-label pipeline (softlabels.py, write_labels.py, ft_cola.py, train_distill.py, ft_distill.py).
No training on real data: optimizer steps only on random tensors (CPU); real data only for tiny label writes
(<= 3 sequences per kind) and forward-only references.

  python -B test_softlabels.py
  env: SOFTLABELS_TEST_DIR (output root; default a temp dir), SOFTLABELS_TEST_DEVICE (real-data inference device for
       check 1; default cuda if available -- a few seconds of inference), SOFTLABELS_T0 (checkpoint for check 1)

 1. Alignment: write_labels output at index g (valid: 3 seqs incl. one H seq, given out of order, partial last batch;
    train: 2 seqs out of order) == NL.predict_groups (mean of T0 EMA + T0 raw) / cola.predict_teacher_groups (T0 raw
    student + a random-init CoTeacher with a random Up layer) for sequence g within fp16 rounding; unwritten groups NaN;
    done-mask, manifest WP and provenance recorded.
 1b. Variant teachers from checkpoint files: raw_std + plain blocks + no norms, multiscale (EMA weights), and a
    look-ahead teacher on a multiscale student == NL.predict_groups / cola.predict_teacher_groups.
 2. Loader: b['L'] == the label files' rows (np.load mmap) of the batch's items, under shuffling, mixed kinds, the
    last partial batch (fake reader) and on real sequences (check-1 files).
 3. alpha = 1: compute_loss_soft == NL.compute_loss bitwise (values AND gradients) for norm 'chunk' and 'batch';
    alpha < 1: matches an independent float64 numpy reference.
 4. fit_soft(alpha=1) == trainloop.fit on random data: identical loss at every optimizer step, identical parameters,
    EMA and eval WP (CPU, 20 optimizer steps each, two loss configs); alpha=0.5 differs.
 5. Cross-fit bookkeeping: fold train/label sets disjoint, H in no set, labels cover R exactly once; assemble on
    synthetic fold files (positive + 8 tampered negatives incl. folds from another init pair / fine-tune config;
    allow_mixed_init and operational-only differences accepted); ft_distill / check_training_labels refuse missing,
    non-finite, un-cross-fitted, unknown-provenance and eval-leaking labels and accept the cross-fitted ones.
 5b. --resume provenance: train_distill / ft_distill record the --resume (and --init) chain in trained_on_valid +
    'parents' (in-process CLI runs stopped before training); valid_provenance follows recorded parents and, for
    older records, args.resume / args.init; eval flagged in-sample when a parent trained on an eval sequence.
 5c. ft_cola restartability (FakeReader, tiny CPU models, dry): crash in the label pass leaves only a .partial file
    that does not block the rerun; --resume at the final epoch writes the labels from the resumed pair; a dry run
    without --labels-dir writes inside its run dir; refusals (fold done, resume from another fold / leaky chain).
 6. Causality: the distilled student is the unchanged NL class (strict state_dict load, NL.load_checkpoint raw+EMA),
    d y_t / d x_{t+k} = 0, and fit_soft exports through the same trainloop.export_final call as trainloop.fit.
 7. Mixed labels: (1-w_la)*causal + w_la*la from two files == the float32 formula bitwise and a float64 reference;
    zero-weight files dropped; NaN/inf guard in get/batch/loader/check.
"""
from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import io
import json
import os
import shutil
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np            # noqa: E402
import torch                  # noqa: E402

import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import cola as C              # noqa: E402
import softlabels as SL       # noqa: E402
import write_labels as WL     # noqa: E402
import ft_cola as FC          # noqa: E402
import ft_distill as FD       # noqa: E402

torch.set_num_threads(4)
SEQ = NL.SEQ_LEN
RESULTS = {}
T0_CKPT = Path(os.environ.get("SOFTLABELS_T0", str(HERE / "runs" / "T0_trainonly_s42_20261026_193451" / "checkpoints"
                                                 / "epoch005.pt")))
DEV = torch.device(os.environ.get("SOFTLABELS_TEST_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
STATE = {}


def say(*a):
    print(*a, flush=True)


# ----------------------------------------------------------------------------------------------- helpers
class FakeReader:
    """NL.SeqReader interface on deterministic random sequences. X[:, 0] encodes (kind, g) for alignment checks."""

    def __init__(self, n_train=6, n_valid=5, seed=0):
        self.n = {"train": n_train, "valid": n_valid}
        self.has_scored = {"train": False, "valid": True}
        self.seed = seed

    def n_groups(self, kind):
        return self.n[kind]

    def read(self, kind, g, targets=True):
        rng = np.random.default_rng([self.seed, 0 if kind == "train" else 1, int(g)])
        X = (rng.standard_normal((SEQ, 112)) * 0.5).astype(np.float32)
        X[:, 0] = float(g) + (0.0 if kind == "train" else 1000.0)
        if not targets:
            return X, None, None
        Y = (0.6 * X[:, 1:3] + 0.4 * rng.standard_normal((SEQ, 2))).astype(np.float32)
        Y *= (rng.random((SEQ, 2)) < 0.5)
        S = None
        if kind == "valid":
            S = rng.random(SEQ) < 0.6
            S[:NL.WARMUP] = False
        return X, Y, S


def make_label_file(path: Path, kind: str, n: int, rows: dict, producers=None, coverage=True,
                    group_producers="all") -> Path:
    """fp16 label file with the given rows {g: (SEQ,2) array} (others NaN) + sidecar."""
    SL.create_rows_file(path, n, np.float16, np.nan)
    w = SL.RowWriter(path)
    for g, a in rows.items():
        w.write(g, a)
    w.close()
    side = dict(format=SL.FORMAT, kind=kind, n=n, shape=[n, SEQ, 2], dtype="float16",
                producers=producers if producers is not None else [], group_producers=group_producers)
    if coverage:
        cov = np.zeros(n, np.uint8)
        cov[list(rows)] = 1
        SL.save_npy_atomic(path.with_name(path.stem + "_cov.npy"), cov)
        side["coverage"] = path.stem + "_cov.npy"
    SL.write_json_atomic(SL.sidecar_path(path), side)
    return path


def fp16_ulp(x: np.ndarray) -> np.ndarray:
    """spacing of fp16 at |x| (>= the subnormal spacing)."""
    return np.spacing(np.abs(x).astype(np.float16)).astype(np.float32)


def silent():
    return contextlib.redirect_stdout(io.StringIO())


# ----------------------------------------------------------------------------------------------- 1
def check1(root: Path):
    out = root / "labels"
    reader = SL.shared_reader()
    H = NL.heldout_groups()
    Hs = set(H)
    R = [g for g in range(NL.N_VALID) if g not in Hs]
    vg = [R[1], H[0], R[0]]                       # out of order, includes one H sequence; batch 2 -> partial batch
    tg = [1, 0]
    # random-init CoTeacher on T0, Up layer randomised so the look-ahead window matters; saved like train_cola does
    m_raw, _ck, meta_raw = NL.load_checkpoint(T0_CKPT, weights="raw")
    ccfg = C.ColaCfg()
    tch = C.build_teacher(m_raw, ccfg, 42)
    with torch.no_grad():
        g = torch.Generator().manual_seed(123)
        tch.reader.up.weight.copy_(torch.randn(tch.reader.up.weight.shape, generator=g) * 0.05)
    tfile = root / "rand_teacher_epoch000.pt"
    torch.save(dict(epoch=0, global_step=0, cola_cfg=asdict(ccfg), teacher_arch=tch.arch(),
                    teacher_state_dict={k: v.detach().cpu() for k, v in tch.state_dict().items()}), tfile)
    common = ["--out-dir", str(out), "--causal", f"{T0_CKPT}@ema", f"{T0_CKPT}@raw", "--la", str(T0_CKPT),
              "--la-teacher", str(tfile), "--la-weights", "raw", "--batch", "2", "--device", str(DEV)]
    t0 = time.time()
    with silent():
        man_v = WL.main(["--kind", "valid", "--groups", ",".join(map(str, vg))] + common)
        man_t = WL.main(["--kind", "train", "--groups", ",".join(map(str, tg))] + common)
    t_write = time.time() - t0
    # references (separate passes, sorted order, other batch composition)
    m_ema, _c, _m = NL.load_checkpoint(T0_CKPT, weights="ema")
    worst = {}
    for kind, gs in (("valid", vg), ("train", tg)):
        srt = sorted(gs)
        Pe, Y, M = NL.predict_groups(m_ema.to(DEV), reader, srt, kind, batch=4, device=DEV)
        Pr, _y, _m2 = NL.predict_groups(m_raw.to(DEV), reader, srt, kind, batch=4, device=DEV)
        PT, _ps, _y2, _m3 = C.predict_teacher_groups(m_raw.to(DEV), tch.to(DEV), reader, srt, kind, batch=4, device=DEV)
        mean_ref = (Pe + Pr) / np.float32(2)
        Lc = np.load(out / f"{kind}_causal_mean.npy", mmap_mode="r")
        La = np.load(out / f"{kind}_la.npy", mmap_mode="r")
        for name, L, ref in (("causal_mean", Lc, mean_ref), ("la", La, PT)):
            d_abs, d_ulp, n_exact, n_tot = 0.0, 0.0, 0, 0
            for j, gg in enumerate(srt):
                lab = np.asarray(L[gg]).astype(np.float32)
                r = ref[j]
                d = np.abs(lab - r)
                d_abs = max(d_abs, float(d.max()))
                d_ulp = max(d_ulp, float((d / np.maximum(fp16_ulp(r), 1e-6)).max()))
                n_exact += int((lab == r.astype(np.float16).astype(np.float32)).sum())
                n_tot += lab.size
            worst[(kind, name)] = (d_abs, d_ulp, n_exact / n_tot)
            assert d_ulp <= 1.0, (kind, name, d_abs, d_ulp)
        # unwritten groups are NaN, done mask exact
        done = np.load(out / f"{kind}_done.npy")
        assert sorted(np.where(done)[0].tolist()) == srt
        other = next(x for x in range(5) if x not in gs)
        assert np.isnan(np.asarray(Lc[other], np.float32)).all() and np.isnan(np.asarray(La[other], np.float32)).all()
        del Lc, La
        if kind == "valid":
            ref_wp = NL.wp_official(Y, Pe, M)["wp"]
            got = man_v["passes"][-1]["wp_official"]["causal0"]["wp"]
            STATE["wp_check"] = (got, ref_wp)
            assert abs(got - ref_wp) < 1e-6, (got, ref_wp)
    # manifest / provenance
    assert man_v["teachers"][0]["trained_on_valid"] == [] and man_v["teachers"][2]["trained_on_valid"] is None
    side = json.loads((out / "valid_causal_mean.json").read_text())
    assert side["coverage"] == "valid_done.npy" and len(side["producers"]) == 2
    # resume: same teachers skip done groups; different teachers refused
    with silent():
        man_r = WL.main(["--kind", "valid", "--groups", ",".join(map(str, vg)), "--resume"] + common)
    assert man_r["passes"][-1]["n_written"] == 0 and man_r["passes"][-1]["n_skipped_done"] == 3
    try:
        with silent():
            WL.main(["--kind", "valid", "--groups", str(R[2]), "--resume", "--out-dir", str(out), "--causal",
                     f"{T0_CKPT}@ema", "--batch", "2", "--device", str(DEV)])
        raise AssertionError("resume with other teachers was accepted")
    except SystemExit:
        pass
    STATE["labels_dir"] = out
    STATE["vg"], STATE["tg"] = vg, tg
    (root / "latest_labels.txt").write_text(str(out))
    w = "; ".join(f"{k}/{n}: max|d| {v[0]:.2e} ({v[1]:.2f} fp16 ulp), exact-fp16 {100 * v[2]:.2f}%" for (k, n), v in worst.items())
    say(f"  [1] device {DEV}; wrote valid {vg} + train {tg} in {t_write:.0f}s; vs predict_groups / "
        f"predict_teacher_groups: {w}")
    say(f"  [1] manifest WP causal0 {STATE['wp_check'][0]:.9f} vs NL.wp_official {STATE['wp_check'][1]:.9f} (ulp metric: "
        f"|d| / max(fp16 spacing, 1e-6)); unwritten "
        f"rows NaN; done mask exact; provenance T0=[] (train-only), random teacher=unknown; resume skips 3/3, "
        f"other teachers refused")
    RESULTS[1] = (f"valid+train labels == references within <= 1 fp16 ulp (max "
                  f"{max(v[1] for v in worst.values()):.2f} ulp, max|d| {max(v[0] for v in worst.values()):.1e})")


def check1b(root: Path):
    """variant teachers through checkpoint files: raw_std + plain blocks + no norms (Traw-style, x_mean/x_std
    buffers), multiscale (Tms-style, float64 chunked EMAs), EMA weights (perturbed shadow, so EMA != raw), and a
    look-ahead teacher on a multiscale student (tx = [x, dx] built from X)."""
    out = root / "labels_variants"
    reader = SL.shared_reader()
    H = NL.heldout_groups()
    R = [g for g in range(NL.N_VALID) if g not in set(H)]
    vg = [R[3], R[2]]
    torch.manual_seed(5)
    m_raw = NL.ResConnectomeAuxiliaryGRU(input_variant="raw_std", block="plain", use_in_norm=False, use_out_norm=False)
    with torch.no_grad():
        m_raw.x_mean.fill_(0.1)
        m_raw.x_std.fill_(2.0)
    m_ms = NL.ResConnectomeAuxiliaryGRU(input_variant="multiscale", ema_alphas=(0.1, 0.01, 0.002))
    ck = {}
    for name, m in (("raw", m_raw), ("ms", m_ms)):
        ema = NL.ModelEMA(m)
        with torch.no_grad():
            for s_ in ema.shadow:
                s_.add_(0.02 * torch.randn_like(s_))
        p = root / f"rand_{name}" / "checkpoints" / "epoch001.pt"
        p.parent.mkdir(parents=True)
        torch.save(dict(model_state_dict=m.state_dict(), ema_state_dict=ema.state_dict(), arch=m.arch()), p)
        ck[name] = p
    t = C.build_teacher(m_ms, C.ColaCfg(), 9)
    with torch.no_grad():
        t.reader.up.weight.copy_(torch.randn(t.reader.up.weight.shape, generator=torch.Generator().manual_seed(9)) * 0.05)
    tp = root / "rand_ms_teacher.pt"
    torch.save(dict(epoch=0, teacher_arch=t.arch(), teacher_state_dict=t.state_dict()), tp)
    causal = [WL.CausalTeacher(ck["raw"], "ema", DEV), WL.CausalTeacher(ck["ms"], "ema", DEV)]
    la = WL.LookAheadTeacher(ck["ms"], tp, "raw", DEV)
    with silent():
        WL.write_labels("valid", vg, causal, la, out, batch=2)
    srt = sorted(vg)
    mr_e, _c, _m = NL.load_checkpoint(ck["raw"], weights="ema")
    mm_e, _c, _m = NL.load_checkpoint(ck["ms"], weights="ema")
    mm_r, _c, _m = NL.load_checkpoint(ck["ms"], weights="raw")
    assert mr_e.input_variant == "raw_std" and mr_e.block == "plain" and float(mr_e.x_std[0]) == 2.0
    Pr, _y, _m1 = NL.predict_groups(mr_e.to(DEV), reader, srt, "valid", batch=4, device=DEV)
    Pm, _y, _m2 = NL.predict_groups(mm_e.to(DEV), reader, srt, "valid", batch=4, device=DEV)
    Pm_raw, _y, _m3 = NL.predict_groups(mm_r.to(DEV), reader, srt, "valid", batch=4, device=DEV)
    PT, _ps, _y2, _m4 = C.predict_teacher_groups(mm_r.to(DEV), t.to(DEV), reader, srt, "valid", batch=4, device=DEV)
    ref = {"causal_mean": (Pr + Pm) / np.float32(2), "la": PT}
    worst = {}
    for name in ("causal_mean", "la"):
        L = np.load(out / f"valid_{name}.npy", mmap_mode="r")
        dd = 0.0
        for j, g in enumerate(srt):
            lab = np.asarray(L[g]).astype(np.float32)
            d = np.abs(lab - ref[name][j])
            dd = max(dd, float((d / np.maximum(fp16_ulp(ref[name][j]), 1e-6)).max()))
        worst[name] = dd
        del L
        assert dd <= 1.0, (name, dd)
    ema_vs_raw = float(np.abs(Pm - Pm_raw).max())
    assert ema_vs_raw > 1e-2
    say(f"  [1b] raw_std/plain/no-norm + multiscale (EMA weights from checkpoint files) and an LA teacher on a "
        f"multiscale student, valid {vg}: causal_mean max {worst['causal_mean']:.2f} fp16 ulp, la max "
        f"{worst['la']:.2f} fp16 ulp vs predict_groups / predict_teacher_groups; EMA weights used (EMA vs raw "
        f"prediction max|d| {ema_vs_raw:.3f})")
    RESULTS["1b"] = f"raw_std/plain + multiscale + LA(multiscale) aligned (max {max(worst.values()):.2f} fp16 ulp)"


# ----------------------------------------------------------------------------------------------- 2
def check2(root: Path):
    d = root / "check2"
    d.mkdir()
    fr = FakeReader(n_train=8, n_valid=6)
    rng = np.random.default_rng(2)
    rows_t = {g: (rng.standard_normal((SEQ, 2)) + g).astype(np.float16) for g in range(8)}
    rows_v = {g: (rng.standard_normal((SEQ, 2)) - 10 * g).astype(np.float16) for g in range(6)}
    rows_t2 = {g: rng.standard_normal((SEQ, 2)).astype(np.float16) for g in range(8)}
    ft = make_label_file(d / "train_a.npy", "train", 8, rows_t)
    ft2 = make_label_file(d / "train_b.npy", "train", 8, rows_t2)
    fv = make_label_file(d / "valid_a.npy", "valid", 6, rows_v)
    labels = SL.LabelSource({"train": [(ft, 0.6), (ft2, 0.4)], "valid": [(fv, 1.0)]},
                            expected_n={"train": 8, "valid": 6})
    items = [("train", g) for g in range(8)] + [("valid", g) for g in range(6)]
    mt, mt2, mv = (np.load(p, mmap_mode="r") for p in (ft, ft2, fv))
    seen, n_batches, last = [], 0, None
    for b in SL.SoftBatchLoader(fr, items, 4, labels, shuffle_seed=123, prefetch=2):
        n_batches += 1
        last = len(b["items"])
        assert b["L"].dtype == np.float32 and b["L"].shape == (len(b["items"]), SEQ, 2)
        for j, (k, g) in enumerate(b["items"]):
            tag = b["X"][j, 0, 0]
            assert tag == g + (0 if k == "train" else 1000), "X/items misaligned"
            if k == "train":
                ref = np.float32(0.6) * np.asarray(mt[g]).astype(np.float32) + np.float32(0.4) * np.asarray(mt2[g]).astype(np.float32)
            else:
                ref = np.asarray(mv[g]).astype(np.float32)
            assert np.array_equal(b["L"][j], ref), (k, g)
            seen.append((k, g))
    assert sorted(seen) == sorted(items) and seen != items and last == len(items) % 4 and n_batches == 4
    del mt, mt2, mv
    labels.close()
    # real sequences + check-1 label files (shuffled, partial batch of 1)
    out = STATE["labels_dir"]
    reader = SL.shared_reader()
    lv = SL.LabelSource({"valid": [(out / "valid_la.npy", 1.0)]})
    mm = np.load(out / "valid_la.npy", mmap_mode="r")
    its = [("valid", g) for g in STATE["vg"]]
    nreal = 0
    for b in SL.SoftBatchLoader(reader, its, 2, lv, shuffle_seed=7, prefetch=1):
        for j, (k, g) in enumerate(b["items"]):
            assert np.array_equal(b["L"][j], np.asarray(mm[g]).astype(np.float32))
            X, _y, _s = reader.read(k, g)
            assert np.array_equal(b["X"][j], X)
            nreal += 1
    del mm
    lv.close()
    say(f"  [2] fake: 14 items (2 kinds, 2-file train mix) in batches of 4 -> {n_batches} batches (last {last}), shuffled; "
        f"every b['L'] row == np.load(mmap) rows bitwise and aligned with X; real: {nreal} valid seqs shuffled, "
        f"b['L'] == memmap rows, b['X'] == reader rows")
    RESULTS[2] = "b['L'] == memmap rows for every item (shuffled, mixed kinds, last partial batch, real data)"


# ----------------------------------------------------------------------------------------------- 3
def _np_loss(pred, pl, dl, y, yt, s, cfg: NL.LossCfg, batch_wsum=None, aux=None):
    """independent float64 numpy reference of the soft loss."""
    pred, pl, dl, y, yt, s = (np.asarray(a, np.float64) for a in (pred, pl, dl, y, yt, s))
    eps = cfg.eps
    yc = np.clip(y, -2, 2)
    ytc = np.clip(yt, -2, 2)
    w = (np.abs(yc) + cfg.w_floor) * s[..., None]
    den = np.maximum(w.sum((0, 1)), eps) if cfg.norm == "chunk" else np.maximum(np.asarray(batch_wsum, np.float64), eps)
    level = 0.5 * sum((w[..., j] * (pred[..., j] - ytc[..., j]) ** 2).sum() / den[j] for j in range(2))
    mb = (s > 0) if aux is None else np.asarray(aux, bool)
    dy = yc[:, 1:] - yc[:, :-1]
    adj = (mb[:, 1:] & mb[:, :-1]).astype(np.float64)
    q = (np.abs(dy) > cfg.tau).astype(np.float64)
    jump = delta = 0.0
    if cfg.lambda_jump > 0:
        x = pl[:, 1:]
        pw = np.asarray(cfg.pos_weight)
        logsig = -np.logaddexp(0, -x)
        log1m = -np.logaddexp(0, x)
        bce = -(pw * q * logsig + (1 - q) * log1m)
        da = max(adj.sum(), eps)
        jump = 0.5 * sum((adj * bce[..., j]).sum() / da for j in range(2))
    if cfg.lambda_delta > 0:
        dd = np.abs(dl[:, 1:] - dy)
        hub = np.where(dd < cfg.huber_delta, 0.5 * dd ** 2, cfg.huber_delta * (dd - 0.5 * cfg.huber_delta))
        wd = q * adj[..., None]
        delta = 0.5 * sum(((wd[..., j] * hub[..., j]).sum() / wd[..., j].sum()) if wd[..., j].sum() > 0 else 0.0
                          for j in range(2))
    corr = 0.0
    if cfg.lambda_corr > 0:
        wc = np.abs(yc) * s[..., None]
        cl = []
        for j in range(2):
            ww = wc[..., j]
            W = max(ww.sum(), eps)
            a = ytc[..., j] - (ww * ytc[..., j]).sum() / W
            bb = pred[..., j] - (ww * pred[..., j]).sum() / W
            cov = (ww * a * bb).sum()
            vp = (ww * bb * bb).sum()
            vy = (ww * a * a).sum()
            cl.append(1 - cov / (np.sqrt(vp * vy + eps) + eps))
        corr = 0.5 * (cl[0] + cl[1])
    total = level + cfg.lambda_jump * jump + cfg.lambda_delta * delta + cfg.lambda_corr * corr
    return dict(total=total, level=level, jump=jump, delta=delta, corr=corr)


def check3():
    Bn, T = 3, 700
    g = torch.Generator().manual_seed(3)
    Y = torch.randn(Bn, T, 2, generator=g) * 1.4 * (torch.rand(Bn, T, 2, generator=g) < 0.45)
    Y[0, 5, 0] = 3.5                                   # beyond the clip
    L = torch.randn(Bn, T, 2, generator=g) * 1.2
    L[1, 7, 1] = -4.0
    S = torch.rand(Bn, T, generator=g) < 0.6
    has = torch.tensor([True, False, True])
    s = NL.row_multiplier(S, has, 0.1)
    aux = torch.zeros(Bn, T, dtype=torch.bool)
    aux[:, 99:] = True
    pred0, pl0, dl0 = (torch.randn(Bn, T, 2, generator=g) for _ in range(3))
    cfgs = [("trainy/chunk", NL.LossCfg()), ("trainy/batch", NL.LossCfg(norm="batch")),
            ("ft_valid/batch", NL.LossCfg(w_floor=0.0, lambda_jump=0.0, lambda_delta=0.0, norm="batch")),
            ("ft_valid/chunk", NL.LossCfg(w_floor=0.0, lambda_jump=0.0, lambda_delta=0.0, norm="chunk")),
            ("wmse/chunk", NL.LossCfg(lambda_jump=0, lambda_delta=0, lambda_corr=0)),
            ("floor0_corr0.3_aux/batch", NL.LossCfg(w_floor=0.0, lambda_corr=0.3, norm="batch"))]
    n_bit = 0
    worst64, worst32 = 0.0, 0.0
    for name, cfg in cfgs:
        bws = NL.level_weight(Y, s, cfg.w_floor).sum(dim=(0, 1)) / 20 if cfg.norm == "batch" else None
        # --- alpha = 1: values and gradients bitwise
        ref_p = [t.clone().requires_grad_(True) for t in (pred0, pl0, dl0)]
        ref, rparts = NL.compute_loss(*ref_p, Y, s, cfg, bws, aux)
        ref.backward()
        rg = [t.grad.clone() if t.grad is not None else None for t in ref_p]
        for variant in ("None", "mix_alpha1", "clip(y)"):
            ps = [t.clone().requires_grad_(True) for t in (pred0, pl0, dl0)]
            yt = None if variant == "None" else (SL.mix_targets(Y, L, 1.0) if variant == "mix_alpha1" else Y.clamp(-2, 2))
            tot, parts = SL.compute_loss_soft(*ps, Y, yt, s, cfg, bws, aux)
            assert torch.equal(tot, ref), (name, variant, float(tot), float(ref))
            for k in ("level", "jump", "delta", "corr"):
                assert torch.equal(parts[k], rparts[k]), (name, variant, k)
            assert torch.equal(parts["hard_total"], ref.detach())
            tot.backward()
            for a_, b_ in zip(ps, rg):
                assert (a_.grad is None and b_ is None) or torch.equal(a_.grad, b_), (name, variant, "grad")
            n_bit += 1
        # --- alpha < 1: float64 numpy reference
        for alpha in (0.0, 0.2, 0.7):
            for dt in (torch.float64, torch.float32):
                args = [t.to(dt) for t in (pred0, pl0, dl0)]
                Yd, Ld, sd = Y.to(dt), L.to(dt), s.to(dt)
                bwd = bws.to(dt) if bws is not None else None
                yt = SL.mix_targets(Yd, Ld, alpha)
                tot, parts = SL.compute_loss_soft(*args, Yd, yt, sd, cfg, bwd, aux)
                yt_np = alpha * np.clip(Y.double().numpy(), -2, 2) + (1 - alpha) * np.clip(L.double().numpy(), -2, 2)
                r = _np_loss(pred0, pl0, dl0, Y.numpy(), yt_np, s.numpy(), cfg, None if bws is None else bws.numpy(), aux.numpy())
                for k in ("total", "level", "jump", "delta", "corr"):
                    v = float(tot) if k == "total" else float(parts[k])
                    e = abs(v - r[k]) / max(1.0, abs(r[k]))
                    if dt == torch.float64:
                        worst64 = max(worst64, e)
                    else:
                        worst32 = max(worst32, e)
                # hard parts with a soft target == NL.compute_loss on the hard label
                href, hp = NL.compute_loss(*args, Yd, sd, cfg, bwd, aux)
                assert torch.equal(parts["hard_total"], href) and torch.equal(parts["hard_level"], hp["level"])
                if alpha < 1 and cfg.lambda_corr > 0:
                    assert not torch.equal(tot, href)
    assert worst64 < 1e-10 and worst32 < 2e-5, (worst64, worst32)
    say(f"  [3] alpha=1 (y_tgt None / mix_targets(alpha=1) / clip(y)) == NL.compute_loss bitwise in total, parts and "
        f"d/d(pred, p_logits, delta) for {len(cfgs)} configs ({n_bit} cases, norm chunk + batch); alpha in {{0, 0.2, 0.7}}"
        f" vs float64 numpy reference: max rel err {worst64:.1e} (float64 torch), {worst32:.1e} (float32 torch)")
    RESULTS[3] = f"alpha=1 bitwise (values+grads, chunk+batch); alpha<1 vs float64 ref {worst64:.1e} / fp32 {worst32:.1e}"


# ----------------------------------------------------------------------------------------------- 4 + 6
def _tiny_model(seed=11, layers=1):
    torch.manual_seed(seed)
    return NL.ResConnectomeAuxiliaryGRU(hidden_dim=32, head_dim=16, n_layers=layers)


def _fake_labels(d: Path, fr: FakeReader, seed=4):
    rng = np.random.default_rng(seed)
    out = {}
    for kind in ("train", "valid"):
        n = fr.n[kind]
        rows = {g: (0.5 * fr.read(kind, g)[1] + 0.3 * rng.standard_normal((SEQ, 2))).astype(np.float16) for g in range(n)}
        out[kind] = make_label_file(d / f"{kind}_lab.npy", kind, n, rows,
                                    producers=[dict(id="fake", trained_on_valid=[])])
    return SL.LabelSource({k: [(p, 1.0)] for k, p in out.items()}, expected_n=dict(fr.n))


def _run(kind: str, root: Path, model, fr, items, cfg, lcfg, labels=None, alpha=1.0, seed=7, export_rec=None):
    """one CPU training run; returns (per-step losses, model, history, run)."""
    steps = []
    orig = TL.optimizer_step

    def rec_step(loss, *a, **k):
        steps.append(float(loss))
        return orig(loss, *a, **k)
    TL.optimizer_step = rec_step
    orig_exp = TL.export_final
    if export_rec is not None:
        TL.export_final = export_rec
    NL.seed_everything(seed)
    try:
        with silent():
            run = NL.RunDir(f"{kind}", root)
            if kind == "fit":
                hist, exp, dig = TL.fit(run, model, torch.device("cpu"), fr, items, [0], lcfg, cfg, None, False, None,
                                        dict(script="test"))
            else:
                hist, exp, dig = SL.fit_soft(run, model, torch.device("cpu"), fr, items, [0], lcfg, cfg, None, False,
                                             None, dict(script="test"), labels=labels, alpha=alpha)
    finally:
        TL.optimizer_step = orig
        TL.export_final = orig_exp
        TL.FORWARD_ONLY = False
    return steps, model, hist, run


def check4(root: Path):
    d = root / "check4"
    d.mkdir()
    fr = FakeReader(n_train=3, n_valid=3)
    labels = _fake_labels(d, fr)
    items = [("valid", 1), ("train", 0), ("valid", 2), ("train", 1)]
    rows = []
    for name, lcfg, u in (("trainy/chunk (aux on)", NL.LossCfg(), None),
                          ("ft_valid/batch (u=0.1)", NL.LossCfg(w_floor=0.0, lambda_jump=0.0, lambda_delta=0.0,
                                                                norm="batch"), 0.1)):
        cfg = TL.TrainCfg(epochs=1, batch=2, chunk=1000, lr=1e-3, amp=False, seed=7, u=u, prefetch=1, eval_batch=2,
                          save_oof=False, export=False, max_batches=1, log_every=1)
        m0 = _tiny_model()
        init = copy.deepcopy(m0.state_dict())
        s_fit, m_fit, h_fit, _r = _run("fit", d, m0, fr, items, cfg, lcfg)
        m1 = _tiny_model()
        m1.load_state_dict(init)
        s_soft, m_soft, h_soft, run_soft = _run("soft", d, m1, fr, items, cfg, lcfg, labels, alpha=1.0)
        assert len(s_fit) == 20 and s_fit == s_soft, (s_fit[:3], s_soft[:3])
        sd_a, sd_b = m_fit.state_dict(), m_soft.state_dict()
        assert all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
        ck_a = torch.load(next((_r.path / "checkpoints").glob("*.pt")), weights_only=False)
        ck_b = torch.load(next((run_soft.path / "checkpoints").glob("*.pt")), weights_only=False)
        assert all(torch.equal(x, y) for x, y in zip(ck_a["ema_state_dict"]["shadow"], ck_b["ema_state_dict"]["shadow"]))
        assert h_fit[0]["wp"] == h_soft[0]["wp"] and h_fit[0]["train_loss"]["total"] == h_soft[0]["train_loss"]["total"]
        m2 = _tiny_model()
        m2.load_state_dict(init)
        s_half, _m, h_half, _r2 = _run("soft", d, m2, fr, items, cfg, lcfg, labels, alpha=0.5)
        assert s_half[0] != s_fit[0]
        rows.append(f"{name}: 20 steps, losses identical (step0 {s_fit[0]:.6f}, step19 {s_fit[-1]:.6f}), params + EMA "
                    f"identical, eval WP {h_fit[0]['wp']:.6f} == {h_soft[0]['wp']:.6f}; alpha=0.5 step0 {s_half[0]:.6f}")
        STATE.setdefault("soft_runs", []).append(run_soft.path)
    labels.close()
    for r in rows:
        say(f"  [4] {r}")
    RESULTS[4] = "fit_soft(alpha=1) == trainloop.fit: per-step losses, params, EMA, eval WP identical (2 configs)"


def check6(root: Path):
    run_dir = STATE["soft_runs"][0]
    ck_path = run_dir / "checkpoints" / "epoch001.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    fresh = NL.ResConnectomeAuxiliaryGRU(**ck["arch"])
    assert set(ck["model_state_dict"]) == set(fresh.state_dict())
    fresh.load_state_dict(ck["model_state_dict"], strict=True)
    m_raw, _c, meta_r = NL.load_checkpoint(ck_path, weights="raw")
    m_ema, _c, meta_e = NL.load_checkpoint(ck_path, weights="ema")
    assert type(m_raw) is NL.ResConnectomeAuxiliaryGRU and meta_e["weights_used"] == "ema"
    opt, _p, info = TL.build_optimizer(m_raw, TL.TrainCfg(lr=1e-4), torch.device("cpu"), ck, True, lambda *a: None)
    assert info["loaded_optimizer_state"]
    # d y_t / d x_{t+k} = 0 (raw x -> features -> model), d y_t / d x_{<=t} != 0
    m_raw.eval()
    X = torch.randn(1, 300, 112, dtype=torch.float32, requires_grad=True)
    feats = NL.model_inputs(X, m_raw.input_variant)
    y, _p2, _d, _h = m_raw.forward_seq(feats, m_raw.zero_hidden(1, "cpu"))
    t = 150
    gX, = torch.autograd.grad(y[0, t].sum(), X)
    fut = float(gX[0, t + 1:].abs().max())
    past = float(gX[0, : t + 1].abs().max())
    assert fut == 0.0 and past > 0
    # export path: fit_soft and trainloop.fit hand the same student to the same trainloop.export_final
    calls = []

    def rec(run, model, ema, reader, cfg, device, probe_group, log, *a, **k):
        m = copy.deepcopy(model)
        ema.apply_to(m)
        calls.append((type(model), {kk: v.clone() for kk, v in m.state_dict().items()}, probe_group))
        return dict(recorded=True)
    d = root / "check6"
    d.mkdir()
    fr = FakeReader(n_train=3, n_valid=3)
    labels = _fake_labels(d, fr)
    cfg = TL.TrainCfg(epochs=1, batch=2, chunk=1000, amp=False, seed=7, prefetch=1, eval_batch=2, save_oof=False,
                      export=True, max_batches=1, dry_run=True)
    items = [("valid", 1), ("train", 0)]
    m0 = _tiny_model()
    init = copy.deepcopy(m0.state_dict())
    _run("fit", d, m0, fr, items, cfg, NL.LossCfg(), export_rec=rec)
    m1 = _tiny_model()
    m1.load_state_dict(init)
    _run("soft", d, m1, fr, items, cfg, NL.LossCfg(), labels, alpha=0.0, export_rec=rec)
    labels.close()
    assert len(calls) == 2 and calls[0][0] is calls[1][0] is NL.ResConnectomeAuxiliaryGRU
    assert all(torch.equal(calls[0][1][k], calls[1][1][k]) for k in calls[0][1]) and calls[0][2] == calls[1][2]
    import inspect
    src = inspect.getsource(SL.fit_soft)
    assert "TL.export_final(run, model, ema, reader, cfg, device, probe_group=int(eval_groups[0]), log=log)" in src
    say(f"  [6] checkpoint {ck_path.name}: {len(ck['model_state_dict'])} tensors == NL.ResConnectomeAuxiliaryGRU keys, "
        f"strict load OK, NL.load_checkpoint raw+EMA OK, ft_valid optimizer-state path OK; dy_t/dx_(t+k) max "
        f"{fut:.1e} (past {past:.2e}); fit_soft(alpha=0, dry) and trainloop.fit call trainloop.export_final with the "
        f"same NL class and identical EMA weights")
    RESULTS[6] = "unchanged NL class, strict load, causal (future grad 0), same export_final call as the control"


# ----------------------------------------------------------------------------------------------- 5
def check5(root: Path):
    fr, K, fold, H, fmd5 = FC.load_fold_file(FC.DEFAULT_FOLD_FILE)
    Hs = set(H)
    R = [g for g in range(NL.N_VALID) if g not in Hs]
    cover = np.zeros(NL.N_VALID, int)
    sizes = []
    splits = {}
    for i in range(K):
        T, L = FC.fold_split(fold, H, i)
        assert not set(T) & set(L) and not set(T) & Hs and not set(L) & Hs and sorted(T + L) == R
        cover[L] += 1
        sizes.append((len(T), len(L)))
        splits[i] = (T, L)
    assert (cover[R] == 1).all() and (cover[H] == 0).all()
    # synthetic fold files -> assemble
    d = root / "xfit"
    d.mkdir()
    val = lambda g: np.full((SEQ, 2), ((g % 251) - 125) / 64.0, np.float16)     # noqa: E731
    metas = {}
    for i in range(K):
        T, L = splits[i]
        fw = FC.FoldWriter(d, i, L)
        for g in L:
            fw.write(g, val(g))
        metas[i] = fw.finish(dict(fold=i, K=K, fold_assign_md5=fmd5, H=list(H), trained_on_valid=T,
                                  init_trained_on_valid=[], init=dict(student="synthetic"),
                                  fold_model=dict(student_ckpt=f"synthetic_f{i}.pt", student_md5="x",
                                                  teacher_ckpt=f"synthetic_t{i}.pt", teacher_md5="y"),
                                  dry_run=False, wp_official=None))
    with silent():
        side = FC.assemble(d, FC.DEFAULT_FOLD_FILE)
    mask = np.load(d / "valid_la_xfit_mask.npy")
    prod = np.load(d / "valid_la_xfit_producer.npy")
    assert (mask[R] == 1).all() and (mask[H] == 0).all()
    assert all(int(prod[g]) == int(fold[g]) for g in R) and (prod[H] == -1).all()
    lf = SL.LabelFile(d / "valid_la_xfit.npy", "valid")
    for g in R[::7] + [R[-1]]:
        assert np.array_equal(lf.read(g), val(g)), g
    assert all(np.isnan(lf.read(g).astype(np.float32)).all() for g in H)
    lf.close()
    try:
        FC.assemble(d, FC.DEFAULT_FOLD_FILE)
        raise AssertionError("assemble overwrote")
    except FileExistsError:
        pass
    # tampered fold records must be refused
    def bad(fn, label):
        m = copy.deepcopy(metas)
        fn(m)
        try:
            FC.validate_fold_metas(m, fold, H, K, fmd5)
        except AssertionError as e:
            return f"{label}: refused ({str(e)[:60]})"
        raise AssertionError(f"tampered case not refused: {label}")
    neg = [bad(lambda m: m[2]["trained_on_valid"].append(H[0]), "fold model trained on H"),
           bad(lambda m: m[1]["groups"].append(splits[0][1][0]), "label of another fold / double coverage"),
           bad(lambda m: m.pop(3), "missing fold"),
           bad(lambda m: m[0]["groups"].pop(), "R sequence without label"),
           bad(lambda m: m[4]["trained_on_valid"].append(splits[4][1][0]), "fold model trained on its label seq"),
           bad(lambda m: m[0].__setitem__("init_trained_on_valid", None), "init provenance unknown"),
           bad(lambda m: m[3]["init"].update(student_md5="bbbbbbbbbbbb"), "fold 3 from another init pair"),
           bad(lambda m: m[4].__setitem__("cfg", dict(train=dict(epochs=1))), "fold 4 with another fine-tune config")]
    assert not list(d.glob("*.partial.npy")), "FoldWriter left a partial file"
    # accepted: an explicit allow_mixed_init, and folds differing only in operational settings
    m_mixed = copy.deepcopy(metas)
    m_mixed[3]["init"]["student_md5"] = "bbbbbbbbbbbb"
    FC.validate_fold_metas(m_mixed, fold, H, K, fmd5, allow_mixed_init=True)
    m_op = copy.deepcopy(metas)
    for i in range(K):
        m_op[i]["cfg"] = dict(train=dict(epochs=6, lr=2e-4, prefetch=2, eval_batch=32),
                              cola=dict(teacher_lr=1e-3, graph_teacher=True))
    m_op[2]["cfg"]["train"]["prefetch"] = 4
    m_op[2]["cfg"]["cola"]["graph_teacher"] = False
    FC.validate_fold_metas(m_op, fold, H, K, fmd5)
    m_op[2]["cfg"]["train"]["lr"] = 1e-3
    try:
        FC.validate_fold_metas(m_op, fold, H, K, fmd5)
        raise AssertionError("fold with another lr accepted")
    except AssertionError as e:
        assert "differ" in str(e), e
    # check_training_labels / ft_distill on the assembled file
    xf = d / "valid_la_xfit.npy"
    STATE["xfit"] = xf
    lab = SL.LabelSource({"valid": [(xf, 1.0)]})
    with silent():
        ok = SL.check_training_labels(lab, [("valid", g) for g in R], H, log=print)
    refusals = []

    def refuse(items, ev, label, ls=lab):
        try:
            with silent():
                SL.check_training_labels(ls, items, ev, log=print)
        except SystemExit as e:
            refusals.append(f"{label}: {str(e)[:70]}")
            return
        raise AssertionError(f"not refused: {label}")
    refuse([("valid", g) for g in range(NL.N_VALID)], H, "--final (H labels missing)")
    T0_, L0_ = splits[0]
    refuse([("valid", g) for g in T0_], [g for g in range(NL.N_VALID) if fold[g] == 0], "K-fold eval fold 0 (eval leak)")
    lab.parts["valid"][0][0]._tv[1] = frozenset(set(splits[1][0]) | {splits[1][1][0]})
    refuse([("valid", splits[1][1][0])], H, "producer trained on the sequence (not cross-fitted)")
    lab.close()
    # check-1 write_labels files: causal (T0, train-only) accepted on its covered groups; LA (teacher of unknown
    # provenance) refused; R coverage missing refused
    out = STATE["labels_dir"]
    lc = SL.LabelSource({"valid": [(out / "valid_causal_mean.npy", 1.0)]})
    la = SL.LabelSource({"valid": [(out / "valid_la.npy", 1.0)]})
    vR = [g for g in STATE["vg"] if g not in Hs]
    with silent():
        SL.check_training_labels(lc, [("valid", g) for g in vR], H, log=print)
    refuse([("valid", g) for g in vR], H, "unknown-provenance teacher", la)
    refuse([("valid", g) for g in R[:5]], H, "groups not covered (NaN)", lc)
    lc.close()
    la.close()
    # non-finite inside a covered row
    dd = root / "check5_nan"
    dd.mkdir()
    rows = {g: np.zeros((SEQ, 2), np.float16) for g in range(4)}
    rows[2][500, 1] = np.inf
    rows[3][7, 0] = np.nan
    nf = make_label_file(dd / "nan.npy", "valid", 9, rows, producers=[dict(id="p", trained_on_valid=[])])
    ln = SL.LabelSource({"valid": [(nf, 1.0)]}, expected_n={"valid": 9})
    refuse([("valid", 2), ("valid", 3)], [8], "inf / NaN inside covered rows", ln)
    ln.close()
    # the real ft_distill CLI refuses (--final, xfit labels): exits in the label check, before any training
    try:
        with silent():
            FD.main(["--init", str(T0_CKPT), "--final", "--labels", str(xf), "--alpha", "0.2", "--dry-run",
                     "--no-export", "--runs-root", str(root / "ftd_refuse_runs")])
        raise AssertionError("ft_distill --final was not refused")
    except SystemExit as e:
        refusals.append(f"ft_distill.py --final CLI: {str(e)[:70]}")
    say(f"  [5] chain folds: (|T_i|, |L_i|) = {sizes}; disjoint, H in none, L_i cover R ({len(R)}) exactly once")
    say(f"  [5] assemble (synthetic): {side['n_labelled']} R rows placed at g with producer = fold[g], H {len(H)} rows "
        f"NaN, mask/producer exact, refuses overwrite")
    for n in neg:
        say(f"  [5] assemble negative -- {n}")
    say("  [5] assemble gate accepts mixed init only with allow_mixed_init, and folds differing only in operational "
        "settings (prefetch, graph_teacher); a different lr is refused")
    say(f"  [5] check_training_labels on xfit for --fold H (R={len(R)} seqs): OK ({ok['n_scanned']} rows scanned)")
    for r in refusals:
        say(f"  [5] refused -- {r}")
    RESULTS[5] = (f"folds disjoint / H-free / R covered once; assemble +1/-{len(neg)}; {len(refusals)} refusal cases "
                  f"incl. the ft_distill CLI")


# ----------------------------------------------------------------------------------------------- 5b
class _Stop(Exception):
    pass


def _fake_run(root: Path, name: str, config: dict, split: dict = None, payload=None, ckpt="epoch001.pt") -> Path:
    """run dir with config.json (+ split.json) and a checkpoint file (valid_provenance only reads the records)."""
    d = root / name
    (d / "checkpoints").mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(config), encoding="utf-8")
    if split is not None:
        (d / "split.json").write_text(json.dumps(split), encoding="utf-8")
    p = d / "checkpoints" / ckpt
    torch.save(payload if payload is not None else {}, p)
    return p


def _newest(root: Path, name: str) -> Path:
    return max(root.glob(name + "_*"), key=lambda p: p.stat().st_mtime)


def check5b(root: Path):
    """--resume provenance (review finding: train_distill / ft_distill left the resume checkpoint's valid training
    set out of their records, so a resumed run's checkpoints -- and labels written from them -- looked cleaner than
    they are). The CLIs run in-process up to the training call (no data read, nothing trained)."""
    d = root / "check5b"
    d.mkdir()
    H = NL.heldout_groups()
    R = [g for g in range(NL.N_VALID) if g not in set(H)]
    par_valid = sorted([R[5], R[9], H[0]])       # a parent that trained on 2 R sequences and an H (= eval) sequence
    P = _fake_run(d, "parent_member", dict(argv=["train_member.py"], args=dict(resume=None, no_include_valid=False)),
                  dict(items=[["train", 0]] + [["valid", g] for g in par_valid]))
    assert SL.valid_provenance(P) == par_valid
    # records of the soft-label scripts: followed through 'parents', or (records without that key, as written before
    # the fix) through args.resume / args.init; an unresolvable parent makes the provenance unknown
    old = _fake_run(d, "old_record", dict(argv=["train_distill.py"], args=dict(resume=str(P)),
                                          valid_provenance=dict(trained_on_valid=[])))
    new = _fake_run(d, "new_record", dict(argv=["x.py"], args={},
                                          valid_provenance=dict(trained_on_valid=[R[1]], parents=[str(P)])))
    unk = _fake_run(d, "unknown_parent", dict(argv=["x.py"], args={},
                                              valid_provenance=dict(trained_on_valid=[], parents=[str(d / "gone.pt")])))
    chain = _fake_run(d, "ftvalid_child", dict(argv=["ft_valid.py"], args=dict(init=str(old))),
                      dict(train_groups=[R[2]]))
    assert SL.valid_provenance(old) == par_valid
    assert SL.valid_provenance(new) == sorted(par_valid + [R[1]])
    assert SL.valid_provenance(unk) is None
    assert SL.valid_provenance(chain) == sorted(par_valid + [R[2]])
    assert SL.provenance_union([1], None) is None and SL.provenance_union([3, 1], [1, 2]) == [1, 2, 3]

    import train_distill as TD
    fr = FakeReader(n_train=3, n_valid=NL.N_VALID)
    rows = {g: np.zeros((SEQ, 2), np.float16) for g in range(3)}
    tl = make_label_file(d / "train_lab.npy", "train", 3, rows, producers=[dict(id="t", trained_on_valid=[])])
    captured = {}

    def stop_fit(*a, **k):
        captured.clear()
        captured.update(k)
        raise _Stop()
    saved = (NL.SeqReader, SL.fit_soft, SL.N_KIND["train"])
    recs = {}
    try:
        NL.SeqReader = lambda: fr
        SL.fit_soft = stop_fit
        SL.N_KIND["train"] = 3
        for tag, extra in (("td_resume", ["--resume", str(P)]), ("td_plain", [])):
            try:
                with silent():
                    TD.main(["--dry-run", "--no-include-valid", "--batch", "32", "--seed", "42", "--alpha", "1.0",
                             "--w-la", "0", "--labels-causal", str(tl), "--no-export", "--base-cache", "none",
                             "--runs-root", str(d / "runs"), "--name", tag] + extra)
                raise AssertionError("fit_soft was not reached")
            except _Stop:
                pass
            run = _newest(d / "runs", tag)
            vp = json.loads((run / "config.json").read_text(encoding="utf-8"))["valid_provenance"]
            (run / "checkpoints").mkdir(exist_ok=True)
            ck = run / "checkpoints" / "epoch001.pt"            # what fit_soft would save in this run
            torch.save({}, ck)
            recs[tag] = (vp, SL.valid_provenance(ck), captured["ckpt_extra"]["eval_flags"]["eval_in_sample"])
        # ft_distill --fold H with --resume of that parent (stopped when it creates the reader, after its records)
        NL.SeqReader = lambda: (_ for _ in ()).throw(_Stop())
        try:
            with silent():
                FD.main(["--init", str(T0_CKPT), "--fold", "H", "--dry-run", "--lr", "1e-4", "--labels",
                         str(STATE["xfit"]), "--alpha", "0.2", "--resume", str(P), "--no-export", "--base-cache",
                         "none", "--runs-root", str(d / "runs"), "--name", "ftd_resume"])
            raise AssertionError("ft_distill did not reach the reader")
        except _Stop:
            pass
    finally:
        NL.SeqReader, SL.fit_soft, SL.N_KIND["train"] = saved
    vp, saved_prov, in_sample = recs["td_resume"]
    assert vp["trained_on_valid"] == par_valid, vp
    assert vp["parents"] == [str(P.resolve())] and saved_prov == par_valid and in_sample is True
    vp0, saved0, in0 = recs["td_plain"]
    assert vp0["trained_on_valid"] == [] and vp0["parents"] == [] and saved0 == [] and in0 is False
    frun = _newest(d / "runs", "ftd_resume")
    fvp = json.loads((frun / "config.json").read_text(encoding="utf-8"))["valid_provenance"]
    assert set(par_valid) <= set(fvp["trained_on_valid"]) and H[0] in fvp["trained_on_valid"]
    assert fvp["parents"] == [str(T0_CKPT.resolve()), str(P.resolve())]
    flog = (frun / "log.txt").read_text(encoding="utf-8")
    assert "eval is in-sample" in flog
    say(f"  [5b] valid_provenance follows recorded parents and (older records) args.resume/args.init; unknown parent "
        f"-> None; ft_valid chain through such a record OK")
    say(f"  [5b] train_distill --resume <parent trained on {par_valid}>: config trained_on_valid {vp['trained_on_valid']}"
        f", parents recorded, a checkpoint of the run reads back {saved_prov}, eval flagged in-sample (parent saw "
        f"H[0]); without --resume: [] / not in-sample")
    say(f"  [5b] ft_distill --fold H --resume <same parent>: trained_on_valid has all {len(par_valid)} parent groups "
        f"(incl. H[0]; {len(fvp['trained_on_valid'])} in total), parents [T0, parent], in-sample warning logged")
    RESULTS["5b"] = ("--resume provenance recorded by train_distill/ft_distill (and followed by valid_provenance for "
                     "older records)")


# ----------------------------------------------------------------------------------------------- 5c
class _Crash(Exception):
    pass


def check5c(root: Path):
    """ft_cola restartability (review findings): fold files are written as .partial and renamed when complete, so a
    crash during the label pass leaves no file that blocks the rerun; --resume continues a fold (resuming the final
    epoch writes the labels from the saved pair); a --dry-run without --labels-dir writes inside its run dir.
    FakeReader data, tiny CPU models, forward only."""
    import gc
    d = root / "check5c"
    d.mkdir()
    fr_, K, fold, H, fmd5 = FC.load_fold_file(FC.DEFAULT_FOLD_FILE)
    T1, L1 = FC.fold_split(fold, H, 1)
    torch.manual_seed(13)
    m = NL.ResConnectomeAuxiliaryGRU(hidden_dim=32, head_dim=16, n_layers=1)
    tch = C.build_teacher(m, C.ColaCfg(), 13)
    init = _fake_run(d, "cola_init", dict(argv=["train_cola.py"], args=dict(no_include_valid=True, resume=None)),
                     payload=dict(model_state_dict=m.state_dict(), ema_state_dict=NL.ModelEMA(m).state_dict(),
                                  arch=m.arch(), epoch=1))
    torch.save(dict(epoch=1, cola_cfg=asdict(C.ColaCfg()), teacher_arch=tch.arch(), teacher_state_dict=tch.state_dict()),
               init.parent / "teacher_epoch001.pt")
    assert SL.valid_provenance(init) == []
    fake = FakeReader(n_train=2, n_valid=NL.N_VALID, seed=5)
    real_xfit = FC.DEFAULT_LABELS_DIR
    existed = real_xfit.exists()
    runs = d / "runs"
    common = ["--init", str(init), "--fold", "1", "--dry-run", "--device", "cpu", "--label-batch", "1", "--no-amp",
              "--runs-root", str(runs)]
    saved = (NL.SeqReader, WL.stream_batches)
    orig_sb = WL.stream_batches

    def crashing(reader, kind, groups, causal, la, batch, chunk, on_batch, log=print):
        def ob(*a):
            on_batch(*a)
            raise _Crash()
        return orig_sb(reader, kind, groups, causal, la, batch, chunk, ob, log)
    refusals = []
    try:
        NL.SeqReader = lambda: fake
        # (1) crash after the first label batch
        WL.stream_batches = crashing
        try:
            with silent():
                FC.main(common + ["--name", "f1_crash"])
            raise AssertionError("no crash")
        except _Crash:
            pass
        WL.stream_batches = orig_sb
        gc.collect()                                    # a real crash ends the process (closes the file handle)
        run1 = _newest(runs, "f1_crash")
        lab1 = run1 / "labels"
        left = sorted(p.name for p in lab1.iterdir())
        assert left == ["valid_la_fold1.partial.npy"], left
        assert real_xfit.exists() == existed, "a dry run wrote into the real labels dir"
        # (2) the saved fold pair, perturbed (a stand-in for fine-tuned weights), resumed at its final epoch into the
        #     same labels dir: the partial file is replaced, the labels come from the resumed pair
        ck1, tk1 = run1 / "checkpoints" / "epoch001.pt", run1 / "checkpoints" / "teacher_epoch001.pt"
        g = torch.Generator().manual_seed(1)
        ck = torch.load(ck1, weights_only=False)
        ck["model_state_dict"] = {k: v + 0.05 * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                                  for k, v in ck["model_state_dict"].items()}
        torch.save(ck, ck1)
        tk = torch.load(tk1, weights_only=False)
        tk["teacher_state_dict"] = {k: v + 0.05 * torch.randn(v.shape, generator=g) if v.is_floating_point() else v
                                    for k, v in tk["teacher_state_dict"].items()}
        torch.save(tk, tk1)
        with silent():
            fm = FC.main(common + ["--name", "f1_resume", "--resume", str(ck1), "--labels-dir", str(lab1)])
        assert sorted(p.name for p in lab1.iterdir()) == ["valid_la_fold1.json", "valid_la_fold1.npy"]
        assert Path(fm["fold_model"]["student_ckpt"]) == ck1.resolve() and fm["resumed_from"]["epoch"] == 1
        assert fm["trained_on_valid"] == T1[:2] and fm["groups"] == L1[:2] and fm["dry_run"] is True
        mR, _c, _m = NL.load_checkpoint(ck1, weights="raw")
        tR, _tk = WL.load_cotteacher(tk1)
        PT, _ps, _y, _mm = C.predict_teacher_groups(mR, tR, fake, fm["groups"], "valid", batch=2, device="cpu")
        m0, _c, _m = NL.load_checkpoint(init, weights="raw")
        P0, _ps, _y, _mm = C.predict_teacher_groups(m0, tch, fake, fm["groups"], "valid", batch=2, device="cpu")
        Lf = np.load(lab1 / "valid_la_fold1.npy").astype(np.float32)
        ulp = float((np.abs(Lf - PT) / np.maximum(fp16_ulp(PT), 1e-6)).max())
        assert ulp <= 1.0 and float(np.abs(Lf - P0).max()) > 1e-2, ulp
        run2 = _newest(runs, "f1_resume")
        assert SL.valid_provenance(ck1) == T1[:2]
        # (3) refusals: the completed fold again; --resume from another fold; --resume whose chain saw a label seq
        def refuse(argv, label):
            try:
                with silent():
                    FC.main(argv)
            except SystemExit as e:
                msg = str(e)
                refusals.append(f"{label}: ...{msg[msg.find('refus') - 1:][:110]}" if "refus" in msg else
                                f"{label}: {msg[-110:]}")
                return
            raise AssertionError(f"not refused: {label}")
        refuse(common + ["--name", "f1_again", "--labels-dir", str(lab1)], "fold already labelled")
        refuse(["--init", str(init), "--fold", "2", "--dry-run", "--device", "cpu", "--runs-root", str(runs),
                "--name", "f2_res", "--resume", str(ck1)], "--resume from another fold")
        bad_run = d / "tampered"
        shutil.copytree(run1, bad_run, ignore=shutil.ignore_patterns("labels"))
        cfg = json.loads((bad_run / "config.json").read_text(encoding="utf-8"))
        cfg["valid_provenance"]["trained_on_valid"].append(L1[0])
        (bad_run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        refuse(common + ["--name", "f1_bad", "--resume", str(bad_run / "checkpoints" / "epoch001.pt")],
               "--resume whose chain trained on a label-fold sequence")
        a = FC.parse(["--init", str(init), "--fold", "0", "--dry-run"])
        assert a.labels_dir is None
    finally:
        NL.SeqReader, WL.stream_batches = saved
        TL.FORWARD_ONLY = False
    assert real_xfit.exists() == existed
    say(f"  [5c] crash after the first label batch -> only {left} (in <run>/labels: dry default, real labels dir "
        f"untouched); --resume of the (perturbed) fold-final pair into that dir: partial replaced, fold files complete,"
        f" fold_model = resumed pair, trained_on_valid = T_1[:2], labels == that pair's predict_teacher_groups "
        f"({ulp:.2f} fp16 ulp) and != the init pair's; {run2.name}")
    for r in refusals:
        say(f"  [5c] refused -- {r}")
    RESULTS["5c"] = "ft_cola: crash-safe fold files, --resume (labels-only at the final epoch), dry default dir, refusals"


# ----------------------------------------------------------------------------------------------- 7
def check7(root: Path):
    d = root / "check7"
    d.mkdir()
    rng = np.random.default_rng(7)
    n = 9
    c = {g: (rng.standard_normal((SEQ, 2)) * 3).astype(np.float16) for g in range(n)}
    la = {g: (rng.standard_normal((SEQ, 2)) * 3).astype(np.float16) for g in range(n)}
    c[4][0, 0] = np.float16(65504.0)                  # fp16 max survives the mix
    la[6][100, 1] = np.nan
    c[7][3, 0] = np.inf
    pc = make_label_file(d / "c.npy", "valid", n, c)
    pl = make_label_file(d / "la.npy", "valid", n, la)
    worst, n_bit = 0.0, 0
    for w in (0.0, 0.25, 0.5, 1.0):
        ls = SL.LabelSource.mixed("valid", pc, pl, w, expected_n={"valid": n})
        assert len(ls.parts["valid"]) == (1 if w in (0.0, 1.0) else 2)
        for g in (0, 1, 4, 8):
            got = ls.get("valid", g)
            ref32 = (np.float32(1.0 - w) * c[g].astype(np.float32)) if w < 1 else None
            if w > 0:
                t = np.float32(w) * la[g].astype(np.float32)
                ref32 = t if ref32 is None else ref32 + t
            assert np.array_equal(got, ref32)
            n_bit += 1
            ref64 = (1 - w) * c[g].astype(np.float64) + w * la[g].astype(np.float64)
            worst = max(worst, float((np.abs(got - ref64) / np.maximum(1.0, np.abs(ref64))).max()))
        guards = []
        for g in (6, 7):
            if (g == 6 and w == 0.0) or (g == 7 and w == 1.0):
                assert np.isfinite(ls.get("valid", g)).all()       # the bad file has weight 0 -> not read
                continue
            try:
                ls.get("valid", g)
                raise AssertionError("non-finite label not caught")
            except SL.NonFiniteLabel:
                guards.append(g)
        if w == 0.5:
            try:
                ls.batch([("valid", 1), ("valid", 6)])
                raise AssertionError("batch guard")
            except SL.NonFiniteLabel:
                pass
            try:
                for _b in SL.SoftBatchLoader(FakeReader(n_valid=9), [("valid", 1), ("valid", 7)], 2, ls):
                    pass
                raise AssertionError("loader guard")
            except SL.NonFiniteLabel:
                pass
            mixed_guard = guards
        ls.close()
    try:
        SL.LabelSource.mixed("valid", pc, None, 0.5)
        raise AssertionError("missing la file accepted")
    except ValueError:
        pass
    # real files from check 1: 0.5*causal_mean + 0.5*la vs memmaps
    out = STATE["labels_dir"]
    lr = SL.LabelSource.mixed("valid", out / "valid_causal_mean.npy", out / "valid_la.npy", 0.5)
    mc, ml = np.load(out / "valid_causal_mean.npy", mmap_mode="r"), np.load(out / "valid_la.npy", mmap_mode="r")
    for g in STATE["vg"]:
        ref = np.float32(0.5) * np.asarray(mc[g]).astype(np.float32) + np.float32(0.5) * np.asarray(ml[g]).astype(np.float32)
        assert np.array_equal(lr.get("valid", g), ref)
    del mc, ml
    lr.close()
    assert worst < 1e-6
    say(f"  [7] (1-w)*causal + w*la for w in {{0, .25, .5, 1}}: {n_bit} rows == float32 formula bitwise, max rel err vs "
        f"float64 {worst:.1e}; zero-weight files dropped (a NaN file at weight 0 is never read); NaN (g6) / inf (g7) "
        f"raise in get, batch, SoftBatchLoader (w=0.5 caught {mixed_guard}); missing file refused; real check-1 files "
        f"mixed 0.5/0.5 == memmap formula")
    RESULTS[7] = f"mix exact (fp32 bitwise, {worst:.1e} vs float64), NaN/inf guard in get/batch/loader"


# ----------------------------------------------------------------------------------------------- main
def main():
    base = os.environ.get("SOFTLABELS_TEST_DIR")
    if base:
        root = Path(base) / ("t_" + _dt.datetime.now().strftime("%Y%m%d_%H%M%S"))
        root.mkdir(parents=True)
    else:
        root = Path(tempfile.mkdtemp(prefix="softlabels_test_"))
    say(f"torch {torch.__version__}; test root {root}; real-data device {DEV}; T0 {T0_CKPT}")
    keep = bool(base)
    t_all = time.time()
    try:
        for i, fn in ((1, lambda: check1(root)), ("1b", lambda: check1b(root)), (2, lambda: check2(root)), (3, check3),
                      (4, lambda: check4(root)),
                      (5, lambda: check5(root)), ("5b", lambda: check5b(root)), ("5c", lambda: check5c(root)),
                      (6, lambda: check6(root)), (7, lambda: check7(root))):
            t = time.time()
            say(f"check {i}:")
            fn()
            say(f"  -> PASS ({time.time() - t:.0f}s, rss {NL.rss_gb():.2f}GB)")
    finally:
        if not keep:
            shutil.rmtree(root, ignore_errors=True)
        else:                                          # drop the big synthetic files, keep the check-1 labels
            for p in (root / "xfit", root / "labels_variants"):
                shutil.rmtree(p, ignore_errors=True)
    say("SUMMARY")
    for k in sorted(RESULTS, key=str):
        say(f"  {k}: PASS  {RESULTS[k]}")
    say(f"ALL CHECKS (1, 1b, 2-5, 5b, 5c, 6, 7) PASSED in {time.time() - t_all:.0f}s")


if __name__ == "__main__":
    main()
