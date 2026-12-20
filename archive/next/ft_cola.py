"""ft_cola -- cross-fitted look-ahead labels on VALID (H is never trained on, labelled or evaluated).

Fold i of a chain-grouped K-fold over valid (default folds/folds_K5_chain2026.json), restricted to R = valid \\ H:
    train set   T_i = {g in R : fold[g] != i}          label set   L_i = {g in R : fold[g] == i}
  1. init the CoLA pair (student + CoTeacher) from a CoLA checkpoint (train_cola.py) whose run never trained on any
     valid sequence (checked through its run config; --init-weights raw by default: the teacher was co-trained on the
     RAW student's z, so the raw pair is the consistent one);
  2. fine-tune BOTH on T_i with train_cola.fit_cola (unchanged): scored-row weighting (1 scored, --u unscored),
     student on the hard label (alpha = 1 throughout, so L_S == NL.compute_loss), teacher loss L_T as in CoLA
     (level + 0.15 corr vs the hard y, same row weights), norm 'chunk', one shared cosine schedule with 5% warm-up,
     a FRESH 2-group AdamW (student --lr, teacher --teacher-lr; default 1e-3 * lr / 4e-4, i.e. the CoLA pilot's
     teacher/student lr ratio), per-group clipping, student EMA; per-epoch eval of the student (EMA) and of the
     teacher on L_i (held-out, never trained);
  3. write the teacher's predictions (final RAW student z + final teacher, fp32 arithmetic of
     cola.predict_teacher_groups, streamed batch by batch) for L_i:
        <labels-dir>/valid_la_fold{i}.npy  (|L_i|, 20000, 2) fp16, rows in the order of 'groups' in
        <labels-dir>/valid_la_fold{i}.json (fold, K, groups, trained_on_valid = T_i, init + fold-model checkpoints with
                                             md5, the teacher's official WP on L_i, dry_run flag).
     Rows go to valid_la_fold{i}.partial.npy, renamed when complete, then the JSON is written: a fold is done iff its
     JSON exists; an interrupted fold's leftovers are removed by its next run. --labels-dir defaults to labels/xfit,
     but a --dry-run without --labels-dir writes to <run dir>/labels (dry fold files never land in the real dir).
  --resume <ft_cola run>/checkpoints/epochNNN.pt continues an interrupted fold (same fold, fold assignment, init pair,
     epochs and dry flag; its weights' chain must lie within T_i) in a new run dir; resuming the final epoch only
     (re)writes the labels from that saved pair (e.g. after a crash during the label pass).
--assemble merges the K fold files into
   <labels-dir>/valid_la_xfit.npy (1873, 20000, 2) fp16 (H rows NaN), valid_la_xfit_mask.npy (1873,) uint8
   (1 = labelled), valid_la_xfit_producer.npy (1873,) int16 (fold index, -1 = H) and the sidecar valid_la_xfit.json
   (softlabels-v1: producers = the K fold models with trained_on_valid = T_i), after asserting: every fold present,
   the same fold assignment and H everywhere, each fold's labels are its own R-sequences, no fold model trained on an
   H sequence or on a sequence it labelled, no init trained on valid, every R sequence labelled exactly once, and all
   K fold models share the init pair (md5s, weights) and fine-tune config (else refused; --allow-mixed-init accepts).

Examples:
  python ft_cola.py --init <A1 run>/checkpoints/epoch005.pt --fold 0 --labels-dir labels/xfit       # x5 (folds 0..4)
  python ft_cola.py --assemble --labels-dir labels/xfit
  python ft_cola.py --init <cola dry ckpt> --fold 0 --labels-dir <scratch> --runs-root <scratch>/runs --dry-run
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np            # noqa: E402
import torch                  # noqa: E402

import nextlib as NL          # noqa: E402
import trainloop as TL        # noqa: E402
import cola as C              # noqa: E402
import train_cola as TC       # noqa: E402
import softlabels as SL       # noqa: E402
import write_labels as WL     # noqa: E402

SEQ = NL.SEQ_LEN
DEFAULT_FOLD_FILE = NL.TOOLKIT / "folds" / "folds_K5_chain2026.json"
DEFAULT_LABELS_DIR = NL.TOOLKIT / "labels" / "xfit"
XFIT = "valid_la_xfit"


# ----------------------------------------------------------------------------------------------- folds
def load_fold_file(path) -> Tuple[dict, int, np.ndarray, List[int], str]:
    """(record, K, fold (1873,), H, md5 of the fold assignment). Refuses a file whose H differs from NL's H."""
    fr = json.loads(Path(path).read_text(encoding="utf-8"))
    K = int(fr["K"])
    fold = np.asarray(fr["fold"], np.int64)
    if fold.shape != (NL.N_VALID,) or fold.min() < 0 or fold.max() >= K:
        raise SystemExit(f"{path}: bad fold array (shape {fold.shape}, range {fold.min()}..{fold.max()}, K {K})")
    H = NL.heldout_groups()
    if "H" in fr and sorted(int(g) for g in fr["H"]) != H:
        raise SystemExit(f"{path}: its H differs from nextlib.heldout_groups()")
    md5 = hashlib.md5(json.dumps([int(v) for v in fold]).encode()).hexdigest()[:12]
    return fr, K, fold, H, md5


def fold_split(fold: np.ndarray, H: Sequence[int], i: int) -> Tuple[List[int], List[int]]:
    """(T_i, L_i) over R = valid minus H; asserts the bookkeeping."""
    Hs = set(int(g) for g in H)
    R = [g for g in range(NL.N_VALID) if g not in Hs]
    T = [g for g in R if int(fold[g]) != i]
    L = [g for g in R if int(fold[g]) == i]
    assert not set(T) & set(L), "train and label sets overlap"
    assert not set(T) & Hs and not set(L) & Hs, "H leaked into a fold set"
    assert sorted(T + L) == R
    return T, L


def fold_paths(labels_dir, i: int) -> Tuple[Path, Path]:
    d = Path(labels_dir)
    return d / f"valid_la_fold{i}.npy", d / f"valid_la_fold{i}.json"


def partial_path(labels_dir, i: int) -> Path:
    return Path(labels_dir) / f"valid_la_fold{i}.partial.npy"


class FoldWriter:
    """(|L_i|, SEQ, 2) fp16 fold file, rows in label-group order, + its JSON. Rows are written to
    valid_la_fold{i}.partial.npy; finish() moves it to valid_la_fold{i}.npy and THEN writes the JSON. So a fold is
    complete iff its JSON exists, and a crash leaves only incomplete files, which the next run of the fold removes
    (it never touches a fold that has its JSON)."""

    def __init__(self, labels_dir, i: int, groups: Sequence[int], log=print):
        self.npy, self.js = fold_paths(labels_dir, i)
        self.partial = partial_path(labels_dir, i)
        if self.js.exists():
            raise FileExistsError(f"refusing to overwrite {self.js} (fold already labelled)")
        for p in (self.partial, self.npy):           # no JSON -> leftovers of an interrupted run of this fold
            if p.exists():
                log(f"removing incomplete fold file {p} (it has no {self.js.name})")
                p.unlink()
        self.groups = [int(g) for g in groups]
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("duplicate label groups")
        self.pos = {g: j for j, g in enumerate(self.groups)}
        SL.create_rows_file(self.partial, len(self.groups), np.float16, np.nan)
        self.w = SL.RowWriter(self.partial)
        self.written = np.zeros(len(self.groups), bool)

    def write(self, g: int, arr: np.ndarray):
        j = self.pos[int(g)]
        self.w.write(j, arr)
        self.written[j] = True

    def finish(self, meta: dict) -> dict:
        self.w.close()
        if not self.written.all():
            raise RuntimeError(f"{int((~self.written).sum())} label groups were not written")
        meta = dict(meta, format="softlabels-fold-v1", file=self.npy.name, groups=self.groups,
                    n_groups=len(self.groups), file_md5=NL.md5_file(self.partial),
                    written=_dt.datetime.now().isoformat(timespec="seconds"))
        os.replace(self.partial, self.npy)
        SL.write_json_atomic(self.js, meta)
        return meta


# ----------------------------------------------------------------------------------------------- assemble
# TrainCfg / ColaCfg fields that do not change the fold model (I/O, logging, CUDA graphs = same math)
OPERATIONAL_KEYS = frozenset({"prefetch", "ram_cache_gb", "eval_batch", "log_every", "export", "export_fp16_pkg",
                              "save_oof", "graph_teacher"})


def fold_recipe(m: dict) -> dict:
    """what must be identical across the K fold models: init pair (md5s + weights) and fine-tune config."""
    init = m.get("init") or {}
    cfg = m.get("cfg") or {}

    def strip(d):
        return None if d is None else {k: v for k, v in d.items() if k not in OPERATIONAL_KEYS}
    return dict(student_md5=init.get("student_md5"), teacher_md5=init.get("teacher_md5"), weights=init.get("weights"),
                train=strip(cfg.get("train")), loss=strip(cfg.get("loss")), cola=strip(cfg.get("cola")))


def validate_fold_metas(metas: Dict[int, dict], fold: np.ndarray, H: Sequence[int], K: int, fold_md5: str,
                        allow_dry: bool = False, allow_mixed_init: bool = False) -> np.ndarray:
    """All the cross-fit assertions; returns producer (1873,) int16 (fold index, -1 = unlabelled).
    Also refuses fold models from different init pairs / fine-tune configs unless allow_mixed_init."""
    Hs = set(int(g) for g in H)
    R = [g for g in range(NL.N_VALID) if g not in Hs]
    missing = [i for i in range(K) if i not in metas]
    if missing:
        raise AssertionError(f"fold label files missing for folds {missing}")
    rec0 = fold_recipe(metas[0])
    mixed = {}
    for i in range(1, K):
        ri = fold_recipe(metas[i])
        d = [k for k in rec0 if ri[k] != rec0[k]]
        if d:
            mixed[i] = d
    if mixed and not allow_mixed_init:
        raise AssertionError(f"fold models differ from fold 0 in init pair / fine-tune config: {mixed} "
                             f"(pass --allow-mixed-init to accept)")
    producer = np.full(NL.N_VALID, -1, np.int16)
    count = np.zeros(NL.N_VALID, np.int64)
    for i in range(K):
        m = metas[i]
        if int(m["fold"]) != i or int(m["K"]) != K:
            raise AssertionError(f"fold file {i}: says fold {m['fold']} of K={m['K']}")
        if m.get("fold_assign_md5") != fold_md5:
            raise AssertionError(f"fold file {i}: fold assignment md5 {m.get('fold_assign_md5')} != {fold_md5}")
        if sorted(int(g) for g in m["H"]) != sorted(Hs):
            raise AssertionError(f"fold file {i}: H differs")
        if m.get("dry_run") and not allow_dry:
            raise AssertionError(f"fold file {i} comes from a --dry-run (pass --allow-dry for tests only)")
        if m.get("init_trained_on_valid") != []:
            raise AssertionError(f"fold {i}: init checkpoint trained on valid ({m.get('init_trained_on_valid')!r})")
        G = [int(g) for g in m["groups"]]
        T = set(int(g) for g in m["trained_on_valid"])
        if T & Hs:
            raise AssertionError(f"fold {i}: the fold model trained on {len(T & Hs)} H sequence(s)")
        if set(G) & Hs:
            raise AssertionError(f"fold {i}: labels written for H sequences {sorted(set(G) & Hs)[:5]}")
        if set(G) & T:
            raise AssertionError(f"fold {i}: NOT cross-fitted, the fold model trained on {len(set(G) & T)} of its "
                                 f"label sequences, e.g. {sorted(set(G) & T)[:5]}")
        wrong = [g for g in G if int(fold[g]) != i]
        if wrong:
            raise AssertionError(f"fold {i}: labels for sequences of other folds {wrong[:5]}")
        if not m.get("dry_run"):
            Ti, Li = fold_split(fold, H, i)
            if sorted(T) != Ti:
                raise AssertionError(f"fold {i}: trained on {len(T)} sequences, expected T_i ({len(Ti)})")
            if sorted(G) != Li:
                raise AssertionError(f"fold {i}: labelled {len(G)} sequences, expected L_i ({len(Li)})")
        for g in G:
            count[g] += 1
            producer[g] = i
    if count[sorted(Hs)].any():
        raise AssertionError("an H sequence got a label")
    cR = count[R]
    if (cR > 1).any():
        raise AssertionError(f"{int((cR > 1).sum())} R sequences labelled more than once")
    if (cR == 0).any():
        raise AssertionError(f"{int((cR == 0).sum())} R sequences have no label (e.g. "
                             f"{[R[j] for j in np.where(cR == 0)[0][:5]]})")
    Tsets = {i: set(int(g) for g in metas[i]["trained_on_valid"]) for i in range(K)}
    for g in R:                                        # explicit: labelled by a model that never trained on it
        if g in Tsets[int(producer[g])]:
            raise AssertionError(f"sequence {g}: its label model (fold {int(producer[g])}) trained on it")
    return producer


def assemble(labels_dir, fold_file=DEFAULT_FOLD_FILE, allow_dry: bool = False, log=print,
             allow_mixed_init: bool = False) -> dict:
    labels_dir = NL.assert_safe_output(Path(labels_dir))
    fr, K, fold, H, fmd5 = load_fold_file(fold_file)
    out = labels_dir / f"{XFIT}.npy"
    mask_p, prod_p, side_p = labels_dir / f"{XFIT}_mask.npy", labels_dir / f"{XFIT}_producer.npy", SL.sidecar_path(out)
    for p in (out, mask_p, prod_p, side_p):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    metas = {}
    for i in range(K):
        npy, js = fold_paths(labels_dir, i)
        if js.exists() and npy.exists():
            metas[i] = json.loads(js.read_text(encoding="utf-8"))
            shp, _dt_, _off = SL.npy_layout(npy)
            if shp != (len(metas[i]["groups"]), SEQ, 2):
                raise AssertionError(f"{npy.name}: shape {shp} != ({len(metas[i]['groups'])}, {SEQ}, 2)")
            if NL.md5_file(npy) != metas[i]["file_md5"]:
                raise AssertionError(f"{npy.name}: md5 differs from its JSON (modified after writing?)")
    producer = validate_fold_metas(metas, fold, H, K, fmd5, allow_dry, allow_mixed_init)
    SL.create_rows_file(out, NL.N_VALID, np.float16, np.nan)
    w = SL.RowWriter(out)
    try:
        for i in range(K):
            npy, _js = fold_paths(labels_dir, i)
            shp, dtp, off = SL.npy_layout(npy)
            row = SEQ * 2 * dtp.itemsize
            with open(npy, "rb") as f:
                f.seek(off)
                for g in metas[i]["groups"]:
                    a = np.frombuffer(f.read(row), dtp).reshape(SEQ, 2)
                    if not np.isfinite(a).all():
                        raise AssertionError(f"fold {i}: non-finite label for sequence {g}")
                    w.write(int(g), a)
    finally:
        w.close()
    mask = (producer >= 0).astype(np.uint8)
    SL.save_npy_atomic(mask_p, mask)
    SL.save_npy_atomic(prod_p, producer)
    prods = []
    for i in range(K):
        m = metas[i]
        prods.append(dict(id=f"fold{i}", role="la_xfit", path=m["fold_model"]["student_ckpt"],
                          md5=m["fold_model"]["student_md5"], teacher_path=m["fold_model"]["teacher_ckpt"],
                          teacher_md5=m["fold_model"]["teacher_md5"], run_dir=m.get("run_dir"),
                          trained_on_valid=sorted(int(g) for g in m["trained_on_valid"]),
                          init=m.get("init"), wp_official_on_fold=m.get("wp_official"), dry_run=m.get("dry_run")))
    side = dict(format=SL.FORMAT, kind="valid", n=NL.N_VALID, shape=[NL.N_VALID, SEQ, 2], dtype="float16",
                output="la_xfit", coverage=mask_p.name, producers=prods, group_producers=prod_p.name,
                cross_fitted=True, H=list(H), K=K, fold_file=str(Path(fold_file).resolve()), fold_assign_md5=fmd5,
                n_labelled=int(mask.sum()), file_md5=NL.md5_file(out), allow_mixed_init=allow_mixed_init,
                fold_recipe_fold0=fold_recipe(metas[0]),
                created=_dt.datetime.now().isoformat(timespec="seconds"),
                note="row g = look-ahead teacher of the fold model that never trained on g (nor on H); H rows NaN")
    SL.write_json_atomic(side_p, side)
    # read-back verification through the trainer's reader
    lf = SL.LabelFile(out, "valid")
    for i in range(K):
        npy, _js = fold_paths(labels_dir, i)
        ref = np.load(npy, mmap_mode="r")
        for j in sorted({0, len(metas[i]["groups"]) - 1}):
            assert np.array_equal(lf.read(metas[i]["groups"][j]), np.asarray(ref[j]))
        del ref
    nan_H = all(np.isnan(lf.read(g)).all() for g in H[:5])
    lf.close()
    log(f"assembled {out}: {int(mask.sum())} R sequences labelled exactly once by {K} fold models, H rows NaN "
        f"({nan_H}); sidecar {side_p.name}")
    return side


# ----------------------------------------------------------------------------------------------- fold run
def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--assemble", action="store_true", help="merge the K fold label files")
    ap.add_argument("--allow-dry", action="store_true", help="assemble: accept dry-run fold files (tests only)")
    ap.add_argument("--allow-mixed-init", action="store_true",
                    help="assemble: accept fold models from different init pairs / fine-tune configs")
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--fold-file", default=str(DEFAULT_FOLD_FILE))
    ap.add_argument("--labels-dir", default=None,
                    help=f"default {DEFAULT_LABELS_DIR}; with --dry-run: <run dir>/labels (never the real dir)")
    ap.add_argument("--init", default=None, help="CoLA student checkpoint (train_cola.py, train-only run)")
    ap.add_argument("--init-teacher", default=None, help="teacher file (default: teacher_<name> next to --init)")
    ap.add_argument("--init-weights", default="raw", choices=["raw", "ema", "auto"])
    ap.add_argument("--resume", default=None,
                    help="checkpoints/epochNNN.pt of an ft_cola run of the SAME fold, init pair and flags (its "
                         "teacher_epochNNN.pt next to it): continue in a NEW run dir; resuming the final epoch only "
                         "(re)writes the fold labels from that pair")
    # loss (ft_valid defaults; norm chunk as CoLA)
    ap.add_argument("--u", type=float, default=0.1)
    ap.add_argument("--w-floor", type=float, default=0.0)
    ap.add_argument("--lambda-corr", type=float, default=0.15)
    ap.add_argument("--aux", action="store_true")
    ap.add_argument("--lambda-jump", type=float, default=0.05)
    ap.add_argument("--lambda-delta", type=float, default=0.05)
    ap.add_argument("--teacher-lambda-corr", type=float, default=0.15)
    # optimisation
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--teacher-lr", type=float, default=None, help="default 1e-3 * lr / 4e-4 (CoLA pilot ratio)")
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
    ap.add_argument("--no-graph-teacher", action="store_true")
    # io
    ap.add_argument("--name", default=None)
    ap.add_argument("--runs-root", default=None)
    ap.add_argument("--prefetch", type=int, default=2)
    ap.add_argument("--ram-cache-gb", type=float, default=0.0)
    ap.add_argument("--eval-batch", type=int, default=32)
    ap.add_argument("--label-batch", type=int, default=32)
    ap.add_argument("--export", action="store_true", help="also export the fold student (not needed for labels)")
    ap.add_argument("--fp16-pkg", action="store_true")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--device", default=None, help="default: cuda if available")
    ap.add_argument("--dry-run", action="store_true", help="forward-only: no backward / optimizer step")
    ap.add_argument("--dry-train-seqs", type=int, default=2)
    ap.add_argument("--dry-eval-seqs", type=int, default=2)
    a = ap.parse_args(argv)
    if not a.assemble and (a.fold is None or a.init is None):
        ap.error("a fold run needs --fold and --init (or use --assemble)")
    return a


def _check_resume(a, i: int, K: int, fmd5: str, T_full: Sequence[int], meta: dict, tmeta: dict, epochs: int):
    """Validate --resume against this fold run; returns (resume_ck, resume_teacher, record). Refuses (SystemExit) a
    checkpoint that is not from an ft_cola run of the same fold / fold assignment / dry flag / init pair / epochs,
    or whose weights' chain trained on anything outside T_i (a label-fold or H sequence) or is unknown."""
    rpath = SL._resolve_path(str(a.resume))
    if rpath is None:
        raise SystemExit(f"--resume {a.resume}: not found")
    rtp = WL.teacher_file_for(rpath)
    rrun = SL._run_dir_of(rpath)
    if rrun is None or not (rrun / "split.json").exists():
        raise SystemExit(f"--resume {rpath}: not inside an ft_cola run dir (config.json + split.json)")
    rsplit = json.loads((rrun / "split.json").read_text(encoding="utf-8"))
    rcfg = json.loads((rrun / "config.json").read_text(encoding="utf-8"))
    problems = []
    if (rsplit.get("fold"), rsplit.get("K"), rsplit.get("fold_assign_md5")) != (i, K, fmd5):
        problems.append(f"it is fold {rsplit.get('fold')} of K={rsplit.get('K')} (fold md5 "
                        f"{rsplit.get('fold_assign_md5')}), not fold {i} of K={K} ({fmd5})")
    if bool(rsplit.get("dry_run")) != bool(a.dry_run):
        problems.append(f"dry-run flag {rsplit.get('dry_run')} != {a.dry_run}")
    rinit = rcfg.get("init") or {}
    if (rinit.get("student_md5"), rinit.get("teacher_md5"), rinit.get("weights")) != \
            (meta["md5"], tmeta["md5"], meta["weights_used"]):
        problems.append("its run started from another init pair / init weights")
    rprov = SL.valid_provenance(rpath)
    if rprov is None:
        problems.append("its valid provenance is unknown")
    else:
        bad = sorted(set(rprov) - set(int(g) for g in T_full))
        if bad:
            problems.append(f"its weights trained on {len(bad)} sequence(s) outside T_{i} (label fold / H), "
                            f"e.g. {bad[:3]}")
    if not rtp.exists():
        problems.append(f"teacher file {rtp.name} missing")
    if problems:
        raise SystemExit(f"--resume {rpath} refused: " + "; ".join(problems))
    rck = torch.load(str(rpath), map_location="cpu", weights_only=False)
    if "cola_optimizer_state_dict" not in rck:
        raise SystemExit(f"--resume {rpath}: not a CoLA checkpoint (no cola_optimizer_state_dict)")
    if int((rck.get("config") or {}).get("epochs", -1)) != int(epochs):
        raise SystemExit(f"--resume {rpath}: its run had {(rck.get('config') or {}).get('epochs')} epochs, this one "
                         f"{epochs} (resume with the same flags)")
    rtk = torch.load(str(rtp), map_location="cpu", weights_only=False)
    rec = dict(student=str(rpath), student_md5=NL.md5_file(rpath), teacher=str(rtp.resolve()),
               teacher_md5=NL.md5_file(rtp), epoch=int(rck["epoch"]), run_dir=str(rrun), trained_on_valid=rprov)
    return rck, rtk, rec


def run_fold(a, argv=None) -> dict:
    fr, K, fold, H, fmd5 = load_fold_file(a.fold_file)
    i = int(a.fold)
    if not 0 <= i < K:
        raise SystemExit(f"--fold {i} outside 0..{K - 1}")
    T, L = fold_split(fold, H, i)
    T_full = list(T)
    labels_dir = None
    if a.labels_dir is not None or not a.dry_run:   # a dry run never writes into the real labels dir by default
        labels_dir = NL.assert_safe_output(Path(a.labels_dir) if a.labels_dir is not None else DEFAULT_LABELS_DIR)
        _npy, js = fold_paths(labels_dir, i)
        if js.exists():
            raise SystemExit(f"{js} exists -- refusing to overwrite (fold already labelled)")
    init = Path(a.init)
    init_prov = SL.valid_provenance(init)
    if init_prov != []:
        raise SystemExit(f"--init {init}: its run must never have trained on a valid sequence (provenance "
                         f"{'unknown' if init_prov is None else f'{len(init_prov)} valid seqs'}) -- refusing")
    name = a.name or f"ftcola_f{i}" + ("_DRY" if a.dry_run else "")
    run = NL.RunDir(name, a.runs_root)
    log = run.log
    if labels_dir is None:
        labels_dir = NL.assert_safe_output(run.path / "labels")
        log(f"--dry-run without --labels-dir: fold labels go to {labels_dir}")
    labels_dir.mkdir(parents=True, exist_ok=True)
    NL.seed_everything(a.seed, deterministic=not a.nondeterministic)
    device = torch.device(a.device if a.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    model, ck, meta = NL.load_checkpoint(init, weights=a.init_weights, dropout=a.dropout)
    tpath = Path(a.init_teacher) if a.init_teacher else WL.teacher_file_for(init)
    teacher, tk = WL.load_cotteacher(tpath)
    if teacher.hidden != model.hidden_dim or teacher.in_dim != 2 * model.raw_input_dim:
        raise SystemExit(f"teacher {teacher.arch()} does not fit the student {model.arch()}")
    tprov = SL.valid_provenance(tpath)
    if tprov != []:
        raise SystemExit(f"teacher {tpath}: provenance {tprov!r} (must be train-only)")
    tmeta = dict(path=str(tpath.resolve()), md5=NL.md5_file(tpath), epoch=tk.get("epoch"), arch=teacher.arch(),
                 cola_cfg=tk.get("cola_cfg"))
    log(f"run dir {run.path} device {device}; fold {i}/{K} ({a.fold_file}, md5 {fmd5}): train T_i {len(T)} R-seqs, "
        f"label L_i {len(L)} R-seqs, H {len(H)} untouched")
    log(f"init student {init} md5 {meta['md5']} weights {meta['weights_used']} arch {meta['arch']}; teacher {tpath} "
        f"md5 {tmeta['md5']} {teacher.arch()}; init provenance: train-only")
    tlr = a.teacher_lr if a.teacher_lr is not None else 1e-3 * a.lr / 4e-4
    ccfg = C.ColaCfg(alpha_final=1.0, alpha_ramp_epochs=0.0, gamma=teacher.gamma, reader_off=teacher.reader_off,
                     teacher_lr=tlr, K=teacher.K, channels=teacher.C, teacher_head_dim=teacher.head_dim,
                     teacher_lambda_corr=a.teacher_lambda_corr, graph_teacher=not a.no_graph_teacher)
    if a.dry_run:
        T = T[: a.dry_train_seqs]
        L = L[: a.dry_eval_seqs]
    assert not set(T) & set(H) and not set(L) & set(H) and not set(T) & set(L)
    items = [("valid", g) for g in T]
    cfg = TL.TrainCfg(epochs=1 if a.dry_run else a.epochs,
                      batch=min(a.batch, max(1, len(items))) if a.dry_run else a.batch,
                      chunk=a.chunk_len, lr=a.lr, wd=a.wd, warmup_frac=a.warmup_frac, lr_floor=a.lr_floor,
                      sched=a.sched, clip=a.clip, ema_decay=a.ema_decay, amp=not a.no_amp, seed=a.seed, u=a.u,
                      prefetch=a.prefetch, ram_cache_gb=a.ram_cache_gb, eval_batch=a.eval_batch, export=a.export,
                      export_fp16_pkg=a.fp16_pkg, deterministic=not a.nondeterministic,
                      max_batches=1 if a.dry_run else a.max_batches, dry_run=a.dry_run)
    lcfg = NL.LossCfg(w_floor=a.w_floor, lambda_corr=a.lambda_corr, lambda_jump=a.lambda_jump if a.aux else 0.0,
                      lambda_delta=a.lambda_delta if a.aux else 0.0, norm="chunk")
    resume_ck = resume_teacher = resume_rec = None
    rprov: List[int] = []
    if a.resume:
        resume_ck, resume_teacher, resume_rec = _check_resume(a, i, K, fmd5, T_full, meta, tmeta, cfg.epochs)
        rprov = resume_rec["trained_on_valid"]
        log(f"--resume {resume_rec['student']} (epoch {resume_rec['epoch']}, md5 {resume_rec['student_md5']}; teacher "
            f"md5 {resume_rec['teacher_md5']}): same fold / init pair / epochs, its chain trained on {len(rprov)} "
            f"T_{i} sequences only")
    tov = sorted(set(T) | set(rprov))
    assert not set(tov) & set(L) and not set(tov) & set(H)
    init_rec = dict(student=str(init.resolve()), student_md5=meta["md5"], weights=meta["weights_used"],
                    teacher=tmeta["path"], teacher_md5=tmeta["md5"], arch=meta["arch"], teacher_arch=teacher.arch())
    parents = [init_rec["student"], tmeta["path"]] + ([resume_rec["student"]] if resume_rec else [])
    run.save_json("split.json", dict(fold=i, K=K, fold_file=str(Path(a.fold_file).resolve()), fold_assign_md5=fmd5,
                                     train_groups=T, label_groups=L, H=list(H), dry_run=a.dry_run))
    run.save_json("config.json", dict(argv=sys.argv if argv is None else ["ft_cola.py"] + list(argv), args=vars(a),
                                      train_cfg=asdict(cfg), loss_cfg=asdict(lcfg),
                                      cola_cfg=asdict(ccfg), arch=model.arch(), teacher_arch=teacher.arch(),
                                      init=init_rec, init_meta=meta, repo=NL.REPO, resumed_from=resume_rec,
                                      labels_dir=str(labels_dir),
                                      valid_provenance=dict(trained_on_valid=tov, parents=parents,
                                                            how="ft_cola fold run: T_i + train-only init pair "
                                                                "(+ the --resume chain, within T_i)")))
    reader = NL.SeqReader()
    extra = dict(script="ft_cola.py", init_meta=meta, fold=i, K=K,
                 eval_flags=dict(eval_set=f"L_{i} (held-out fold, R only)", eval_in_sample=False))
    history, exp, dig = TC.fit_cola(run, model, teacher, device, reader, items, L, lcfg, cfg, ccfg,
                                    base_cache=None, ckpt_extra=extra, resume_ck=resume_ck,
                                    resume_teacher=resume_teacher)
    ep = cfg.epochs
    sck, tck = run.path / "checkpoints" / f"epoch{ep:03d}.pt", run.path / "checkpoints" / f"teacher_epoch{ep:03d}.pt"
    if not sck.exists():
        if resume_rec is not None and resume_rec["epoch"] == ep:     # resumed at the final epoch: labels only
            sck, tck = Path(resume_rec["student"]), Path(resume_rec["teacher"])
            log(f"resumed at the final epoch {ep}: no training; the fold labels come from the resumed pair {sck}")
        else:
            raise RuntimeError(f"fold-final checkpoint {sck} missing")
    # ---- held-out fold labels: final RAW student z + final teacher, streamed batch by batch
    model.eval()
    teacher.eval()
    la = WL.LookAheadTeacher(model=model, teacher=teacher, meta=dict(meta, weights_used="raw (fold-final)"),
                             teacher_meta=tmeta, device=device)
    fw = FoldWriter(labels_dir, i, L, log=log)
    acc = NL.U.GlobalAccumulator()
    rows = [0]

    def on_batch(its, preds, Y, M):
        P16 = preds["la"].astype(np.float16)
        for j, (_k, g) in enumerate(its):
            fw.write(g, P16[j])
            acc.add(Y[j], P16[j].astype(np.float32), M[j])
            rows[0] += int(M[j].sum())
        fw.w.flush()

    log(f"writing held-out look-ahead labels for {len(L)} L_{i} sequences -> {fw.partial} (-> {fw.npy.name} when "
        f"complete)")
    WL.stream_batches(reader, "valid", L, [], la, a.label_batch, a.chunk_len, on_batch, log=log)
    wp = None
    if rows[0]:
        r = acc.result()
        wp = dict(wp=r["weighted_pearson"], t0=r["t0"], t1=r["t1"], rows=r["selected_rows"])
        log(f"fold {i} teacher (stored fp16) official WP on L_{i}: {wp['wp']:.6f} (t0 {wp['t0']:.6f} t1 {wp['t1']:.6f})")
    fm = fw.finish(dict(fold=i, K=K, fold_file=str(Path(a.fold_file).resolve()), fold_assign_md5=fmd5, H=list(H),
                        trained_on_valid=tov, init=init_rec, init_trained_on_valid=init_prov,
                        fold_model=dict(student_ckpt=str(sck), student_md5=NL.md5_file(sck), teacher_ckpt=str(tck),
                                        teacher_md5=NL.md5_file(tck), weights="raw"),
                        resumed_from=resume_rec, run_dir=str(run.path), dry_run=a.dry_run, wp_official=wp,
                        digests=dig, cfg=dict(train=asdict(cfg), loss=asdict(lcfg), cola=asdict(ccfg))))
    run.save_json("summary.json", dict(history=history, export=exp, digests=dig, run_dir=run.path,
                                       fold_labels=dict(file=str(fw.npy), json=str(fw.js), n=len(L), wp_official=wp)))
    log(f"fold {i} labels written: {fw.npy} ({len(L)} seqs, md5 {fm['file_md5']}); done")
    return fm


def main(argv=None):
    a = parse(argv)
    if a.assemble:
        return assemble(a.labels_dir if a.labels_dir is not None else DEFAULT_LABELS_DIR, a.fold_file,
                        allow_dry=a.allow_dry, allow_mixed_init=a.allow_mixed_init)
    return run_fold(a, argv)


if __name__ == "__main__":
    main()
