"""write_labels -- ONE streaming pass over a set of sequences that writes teacher labels for soft-label training.

Every batch of sequences is read from the parquet ONCE and all teachers run on it:
  causal teachers : any nextlib checkpoints (stream / raw_std / multiscale inputs, highway / plain blocks); the
                    per-batch arithmetic is NL.predict_groups' (exact solution.py features: float32 EMA for 'stream',
                    float64 EMAs chunk by chunk for 'multiscale'; fp32, TF32 off, eval mode); EMA weights by default
                    (--causal-weights, or PATH@raw / PATH@ema / PATH@auto per checkpoint). Their float32 predictions
                    are summed in the given order and divided by their count (float32), then stored as fp16.
  look-ahead      : optionally one CoLA pair (train_cola.py): the student's RAW weights produce z (as in training,
                    --la-weights) and the CoTeacher (checkpoints/teacher_<name> next to the student, or --la-teacher)
                    reads rows t+1..t+K; per-batch arithmetic of cola.predict_teacher_groups (chunk by chunk).
Outputs in --out-dir (tag defaults to the kind), indexed by the row-group index g of the kind:
  <tag>_causal_mean.npy  (n_kind, 20000, 2) fp16   mean of the causal teachers      + sidecar <tag>_causal_mean.json
  <tag>_la.npy           (n_kind, 20000, 2) fp16   look-ahead teacher               + sidecar <tag>_la.json
  <tag>_done.npy         (n_kind,) uint8           1 = this group's rows are written (all outputs, flushed)
  <tag>_moments.npy      (valid only) (n_kind, n_series, 2, 6) float64 per-sequence weighted moments (NL.seq_moments)
  <tag>_manifest.json    teachers (paths, md5, weights, arch, valid provenance), passes (groups, per-teacher official
                         WP on the valid groups of the pass), coverage, WP over every covered valid group.
Unwritten groups stay NaN. Files are never overwritten; --resume continues an existing set (same teachers, checked
by md5) and skips groups already marked done. RAM: one batch of sequences (+ the loader's one-batch prefetch) and one
batch of predictions; rows are written with positioned file writes (no memory map).
Sizes: train 10,607 seqs -> 0.85 GB per fp16 file; valid 1,873 -> 0.15 GB.

Examples:
  python write_labels.py --kind valid --groups first:4 --out-dir <scratch>/labels \
      --causal runs/T0_trainonly_s42_20261026_193451/checkpoints/epoch005.pt --la <A1 run>/checkpoints/epoch005.pt
  python write_labels.py --kind train --groups all --out-dir labels --causal <T0> <T0_s43> <Tms> <Traw> --la <A1>
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import sys
import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np            # noqa: E402
import torch                  # noqa: E402

import nextlib as NL          # noqa: E402
import cola as C              # noqa: E402
import softlabels as SL       # noqa: E402

SEQ = NL.SEQ_LEN


# ----------------------------------------------------------------------------------------------- groups
def parse_groups(spec: str, kind: str) -> List[int]:
    """'all' | 'first:N' | 'a:b' (half-open) | 'R' / 'H' (valid) | '3,7,1' | '@file.json' (JSON list).
    Order is kept (labels are written at index g whatever the order); duplicates / out-of-range are refused."""
    n = SL.N_KIND[kind]
    s = spec.strip()
    if s == "all":
        gs = list(range(n))
    elif s.startswith("@"):
        gs = [int(g) for g in json.loads(Path(s[1:]).read_text(encoding="utf-8"))]
    elif s.upper() in ("R", "H"):
        if kind != "valid":
            raise SystemExit("--groups R/H only for --kind valid")
        H = NL.heldout_groups()
        gs = list(H) if s.upper() == "H" else [g for g in range(n) if g not in set(H)]
    elif s.startswith("first:"):
        gs = list(range(min(int(s[6:]), n)))
    elif re.fullmatch(r"\d+:\d+", s):
        a, b = (int(x) for x in s.split(":"))
        gs = list(range(a, min(b, n)))
    else:
        gs = [int(x) for x in s.split(",") if x.strip()]
    if len(set(gs)) != len(gs):
        raise SystemExit("--groups contains duplicates")
    bad = [g for g in gs if not 0 <= g < n]
    if bad:
        raise SystemExit(f"--groups out of range for {kind} (0..{n - 1}): {bad[:5]}")
    return gs


# ----------------------------------------------------------------------------------------------- teachers
def _xt(X: np.ndarray, cache: dict, device) -> torch.Tensor:
    if "Xt" not in cache:
        cache["Xt"] = torch.from_numpy(X).to(device)
    return cache["Xt"]


def _stream_feats(X: np.ndarray, cache: dict, device) -> torch.Tensor:
    """[x, dx, x - ema32(0.1)] with the exact float32 recurrence (NL.predict_groups' 'stream' path); shared by every
    stream model of the batch (deterministic: identical to recomputing it per model)."""
    if "stream" not in cache:
        cache["stream"] = NL.model_inputs(_xt(X, cache, device), "stream", exact_ema=NL.ema_exact_np(X))
    return cache["stream"]


class CausalTeacher:
    role = "causal"

    def __init__(self, path, weights: str = "ema", device="cuda", model=None, meta=None):
        if model is None:
            model, _ck, meta = NL.load_checkpoint(path, weights=weights, device=device)
        self.model = model.to(device).eval()
        self.meta = meta or {}
        self.device = device
        self.path = str(Path(path).resolve()) if path else None
        self.weights = self.meta.get("weights_used", weights)
        self.trained_on_valid = SL.valid_provenance(path) if path else None

    def record(self) -> dict:
        return dict(role=self.role, path=self.path, md5=self.meta.get("md5"), weights=self.weights,
                    arch=self.meta.get("arch"), format=self.meta.get("format"), epoch=self.meta.get("epoch"),
                    trained_on_valid=self.trained_on_valid)

    @torch.no_grad()
    def predict(self, X: np.ndarray, cache: dict, chunk: int = 1000) -> np.ndarray:
        """(B, T, 112) float32 -> (B, T, 2) float32: the per-batch body of NL.predict_groups."""
        model, device = self.model, self.device
        B = X.shape[0]
        hs = model.zero_hidden(B, device)
        outs = []
        if model.input_variant == "multiscale":
            ms_state = None
            for s in range(0, SEQ, chunk):
                fc, ms_state = NL.multiscale_exact_np(X[:, s:s + chunk], model.ema_alphas, ms_state, return_state=True)
                y, _, _, hs = model.forward_seq(torch.from_numpy(fc).to(device), hs)
                outs.append(y.float().cpu().numpy())
        else:
            feats = _stream_feats(X, cache, device) if model.input_variant == "stream" else \
                NL.model_inputs(_xt(X, cache, device), model.input_variant)
            for s in range(0, SEQ, chunk):
                y, _, _, hs = model.forward_seq(feats[:, s:s + chunk], hs)
                outs.append(y.float().cpu().numpy())
        return np.concatenate(outs, 1)


def teacher_file_for(student_path) -> Path:
    p = Path(student_path)
    return p.with_name("teacher_" + p.name)          # == train_cola.teacher_path_for


def load_cotteacher(path) -> tuple:
    tk = torch.load(str(path), map_location="cpu", weights_only=False)
    arch = dict(tk["teacher_arch"])
    dil = arch.pop("dilations", None)
    t = C.CoTeacher(**arch)
    if dil is not None and tuple(dil) != tuple(t.reader.dilations):
        raise ValueError(f"{path}: dilations {dil} != rebuilt {t.reader.dilations}")
    t.load_state_dict(tk["teacher_state_dict"], strict=True)
    return t, tk


class LookAheadTeacher:
    role = "la"

    def __init__(self, student_path=None, teacher_path=None, weights: str = "raw", device="cuda",
                 model=None, teacher=None, meta=None, teacher_meta=None):
        if model is None:
            model, _ck, meta = NL.load_checkpoint(student_path, weights=weights, device=device)
        tmeta = dict(teacher_meta or {})
        if teacher is None:
            tp = Path(teacher_path) if teacher_path else teacher_file_for(student_path)
            teacher, tk = load_cotteacher(tp)
            tmeta.update(path=str(tp.resolve()), md5=NL.md5_file(tp), epoch=tk.get("epoch"), arch=teacher.arch(),
                         cola_cfg=tk.get("cola_cfg"))
        self.model = model.to(device).eval()
        self.teacher = teacher.to(device).eval()
        self.meta = meta or {}
        self.tmeta = tmeta
        self.device = device
        self.path = str(Path(student_path).resolve()) if student_path else None
        self.weights = self.meta.get("weights_used", weights)
        tv = SL.valid_provenance(student_path) if student_path else None
        tpath = tmeta.get("path")
        if tv is not None and tpath and Path(tpath).resolve().parent != Path(self.path).resolve().parent:
            tv2 = SL.valid_provenance(tpath)            # teacher from another run: union of both provenances
            tv = None if tv2 is None else sorted(set(tv) | set(tv2))
        self.trained_on_valid = tv

    def record(self) -> dict:
        return dict(role=self.role, path=self.path, md5=self.meta.get("md5"), weights=self.weights,
                    arch=self.meta.get("arch"), format=self.meta.get("format"), epoch=self.meta.get("epoch"),
                    teacher_path=self.tmeta.get("path"), teacher_md5=self.tmeta.get("md5"),
                    teacher_arch=self.tmeta.get("arch"), teacher_epoch=self.tmeta.get("epoch"),
                    trained_on_valid=self.trained_on_valid)

    @torch.no_grad()
    def predict(self, X: np.ndarray, cache: dict, chunk: int = 1000) -> np.ndarray:
        """(B, T, 112) -> teacher output (B, T, 2) float32: the per-batch body of cola.predict_teacher_groups."""
        model, device = self.model, self.device
        v = model.input_variant
        B = X.shape[0]
        if v == "stream":
            feats = _stream_feats(X, cache, device)
            tx = feats
        else:
            Xt = _xt(X, cache, device)
            feats = NL.model_inputs(Xt, v) if v == "raw_std" else None
            if "xdx" not in cache:
                cache["xdx"] = C.xdx(Xt)
            tx = cache["xdx"]
        hs = model.zero_hidden(B, device)
        ms_state = None
        ot = []
        for c0 in range(0, SEQ, chunk):
            c1 = min(c0 + chunk, SEQ)
            if feats is None:
                fc, ms_state = NL.multiscale_exact_np(X[:, c0:c1], model.ema_alphas, ms_state, return_state=True)
                fc = torch.from_numpy(fc).to(device)
            else:
                fc = feats[:, c0:c1]
            z, hs = model.backbone(fc, hs)
            ot.append(self.teacher(z, tx, c0, c1).float().cpu().numpy())
        return np.concatenate(ot, 1)


# ----------------------------------------------------------------------------------------------- streaming
def stream_batches(reader: NL.SeqReader, kind: str, groups: Sequence[int], causal: Sequence[CausalTeacher],
                   la: Optional[LookAheadTeacher], batch: int, chunk: int, on_batch: Callable, log=print):
    """Read each batch once, run every teacher on it, call on_batch(items, preds, Y, M) with
    preds = {'causal': [P_i float32 ...], 'causal_mean': float32 or None, 'la': float32 or None}.
    Holds one batch of sequences (+ one prefetched) and one batch of predictions."""
    loader = NL.BatchLoader(reader, [(kind, int(g)) for g in groups], batch, shuffle_seed=None, prefetch=1)
    prev = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    done = 0
    try:
        for b in loader:
            X = b["X"]
            cache: dict = {}
            Ps = [t.predict(X, cache, chunk) for t in causal]
            mean = None
            if Ps:
                acc = Ps[0]
                for P in Ps[1:]:
                    acc = acc + P
                mean = acc / np.float32(len(Ps))
            pla = la.predict(X, cache, chunk) if la is not None else None
            del cache
            on_batch(b["items"], dict(causal=Ps, causal_mean=mean, la=pla), b["Y"], b["S"])
            done += len(b["items"])
            el = time.time() - t0
            log(f"  {done}/{len(groups)} {kind} seqs ({el:.0f}s, {el / done:.2f}s/seq, rss {NL.rss_gb():.2f}GB)")
            del Ps, mean, pla, X, b
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev


def _wp_from_moments(Ms: np.ndarray) -> dict:
    tot = Ms.sum(0)
    wp, r = NL.wp_from_moments(tot)
    return dict(wp=float(wp), t0=float(r[0]), t1=float(r[1]))


def _teacher_id(t) -> str:
    rec = t.record()
    return f"{rec['role']}:{rec['md5']}:{rec['weights']}" + (f":{rec.get('teacher_md5')}" if rec["role"] == "la" else "")


def write_labels(kind: str, groups: Sequence[int], causal: Sequence[CausalTeacher], la: Optional[LookAheadTeacher],
                 out_dir, tag: Optional[str] = None, batch: int = 32, chunk: int = 1000, resume: bool = False,
                 reader: Optional[NL.SeqReader] = None, log=print, argv=None) -> dict:
    """Write / continue the label set <out_dir>/<tag>_*. Returns the manifest."""
    if not causal and la is None:
        raise ValueError("no teachers")
    out_dir = NL.assert_safe_output(Path(out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = tag or kind
    n = SL.N_KIND[kind]
    reader = reader or SL.shared_reader()
    scoring = kind == "valid"
    outputs = (["causal_mean"] if causal else []) + (["la"] if la is not None else [])
    series = [f"causal{i}" for i in range(len(causal))] + outputs
    files = {o: out_dir / f"{tag}_{o}.npy" for o in outputs}
    done_path = out_dir / f"{tag}_done.npy"
    mom_path = out_dir / f"{tag}_moments.npy"
    man_path = out_dir / f"{tag}_manifest.json"
    teachers = list(causal) + ([la] if la is not None else [])
    trec = []
    for i, t in enumerate(teachers):
        r = t.record()
        r["id"] = f"causal{i}" if t.role == "causal" else "la"
        r["key"] = _teacher_id(t)
        trec.append(r)
    if man_path.exists():
        if not resume:
            raise FileExistsError(f"{man_path} exists -- pass --resume to continue it (files are never overwritten)")
        man = json.loads(man_path.read_text(encoding="utf-8"))
        old = [t["key"] for t in man["teachers"]]
        if old != [t["key"] for t in trec] or man["kind"] != kind or man["outputs"] != {o: files[o].name for o in outputs}:
            raise SystemExit(f"--resume: teachers/outputs differ from {man_path} ({old} vs {[t['key'] for t in trec]})")
        done = np.load(done_path).astype(np.uint8)
        moments = np.load(mom_path) if scoring else None
        log(f"resuming {man_path.name}: {int(done.sum())}/{n} groups already done")
    else:
        for p in list(files.values()) + [done_path, mom_path]:
            if p.exists():
                raise FileExistsError(f"refusing to overwrite {p} (no manifest next to it)")
        for o, p in files.items():
            t1 = time.time()
            SL.create_rows_file(p, n, np.float16, np.nan)
            log(f"created {p} ({n} x {SEQ} x 2 fp16 NaN, {p.stat().st_size / 2**20:.0f} MB, {time.time() - t1:.1f}s)")
        done = np.zeros(n, np.uint8)
        SL.save_npy_atomic(done_path, done)
        moments = np.zeros((n, len(series), 2, 6), np.float64) if scoring else None
        if scoring:
            SL.save_npy_atomic(mom_path, moments)
        man = dict(format="softlabels-manifest-v1", kind=kind, n=n, tag=tag, out_dir=str(out_dir),
                   created=_dt.datetime.now().isoformat(timespec="seconds"),
                   outputs={o: files[o].name for o in outputs}, series=series, teachers=trec,
                   combine="causal_mean = (sum of causal teacher float32 predictions in teacher order) / count, "
                           "stored fp16; la = look-ahead teacher output (student raw z) stored fp16",
                   done_file=done_path.name, moments_file=mom_path.name if scoring else None, passes=[])
        for o in outputs:
            prods = [t for t in trec if (t["role"] == "causal") == (o == "causal_mean")]
            SL.write_json_atomic(SL.sidecar_path(files[o]), dict(
                format=SL.FORMAT, kind=kind, n=n, shape=[n, SEQ, 2], dtype="float16", output=o,
                coverage=done_path.name, producers=prods, group_producers="all", cross_fitted=None,
                manifest=man_path.name, note="cross-fitting is judged per sequence from producers[].trained_on_valid"))
        SL.write_json_atomic(man_path, man)
    todo = [int(g) for g in groups if not done[int(g)]]
    skipped = len(groups) - len(todo)
    log(f"{kind}: {len(groups)} groups requested, {skipped} already done, {len(todo)} to write; outputs {outputs}; "
        f"teachers: " + ", ".join(f"{t['id']}={Path(t['path']).name if t['path'] else '-'}({t['weights']})" for t in trec))
    writers = {o: SL.RowWriter(files[o]) for o in outputs}
    accs = {s: NL.U.GlobalAccumulator() for s in series} if scoring else None
    has_rows = [False]

    def on_batch(items, preds, Y, M):
        stored = {}
        if preds["causal_mean"] is not None:
            stored["causal_mean"] = preds["causal_mean"].astype(np.float16)
        if preds["la"] is not None:
            stored["la"] = preds["la"].astype(np.float16)
        for o, arr in stored.items():
            for j, (_k, g) in enumerate(items):
                writers[o].write(g, arr[j])
        for w in writers.values():
            w.flush()
        if scoring:
            cols = {f"causal{i}": P for i, P in enumerate(preds["causal"])}
            cols.update({o: arr.astype(np.float32) for o, arr in stored.items()})   # score what is stored (fp16)
            for si, s in enumerate(series):
                P = cols[s]
                for j, (_k, g) in enumerate(items):
                    if M[j].any():
                        has_rows[0] = True
                    accs[s].add(Y[j], P[j], M[j])
                    moments[g, si] = NL.seq_moments(Y[j:j + 1], P[j:j + 1], M[j:j + 1])[0]
            SL.save_npy_atomic(mom_path, moments)
        for _k, g in items:
            done[g] = 1
        SL.save_npy_atomic(done_path, done)

    t0 = time.time()
    try:
        if todo:
            stream_batches(reader, kind, todo, causal, la, batch, chunk, on_batch, log=log)
    finally:
        for w in writers.values():
            w.close()
    rec = dict(time=_dt.datetime.now().isoformat(timespec="seconds"), argv=argv, n_requested=len(groups),
               n_skipped_done=skipped, n_written=len(todo), groups=SL.ranges(todo), batch=batch, chunk=chunk,
               seconds=round(time.time() - t0, 1), rss_gb=NL.rss_gb())
    if scoring and todo and has_rows[0]:
        rec["wp_official"] = {}
        for s in series:
            r = accs[s].result()
            rec["wp_official"][s] = dict(wp=r["weighted_pearson"], t0=r["t0"], t1=r["t1"], rows=r["selected_rows"])
        log("official WP on this pass's valid groups: " + ", ".join(f"{s} {v['wp']:.6f}" for s, v in rec["wp_official"].items()))
    man["passes"].append(rec)
    cov = np.where(done > 0)[0]
    man["covered"] = int(len(cov))
    man["covered_ranges"] = SL.ranges(cov.tolist())
    if scoring and len(cov):
        try:
            man["wp_covered_from_moments"] = {s: _wp_from_moments(moments[cov, si]) for si, s in enumerate(series)}
        except Exception as e:  # noqa: BLE001
            man["wp_covered_from_moments"] = repr(e)
    man["file_md5"] = {o: NL.md5_file(files[o]) for o in outputs}
    SL.write_json_atomic(man_path, man)
    log(f"done: {len(todo)} groups written in {rec['seconds']}s; coverage {len(cov)}/{n}; manifest {man_path}")
    return man


# ----------------------------------------------------------------------------------------------- CLI
def _parse_ckpt_spec(s: str, default_weights: str):
    if "@" in s:
        p, w = s.rsplit("@", 1)
        if w in ("ema", "raw", "auto"):
            return p, w
    return s, default_weights


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=["train", "valid"])
    ap.add_argument("--groups", default="all", help="all | first:N | a:b | R | H | 3,7,1 | @list.json")
    ap.add_argument("--out-dir", default=str(NL.TOOLKIT / "labels"))
    ap.add_argument("--tag", default=None, help="file prefix (default: the kind)")
    ap.add_argument("--causal", nargs="*", default=[], help="nextlib checkpoints (PATH or PATH@ema|raw|auto)")
    ap.add_argument("--causal-weights", default="ema", choices=["ema", "raw", "auto"])
    ap.add_argument("--la", default=None, help="CoLA student checkpoint (train_cola.py)")
    ap.add_argument("--la-teacher", default=None, help="teacher file (default: teacher_<name> next to --la)")
    ap.add_argument("--la-weights", default="raw", choices=["raw", "ema", "auto"],
                    help="student weights producing z for the teacher (raw = as in CoLA training)")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--resume", action="store_true", help="continue an existing label set (same teachers)")
    return ap.parse_args(argv)


def main(argv=None):
    a = parse(argv)
    device = torch.device(a.device)
    groups = parse_groups(a.groups, a.kind)
    out_dir = NL.assert_safe_output(Path(a.out_dir))
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = a.tag or a.kind
    logf = open(NL.assert_safe_output(out_dir / f"{tag}_log.txt"), "a", encoding="utf-8")

    def log(*m):
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] " + " ".join(str(x) for x in m)
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    log(f"write_labels {' '.join(sys.argv if argv is None else ['write_labels.py'] + list(argv))}")
    causal = []
    for s in a.causal:
        p, w = _parse_ckpt_spec(s, a.causal_weights)
        t = CausalTeacher(p, weights=w, device=device)
        log(f"causal teacher {p} weights {t.weights} md5 {t.meta['md5']} arch {t.meta['arch']} "
            f"trained_on_valid {'unknown' if t.trained_on_valid is None else len(t.trained_on_valid)}")
        causal.append(t)
    la = None
    if a.la:
        la = LookAheadTeacher(a.la, a.la_teacher, weights=a.la_weights, device=device)
        log(f"look-ahead teacher: student {a.la} ({la.weights}) teacher {la.tmeta.get('path')} md5 {la.tmeta.get('md5')} "
            f"K {la.teacher.K} trained_on_valid {'unknown' if la.trained_on_valid is None else len(la.trained_on_valid)}")
    try:
        man = write_labels(a.kind, groups, causal, la, out_dir, tag, a.batch, a.chunk, a.resume, log=log,
                           argv=sys.argv if argv is None else list(argv))
    finally:
        logf.close()
    return man


if __name__ == "__main__":
    main()
