"""softlabels -- teacher-label ("soft label") training for the toolkit (jy447-style label engineering).

Label files
  .npy arrays (n_kind, 20000, 2) -- fp16 when written by write_labels.py / ft_cola.py (any float dtype is read) --
  indexed by the parquet row-group index g of their kind ('train': 10,607 sequences, 'valid': 1,873). Rows of
  groups that were never written are NaN. Each file has a sidecar <stem>.json (format 'softlabels-v1'):
      kind, n, shape, dtype, coverage (a file of n uint8 flags, 1 = written; relative to the sidecar),
      producers [{id, role, path, md5, trained_on_valid: [g...] | null (unknown)}],
      group_producers: 'all' (every producer made every covered row: a mean / a single teacher) or a file of
                       n int16 producer indices (-1 = none; the cross-fitted file of ft_cola.py), cross_fitted.
  Reads are positioned file reads of single rows (the files are standard .npy, np.load(mmap_mode='r') reads them
  identically -- test_softlabels check 2 compares against it); the trainer does not memory-map them, so on Windows the
  process working set does not grow with the 0.85 GB train files.

Pieces
  LabelSource          : per kind, a weighted sum of label files  L = sum_i w_i * float32(file_i[g])  in float32,
                         in the given order (train_distill: (1 - w_la) * causal_mean + w_la * la). Zero-weight files
                         are dropped. get()/batch() raise NonFiniteLabel on NaN/inf (missing rows are NaN).
  SoftBatchLoader      : NL.BatchLoader + b['L'] (B, 20000, 2) float32 looked up by the batch's own (kind, g) items
                         (in the background loader thread), so shuffling and the last partial batch are handled.
  mix_targets          : yt = alpha * clip(y) + (1 - alpha) * clip(L)       (alpha >= 1 -> clip(y) itself)
  compute_loss_soft    : NL.compute_loss with yt as the level-MSE target and the Pearson target; every weight
                         ((|yc|+floor)*s, |yc|*s, batch_wsum) and the jump/delta aux terms stay on the HARD label.
                         Same ops in the same order as NL.compute_loss (level, aux, corr), so y_tgt=None or
                         y_tgt=clip(y) reproduces its values AND its autograd graph bit for bit, norm 'chunk' and 'batch'.
  fit_soft             : trainloop.fit with the target swap as the only change (same optimizer, schedule, AMP, EMA,
                         logging line, evaluation on hard labels, checkpoints, export).
  check_training_labels: refuses (SystemExit) missing / non-finite labels, and for VALID sequences labels that are not
                         cross-fitted: every producer of g's label must be known (provenance) never to have trained on
                         g, nor on any evaluation sequence. (A train-only teacher qualifies for every valid sequence; the
                         5 fold models of ft_cola.py qualify for the R sequences they did not train on.)
  valid_provenance     : the valid groups a checkpoint's weights were trained on ([] = train-only, None = unknown),
                         from its run's config.json / split.json (recursing through ft --init / --resume chains, and
                         through the 'parents' of the soft-label scripts' own records: train_distill / ft_distill /
                         ft_cola record trained_on_valid = own valid items + label producers + every parent's chain).
"""
from __future__ import annotations

import copy
import json
import math
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import nextlib as NL
import trainloop as TL

SEQ = NL.SEQ_LEN
N_KIND = {"train": 10607, "valid": NL.N_VALID}
FORMAT = "softlabels-v1"
_READER = None


def shared_reader() -> NL.SeqReader:
    """one process-wide NL.SeqReader (each instance holds ~1 GB of parquet metadata)."""
    global _READER
    if _READER is None:
        _READER = NL.SeqReader()
    return _READER


# ----------------------------------------------------------------------------------------------- npy row files
def npy_layout(path) -> Tuple[tuple, np.dtype, int]:
    """(shape, dtype, data offset) of a C-order .npy file."""
    with open(path, "rb") as f:
        ver = np.lib.format.read_magic(f)
        if ver == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        else:
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(f)
        off = f.tell()
    if fortran:
        raise ValueError(f"{path}: Fortran-order arrays are not supported")
    return tuple(shape), np.dtype(dtype), off


def create_rows_file(path, n: int, dtype=np.float16, fill=np.nan, rows_per_write: int = 64) -> Path:
    """New .npy (n, SEQ, 2) filled with `fill`, written with plain sequential file writes (no memory map).
    Refuses to overwrite."""
    path = NL.assert_safe_output(Path(path))
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    dt = np.dtype(dtype).newbyteorder("<") if np.dtype(dtype).byteorder == ">" else np.dtype(dtype)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.lib.format.write_array_header_1_0(f, {"descr": np.lib.format.dtype_to_descr(dt), "fortran_order": False,
                                                 "shape": (int(n), SEQ, 2)})
        blk = np.full((rows_per_write, SEQ, 2), fill, dt).tobytes()
        row = SEQ * 2 * dt.itemsize
        left = int(n)
        while left > 0:
            k = min(left, rows_per_write)
            f.write(blk[: k * row])
            left -= k
    os.replace(tmp, path)
    return path


class RowWriter:
    """Positioned writes of whole sequences (rows g) into an existing (n, SEQ, 2) .npy file."""

    def __init__(self, path):
        self.path = Path(NL.assert_safe_output(Path(path)))
        self.shape, self.dtype, self.off = npy_layout(self.path)
        assert len(self.shape) == 3 and self.shape[1:] == (SEQ, 2), self.shape
        self.n = self.shape[0]
        self.row = SEQ * 2 * self.dtype.itemsize
        self.fh = open(self.path, "r+b")

    def write(self, g: int, arr: np.ndarray):
        g = int(g)
        if not 0 <= g < self.n:
            raise IndexError(g)
        a = np.ascontiguousarray(np.asarray(arr).astype(self.dtype, copy=False))
        assert a.shape == (SEQ, 2), a.shape
        self.fh.seek(self.off + g * self.row)
        self.fh.write(a.tobytes())

    def flush(self, fsync: bool = True):
        self.fh.flush()
        if fsync:
            os.fsync(self.fh.fileno())

    def close(self):
        if self.fh and not self.fh.closed:
            self.flush()
            self.fh.close()


def save_npy_atomic(path, arr):
    path = NL.assert_safe_output(Path(path))
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def write_json_atomic(path, obj):
    path = NL.assert_safe_output(Path(path))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=NL._json_default), encoding="utf-8")
    os.replace(tmp, path)


def sidecar_path(npy_path) -> Path:
    p = Path(npy_path)
    return p.with_name(p.stem + ".json")


def ranges(groups: Iterable[int]) -> List[List[int]]:
    """sorted ints -> [[a, b], ...] inclusive runs (compact JSON)."""
    out: List[List[int]] = []
    for g in sorted(int(x) for x in groups):
        if out and g == out[-1][1] + 1:
            out[-1][1] = g
        else:
            out.append([g, g])
    return out


# ----------------------------------------------------------------------------------------------- provenance
def _resolve_path(p: str) -> Optional[Path]:
    q = Path(p)
    for c in ([q] if q.is_absolute() else [NL.TOOLKIT / q, Path.cwd() / q, NL.REPO / q]):
        if c.exists():
            return c.resolve()
    return None


def _run_dir_of(ckpt: Path) -> Optional[Path]:
    for d in (ckpt.parent.parent, ckpt.parent):
        if (d / "config.json").exists():
            return d
    return None


def valid_provenance(ckpt_path, _depth: int = 0) -> Optional[List[int]]:
    """Sorted valid row-groups the checkpoint's weights were (directly or through --init/--resume) trained on.
    [] = never trained on a valid sequence; None = unknown (no run config, unknown script, too deep, alias inits
    such as ckbest/epoch5 which trained on valid R). Only reads files."""
    if _depth > 8 or ckpt_path is None:
        return None
    p = _resolve_path(str(ckpt_path))
    if p is None:
        return None
    run = _run_dir_of(p)
    if run is None:
        return None
    try:
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    args = cfg.get("args") or {}
    vp = cfg.get("valid_provenance")
    if isinstance(vp, dict):                         # written by the soft-label scripts
        tv = vp.get("trained_on_valid")
        if tv is None:
            return None
        # + the checkpoints the weights descend from: the recorded 'parents' (resolved --init / --resume / CoLA init
        # paths), or for records without that key the run's --init / --resume args. So a record that left a parent
        # out can never make a checkpoint look cleaner than its chain (an unresolvable parent -> unknown).
        parents = vp["parents"] if "parents" in vp else [args.get("init"), args.get("resume")]
        own = {int(g) for g in tv}
        for par in parents or []:
            if not par:
                continue
            pp = valid_provenance(par, _depth + 1)
            if pp is None:
                return None
            own |= set(pp)
        return sorted(own)
    argv = cfg.get("argv") or []
    script = Path(str(argv[0])).name if argv else ""
    split = {}
    if (run / "split.json").exists():
        try:
            split = json.loads((run / "split.json").read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            split = {}
    own: Optional[set] = None
    parents: List[str] = []
    if script in ("train_member.py", "train_cola.py"):
        parents = [args["resume"]] if args.get("resume") else []
        items = split.get("items")
        if args.get("no_include_valid"):
            own = set()
        elif items is not None:
            own = {int(g) for k, g in items if k == "valid"}
        elif split.get("n_valid_in_train", None) == 0:
            own = set()
        else:                                        # every valid sequence outside H (superset; H is never trained)
            Hs = set(NL.heldout_groups())
            own = {g for g in range(NL.N_VALID) if g not in Hs}
    elif script == "ft_valid.py":
        if "train_groups" not in split or not args.get("init"):
            return None
        own = {int(g) for g in split["train_groups"]}
        parents = [args["init"]] + ([args["resume"]] if args.get("resume") else [])
    else:
        return None
    for par in parents:
        pp = valid_provenance(par, _depth + 1)
        if pp is None:
            return None
        own |= set(pp)
    return sorted(own)


def provenance_union(*provs) -> Optional[List[int]]:
    """union of valid-provenance lists; None (unknown) if any of them is None."""
    out: set = set()
    for p in provs:
        if p is None:
            return None
        out |= {int(g) for g in p}
    return sorted(out)


def weights_parents(paths) -> Tuple[Optional[List[int]], List[str]]:
    """The checkpoints a run's weights descend from (--init / --resume / CoLA init; empty entries skipped):
    (union of their valid provenance, None if any is unknown; their resolved paths, recorded in the run's
    config.json valid_provenance['parents'] so valid_provenance() follows them)."""
    ps = [p for p in paths if p]
    rp = provenance_union(*[valid_provenance(p) for p in ps])
    res = []
    for p in ps:
        q = _resolve_path(str(p))
        res.append(str(q) if q is not None else str(p))
    return rp, res


# ----------------------------------------------------------------------------------------------- label files
class NonFiniteLabel(ValueError):
    pass


class LabelFile:
    """One label .npy (n, SEQ, 2) + its sidecar (optional). Thread-safe positioned row reads."""

    def __init__(self, path, expected_kind: Optional[str] = None, expected_n: Optional[int] = None):
        self.path = Path(path).resolve()
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        self.shape, self.dtype, self.off = npy_layout(self.path)
        if len(self.shape) != 3 or self.shape[1:] != (SEQ, 2):
            raise ValueError(f"{self.path}: shape {self.shape} is not (n, {SEQ}, 2)")
        self.n = self.shape[0]
        self.row = SEQ * 2 * self.dtype.itemsize
        sc = sidecar_path(self.path)
        self.meta = json.loads(sc.read_text(encoding="utf-8")) if sc.exists() else None
        # 'trainswap' (instrument-swapped train sequences) uses label files written with kind 'train', same index g
        expected_kind = {"trainswap": "train"}.get(expected_kind, expected_kind)
        self.kind = (self.meta or {}).get("kind", expected_kind)
        if expected_kind is not None and self.kind != expected_kind:
            raise ValueError(f"{self.path}: sidecar kind {self.kind!r} != {expected_kind!r}")
        if expected_n is None and self.kind in N_KIND:
            expected_n = N_KIND[self.kind]
        if expected_n is not None and self.n != expected_n:
            raise ValueError(f"{self.path}: {self.n} rows, expected {expected_n} for kind {self.kind!r} "
                             f"(label files are indexed by the row-group index g)")
        self.coverage = None
        self.group_producer = None
        self.producers: List[dict] = []
        if self.meta:
            cov = self.meta.get("coverage")
            if cov:
                c = np.load(self.path.parent / cov)
                if c.shape != (self.n,):
                    raise ValueError(f"coverage file {cov} has shape {c.shape}")
                self.coverage = c.astype(bool)
            self.producers = list(self.meta.get("producers") or [])
            gp = self.meta.get("group_producers", "all")
            if gp != "all":
                a = np.load(self.path.parent / gp)
                if a.shape != (self.n,):
                    raise ValueError(f"group_producers file {gp} has shape {a.shape}")
                self.group_producer = a.astype(np.int64)
        self._tv = [None if p.get("trained_on_valid") is None else frozenset(int(g) for g in p["trained_on_valid"])
                    for p in self.producers]
        self._fh = open(self.path, "rb")
        self._lock = threading.Lock()

    def read(self, g: int) -> np.ndarray:
        g = int(g)
        if not 0 <= g < self.n:
            raise IndexError(f"{self.path.name}: group {g} outside 0..{self.n - 1}")
        with self._lock:
            self._fh.seek(self.off + g * self.row)
            buf = self._fh.read(self.row)
        return np.frombuffer(buf, self.dtype).reshape(SEQ, 2)

    def covered(self, g: int) -> Optional[bool]:
        """True/False from the coverage file; None if the file has no coverage record."""
        return None if self.coverage is None else bool(self.coverage[int(g)])

    def producers_of(self, g: int) -> List[Tuple[dict, Optional[frozenset]]]:
        if self.meta is None:
            return []
        if self.group_producer is None:
            return list(zip(self.producers, self._tv))
        i = int(self.group_producer[int(g)])
        return [] if i < 0 else [(self.producers[i], self._tv[i])]

    def md5(self) -> str:
        return NL.md5_file(self.path)

    def describe(self) -> dict:
        return dict(path=str(self.path), shape=list(self.shape), dtype=str(self.dtype), kind=self.kind,
                    sidecar=str(sidecar_path(self.path)) if self.meta else None,
                    covered=None if self.coverage is None else int(self.coverage.sum()),
                    cross_fitted=(self.meta or {}).get("cross_fitted"),
                    producers=[dict(id=p.get("id"), role=p.get("role"), path=p.get("path"), md5=p.get("md5"),
                                    n_trained_on_valid=None if p.get("trained_on_valid") is None
                                    else len(p["trained_on_valid"])) for p in self.producers])

    def close(self):
        try:
            self._fh.close()
        except Exception:  # noqa: BLE001
            pass


class LabelSource:
    """kind -> weighted sum of label files. spec: {'train': [(path, w), ...], 'valid': [...]}."""

    def __init__(self, spec: Dict[str, Sequence[Tuple[object, float]]], expected_n: Optional[Dict[str, int]] = None):
        self.parts: Dict[str, List[Tuple[LabelFile, float]]] = {}
        for kind, comps in spec.items():
            lst = []
            for p, w in comps:
                w = float(w)
                if not math.isfinite(w):
                    raise ValueError(f"non-finite label weight {w}")
                if w == 0.0:
                    continue
                lst.append((LabelFile(p, kind, (expected_n or {}).get(kind)), w))
            if lst:
                self.parts[kind] = lst

    @classmethod
    def mixed(cls, kind: str, causal: Optional[str], la: Optional[str], w_la: float, **kw) -> "LabelSource":
        """(1 - w_la) * causal + w_la * la (a missing path is only allowed with zero weight)."""
        if not 0.0 <= w_la <= 1.0:
            raise ValueError("w_la must be in [0, 1]")
        comps = []
        for p, w, name in ((causal, 1.0 - w_la, "causal"), (la, w_la, "la")):
            if w != 0.0 and not p:
                raise ValueError(f"{name} labels needed for weight {w}")
            if p and w != 0.0:
                comps.append((p, w))
        return cls({kind: comps}, **kw)

    def kinds(self) -> List[str]:
        return list(self.parts)

    def get(self, kind: str, g: int, check: bool = True) -> np.ndarray:
        if kind not in self.parts:
            raise KeyError(f"no labels for kind {kind!r} (have {self.kinds()})")
        out = None
        for lf, w in self.parts[kind]:
            a = lf.read(g).astype(np.float32)
            t = np.float32(w) * a
            out = t if out is None else out + t
        if check and not np.isfinite(out).all():
            bad = int((~np.isfinite(out)).sum())
            raise NonFiniteLabel(f"label of ({kind}, {g}) has {bad} non-finite values (missing / NaN / inf)")
        return out

    def batch(self, items: Sequence[Tuple[str, int]], check: bool = True) -> np.ndarray:
        return np.stack([self.get(k, g, check) for k, g in items])

    def describe(self) -> dict:
        return {k: [dict(weight=w, **lf.describe()) for lf, w in v] for k, v in self.parts.items()}

    def short(self) -> str:
        return "; ".join(f"{k}: " + " + ".join(f"{w:g}*{lf.path.name}" for lf, w in v) for k, v in self.parts.items())

    def close(self):
        for v in self.parts.values():
            for lf, _ in v:
                lf.close()


def check_training_labels(labels: LabelSource, items: Sequence[Tuple[str, int]], eval_groups: Sequence[int],
                          strict_valid: bool = True, strict_train: bool = False, scan: bool = True,
                          log=print) -> dict:
    """Refuse (SystemExit) to train on a sequence whose label is missing (coverage flag 0 / no labels for its kind)
    or non-finite, or -- for valid sequences when strict_valid -- not cross-fitted: a producer with unknown
    provenance, a producer that trained on that sequence, or a producer that trained on an evaluation sequence.
    Train sequences: a producer that trained on an evaluation sequence is refused; unknown provenance is refused
    with strict_train, else counted as a warning. scan: read every label row once (finite check)."""
    E = frozenset(int(g) for g in eval_groups)
    errors: List[str] = []
    warn_unknown = 0
    n_scanned = 0
    t0 = time.time()
    for kind, g in items:
        g = int(g)
        n_before = len(errors)
        if kind not in labels.parts:
            errors.append(f"({kind},{g}): no label files for kind {kind!r}")
            continue
        for lf, _w in labels.parts[kind]:
            cv = lf.covered(g)
            if cv is False:
                errors.append(f"({kind},{g}): not covered by {lf.path.name}")
                continue
            prods = lf.producers_of(g)
            if not prods:
                if kind == "valid" and strict_valid:
                    errors.append(f"({kind},{g}): {lf.path.name} has no producer record (provenance unknown)")
                elif kind == "train" and strict_train:
                    errors.append(f"({kind},{g}): {lf.path.name} has no producer record")
                else:
                    warn_unknown += 1
            for p, tv in prods:
                pid = p.get("id") or p.get("path")
                if tv is None:
                    if (kind == "valid" and strict_valid) or (kind == "train" and strict_train):
                        errors.append(f"({kind},{g}): producer {pid} of {lf.path.name} has unknown provenance")
                    else:
                        warn_unknown += 1
                    continue
                if kind == "valid" and g in tv:
                    errors.append(f"({kind},{g}): NOT cross-fitted -- producer {pid} of {lf.path.name} trained on it")
                leak = E & tv
                if leak:
                    errors.append(f"({kind},{g}): producer {pid} of {lf.path.name} trained on {len(leak)} evaluation "
                                  f"sequence(s), e.g. {sorted(leak)[:3]}")
        if scan and len(errors) == n_before:
            try:
                labels.get(kind, g, check=True)
                n_scanned += 1
            except NonFiniteLabel as e:
                errors.append(str(e))
    rec = dict(n_items=len(items), n_eval=len(E), n_scanned=n_scanned, n_errors=len(errors),
               unknown_provenance_warnings=warn_unknown, seconds=round(time.time() - t0, 1),
               labels=labels.short(), first_errors=errors[:10])
    if errors:
        log(f"LABEL CHECK FAILED ({len(errors)} problems): " + " | ".join(errors[:6]))
        raise SystemExit(f"refusing to train: {len(errors)} label problems, e.g. {errors[0]}")
    if warn_unknown:
        log(f"label check: WARNING {warn_unknown} (sequence, producer) pairs with unknown provenance (train labels)")
    log(f"label check OK: {len(items)} sequences, {n_scanned} label rows scanned finite, eval-leak free "
        f"({rec['seconds']}s)")
    return rec


def union_provenance(labels: LabelSource, items: Sequence[Tuple[str, int]]) -> Optional[List[int]]:
    """valid groups that influenced the labels of `items` (producers' training sets); None if any is unknown."""
    out: set = set()
    seen = set()
    for kind, g in items:
        for lf, _ in labels.parts.get(kind, []):
            prods = lf.producers_of(int(g))
            if not prods:
                return None
            for p, tv in prods:
                if tv is None:
                    return None
                key = (str(lf.path), p.get("id"), p.get("path"))
                if key not in seen:
                    seen.add(key)
                    out |= set(tv)
    return sorted(out)


# ----------------------------------------------------------------------------------------------- loader
class SoftBatchLoader(NL.BatchLoader):
    """NL.BatchLoader + b['L'] (B, SEQ, 2) float32 from `labels`, looked up by b['items'] (same order as X/Y)."""

    def __init__(self, reader, items, batch_size: int, labels: LabelSource, shuffle_seed=None, prefetch: int = 2,
                 cache=None, drop_last: bool = False):
        super().__init__(reader, items, batch_size, shuffle_seed=shuffle_seed, prefetch=prefetch, cache=cache,
                         drop_last=drop_last)
        self.labels = labels

    def _load(self, batch):
        b = super()._load(batch)
        b["L"] = self.labels.batch(b["items"], check=True)
        for i, (kind, _) in enumerate(b["items"]):
            if kind == "trainswap":
                b["Y"][i] = swap_hard_label(b["X"][i], b["L"][i])
        return b


SWAP_MK = np.float32(-5.19934)


def swap_hard_label(X: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Pseudo-hard label for an instrument-swapped sequence (its real Y belongs to the other instrument): true targets
    are constant between target-change markers (a6 == -5.19934), so take the soft label's mean over each hold segment.
    Used only where the trainer reads the HARD label (row weights, jump / delta aux terms, hard-loss logging)."""
    mk = np.abs(X[:, 110] - SWAP_MK) < 1e-3
    seg = np.cumsum(mk)
    n = int(seg[-1]) + 1
    cnt = np.bincount(seg, minlength=n).astype(np.float64)
    out = np.empty_like(L, dtype=np.float32)
    for k in range(L.shape[1]):
        out[:, k] = (np.bincount(seg, weights=L[:, k].astype(np.float64), minlength=n) / cnt)[seg]
    return out


# ----------------------------------------------------------------------------------------------- loss
def hold_gate(Y: torch.Tensor, L: torch.Tensor, tau: float) -> torch.Tensor:
    """GTA (2026-11-12) per-row truth gate (B, T, K): g = exp(-d^2 / (2 tau^2)), d = |TRUE level of the row's hold -
    mean of the soft label over that hold|; holds = runs of equal (clipped) true target per target column. Explainable
    holds (the teachers' view lands near the realized level) -> g ~ 1, surprising holds (unpredictable noise) -> g ~ 0.
    Constant within a hold, so a gated target stays piecewise constant and jumps exactly at the change row."""
    Yc = Y.clamp(-2.0, 2.0).float()
    Lc = L.clamp(-2.0, 2.0).float()
    st = torch.ones(Yc.shape, dtype=torch.long, device=Y.device)
    st[:, 1:] = (Yc[:, 1:] != Yc[:, :-1]).long()
    seg = st.cumsum(1) - 1
    sums = torch.zeros_like(Lc).scatter_add_(1, seg, Lc)
    cnt = torch.zeros_like(Lc).scatter_add_(1, seg, torch.ones_like(Lc))
    d = Yc - torch.gather(sums / cnt.clamp_min(1.0), 1, seg)
    return torch.exp(-(d * d) / (2.0 * float(tau) ** 2))


def gta_lambda(gta: Optional[dict], step: int, total_steps: int) -> float:
    """GTA truth share: 0 until start * total, linear to lam at end * total, flat after."""
    if not gta:
        return 0.0
    p = step / max(1, total_steps)
    s, e, m = float(gta["start"]), float(gta["end"]), float(gta["lam"])
    if p <= s:
        return 0.0
    return m if p >= e else m * (p - s) / max(1e-9, e - s)


def gta_targets(Y: torch.Tensor, L: torch.Tensor, G: torch.Tensor, lam: float) -> torch.Tensor:
    """yt = (1 - lam * g) * clip(L) + lam * g * clip(y)."""
    a = lam * G
    return (1.0 - a) * L.clamp(-2.0, 2.0) + a * Y.clamp(-2.0, 2.0)


def change_consistency(pred: torch.Tensor, yt: torch.Tensor, X: torch.Tensor, G: torch.Tensor,
                       row_ok: torch.Tensor) -> torch.Tensor:
    """GTA change-consistency loss on one chunk: at a6 marker rows (some target changes here; observable), the model's
    own step pred[t] - pred[t-1] must match the target's step yt[t] - yt[t-1], weighted by the gate of the new hold
    (explainable jumps only). pred/yt/G (B, C, 2), X raw rows (B, C, 112), row_ok (B, C) bool (past warm-up)."""
    mk = ((X[:, 1:, NL.A6_COL_RAW] - NL.MARKER_VALUE).abs() < NL.MARKER_TOL) & row_ok[:, 1:]
    w = G[:, 1:] * mk[..., None].float()
    dp = pred[:, 1:].float() - pred[:, :-1].float()
    dt = yt[:, 1:].float() - yt[:, :-1].float()
    return (w * (dp - dt) ** 2).sum() / w.sum().clamp_min(1.0)


def mix_targets(Y: torch.Tensor, L: torch.Tensor, alpha: float) -> torch.Tensor:
    """yt = alpha*clip(y) + (1-alpha)*clip(L); alpha >= 1 returns clip(y) itself."""
    yc = Y.clamp(-2.0, 2.0)
    if alpha >= 1.0:
        return yc
    return alpha * yc + (1.0 - alpha) * L.clamp(-2.0, 2.0)


def annealed_alpha(alpha: float, alpha_end: Optional[float], step: int, total_steps: int) -> float:
    """Teacher annealing (BAM!, Clark et al. 2019): the truth share of the target ramps linearly per optimizer step
    from `alpha` (step 0) to `alpha_end` (last step), so the student learns from the teacher early and from the true
    targets late. alpha_end None -> constant alpha (the pre-2026-11-11 behaviour, bit for bit)."""
    if alpha_end is None:
        return alpha
    p = min(1.0, max(0.0, step / max(1, total_steps)))
    return alpha + (alpha_end - alpha) * p


def compute_loss_soft(pred, p_logits, delta, y, y_tgt, s, cfg: NL.LossCfg, batch_wsum: Optional[torch.Tensor] = None,
                      aux_mask: Optional[torch.Tensor] = None, want_hard: bool = True):
    """NL.compute_loss with y_tgt (soft target, clipped here) as the level-MSE target and the Pearson target.
    Weights (|yc|+floor)*s (level), |yc|*s (Pearson), batch_wsum (norm 'batch', computed by the caller from the HARD
    y exactly as trainloop.fit does) and the jump-BCE / delta-Huber aux terms all use the HARD label y.
    The ops are NL.compute_loss's, in its order (level, aux, corr), so y_tgt None / clip(y) gives its values and
    autograd graph bit for bit. parts: level/jump/delta/corr (as returned by NL.compute_loss; level and corr are
    the soft ones) + hard_total/hard_level/hard_corr (= NL.compute_loss on the hard label, detached; computed under
    no_grad only when the target is soft)."""
    eps = cfg.eps
    tw = tuple(float(v) for v in getattr(cfg, "target_weights", (1.0, 1.0)))

    def _mix(a, b):                      # (1, 1): the original 0.5 * (a + b), bit for bit
        return 0.5 * (a + b) if tw == (1.0, 1.0) else 0.5 * (tw[0] * a + tw[1] * b)

    yc = y.clamp(-2.0, 2.0)
    hard = y_tgt is None
    yt = yc if hard else y_tgt.clamp(-2.0, 2.0)
    m = s.unsqueeze(-1).to(pred.dtype)
    hl = getattr(pred, "hl_logits", None)
    err = (pred - yt).square() if (hl is None or cfg.hl_weight <= 0) else cfg.hl_weight * NL.hl_ce(hl, yt, pred.hl_support, cfg.hl_sigma)
    w_mse = (yc.abs() + cfg.w_floor) * m
    if cfg.norm == "chunk":
        den = w_mse.sum(dim=(0, 1)).clamp_min(eps)
    elif cfg.norm == "batch":
        assert batch_wsum is not None
        den = batch_wsum.clamp_min(eps)
    else:
        raise ValueError(cfg.norm)
    loss_level = _mix((w_mse[..., 0] * err[..., 0]).sum() / den[0], (w_mse[..., 1] * err[..., 1]).sum() / den[1])
    zero = torch.zeros((), device=pred.device, dtype=torch.float32)
    loss_jump, loss_delta, loss_corr = zero, zero, zero
    if (cfg.lambda_jump > 0 or cfg.lambda_delta > 0) and p_logits is not None:          # hard label (as NL)
        mb = (s > 0) if aux_mask is None else aux_mask.bool()
        dy = yc[:, 1:] - yc[:, :-1]
        adj = (mb[:, 1:] & mb[:, :-1]).to(pred.dtype)
        q = (dy.abs() > cfg.tau).to(pred.dtype)
        if cfg.lambda_jump > 0:
            pw = torch.tensor(list(cfg.pos_weight), device=pred.device, dtype=pred.dtype)
            bce = F.binary_cross_entropy_with_logits(p_logits[:, 1:], q, pos_weight=pw, reduction="none")
            den_adj = adj.sum().clamp_min(eps)
            loss_jump = _mix((adj * bce[..., 0]).sum() / den_adj, (adj * bce[..., 1]).sum() / den_adj)
        if cfg.lambda_delta > 0 and delta is not None:
            hub = F.huber_loss(delta[:, 1:], dy, delta=cfg.huber_delta, reduction="none")
            wd = q * adj.unsqueeze(-1)
            parts_d = []
            for j in range(2):
                dj = wd[..., j].sum()
                parts_d.append((wd[..., j] * hub[..., j]).sum() / dj if dj > 0 else zero)
            loss_delta = _mix(parts_d[0], parts_d[1])
    if cfg.lambda_corr > 0:
        w_corr = yc.abs() * m
        cl = []
        for j in range(2):
            w = w_corr[..., j]
            W = w.sum().clamp_min(eps)
            yj, pj = yt[..., j], pred[..., j]
            ym = (w * yj).sum() / W
            pm = (w * pj).sum() / W
            yc_, pc_ = yj - ym, pj - pm
            cov = (w * pc_ * yc_).sum()
            vp = (w * pc_.square()).sum()
            vy = (w * yc_.square()).sum()
            cl.append(1.0 - cov / (torch.sqrt(vp * vy + eps) + eps))
        loss_corr = _mix(cl[0], cl[1])
    total = loss_level + cfg.lambda_jump * loss_jump + cfg.lambda_delta * loss_delta + cfg.lambda_corr * loss_corr
    if getattr(cfg, "lambda_rank", 0.0) > 0:     # ordering of the soft target, weights on the hard label
        total = total + cfg.lambda_rank * NL.rank_loss(pred, yt, yc, s, cfg)
    if getattr(cfg, "lambda_move_seq", 0.0) > 0 or getattr(cfg, "lambda_dir", 0.0) > 0:
        l_mseq, l_dir = NL.move_dir_loss(pred, yt, yc, s, cfg)
        total = total + getattr(cfg, "lambda_move_seq", 0.0) * l_mseq + getattr(cfg, "lambda_dir", 0.0) * l_dir
    if getattr(cfg, "lambda_level", 0.0) > 0:    # level head (level.py): CE of the TRUE tick level (hard label)
        import level as LV
        total = total + cfg.lambda_level * LV.level_ce(y, s, mode=getattr(cfg, "level_weight", "uniform"),
                                                       floor=getattr(cfg, "level_floor", 0.1))
    if getattr(cfg, "lambda_stair", 0.0) > 0 or getattr(cfg, "lambda_jumpk", 0.0) > 0:
        import latch as LT                       # Lattice Latch: staircase on the HARD label (not the soft target)
        total = total + LT.latch_loss(y, s, cfg)
    parts = dict(level=loss_level, jump=loss_jump, delta=loss_delta, corr=loss_corr)
    if want_hard:
        if hard:
            parts.update(hard_total=total.detach(), hard_level=loss_level.detach(), hard_corr=loss_corr.detach())
        else:
            with torch.no_grad():
                ht, hp = NL.compute_loss(pred, p_logits, delta, y, s, cfg, batch_wsum, aux_mask)
            parts.update(hard_total=ht.detach(), hard_level=hp["level"].detach(), hard_corr=hp["corr"].detach())
    return total, parts


# ----------------------------------------------------------------------------------------------- fit
def _check_batch_labels(b, labels: LabelSource, log, run):
    """dry-run self-check: b['L'] == the label files' rows of b['items'] read directly (fresh LabelFile handles)."""
    worst = 0.0
    for j, (kind, g) in enumerate(b["items"]):
        ref = None
        for lf, w in labels.parts[kind]:
            a = np.load(lf.path, mmap_mode="r")[int(g)].astype(np.float32)
            t = np.float32(w) * a
            ref = t if ref is None else ref + t
        worst = max(worst, float(np.abs(ref - b["L"][j]).max()))
    rec = dict(items=[list(it) for it in b["items"]], max_abs_label_err_vs_memmap=worst, labels=labels.short(),
               label_absmean=float(np.abs(b["L"]).mean()))
    log(f"label check (dry run, first batch): {rec}")
    assert worst == 0.0
    run.save_json("dryrun_label_check.json", rec)


HARD_KEYS = ("hard_total", "hard_level", "hard_corr")
ILV_HALO = 256          # interleaved TBPTT: EMA halo rows before each chunk (0.9^256 ~ 2e-12 init error)


def fit_soft(run: NL.RunDir, model, device, reader, train_items: List[Tuple[str, int]], eval_groups: Sequence[int],
             loss_cfg: NL.LossCfg, cfg: TL.TrainCfg, init_ck: Optional[dict], load_opt: bool,
             base_cache: Optional[Path], ckpt_extra: dict, labels: LabelSource, alpha: float,
             resume_ck: Optional[dict] = None, label_schedule: Optional[Dict[int, "LabelSource"]] = None,
             alpha_end: Optional[float] = None, prev_aux: float = 0.0, gta: Optional[dict] = None,
             route: Optional[dict] = None):
    """trainloop.fit (TBPTT, AMP, EMA, per-epoch EMA eval on hard labels, checkpoints, export) with ONE change:
    the level/Pearson target of chunk sl is mix_targets(Y[:, sl], L[:, sl], alpha), L from the label files
    (compute_loss_soft; alpha >= 1 passes no soft target and is NL.compute_loss bit for bit).
    The epoch log line reports the trained (soft) loss; train_loss in metrics.jsonl also carries hard_* values.
    label_schedule: optional {epoch: LabelSource} (teacher curriculum); epochs not listed use `labels`.
    alpha_end: optional teacher annealing -- alpha ramps linearly per optimizer step to alpha_end (annealed_alpha)."""
    TL.FORWARD_ONLY = cfg.dry_run
    log = run.log
    alpha = float(alpha)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if alpha_end is not None:
        alpha_end = float(alpha_end)
        if not 0.0 <= alpha_end <= 1.0:
            raise ValueError("alpha_end must be in [0, 1]")
    model.to(device)
    opt, params, oinfo = TL.build_optimizer(model, cfg, device, init_ck, load_opt, log)
    prev_head = None
    if prev_aux > 0:          # 2026-11-12 previous-level aux head (see trainloop.TrainCfg.prev_aux), pretraining version
        if type(model) is not NL.ResConnectomeAuxiliaryGRU or cfg.head_only:
            raise ValueError("prev_aux needs the plain NL.ResConnectomeAuxiliaryGRU (full training)")
        hid = int(model.arch()["hidden_dim"])
        prev_head = torch.nn.Linear(hid, 2).to(device)
        torch.nn.init.zeros_(prev_head.weight); torch.nn.init.zeros_(prev_head.bias)
        opt.add_param_group({"params": list(prev_head.parameters()), "lr": cfg.lr, "weight_decay": cfg.wd})
        params = list(params) + list(prev_head.parameters())
        log(f"PREVIOUS-LEVEL AUX HEAD: Linear({hid}, 2) on the backbone output, loss weight {prev_aux:g} "
            f"(label = level of the previous TRUE-target hold per target, weight |prev| + 0.1; not exported)")
    n_batches = math.ceil(len(train_items) / cfg.batch)
    if cfg.max_batches:
        n_batches = min(n_batches, cfg.max_batches)
    chunks = NL.SEQ_LEN // cfg.chunk
    assert NL.SEQ_LEN % cfg.chunk == 0
    chunks_eff = chunks if cfg.crop_max <= 0 else max(1, int(round((NL.SEQ_LEN - cfg.crop_max / 2) / cfg.chunk)))
    total_steps = cfg.epochs * n_batches * chunks_eff      # crop augmentation (2026-11-10): expected chunks per batch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, NL.make_lr_lambda(total_steps, cfg.warmup_frac, cfg.lr_floor, cfg.sched))
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.amp and device.type == "cuda"))
    ema = NL.ModelEMA(model, cfg.ema_decay)
    start_epoch, global_step = 1, 0
    if resume_ck is not None:
        model.load_state_dict(resume_ck["model_state_dict"])
        ema.load_state_dict(resume_ck["ema_state_dict"])
        opt.load_state_dict(resume_ck["optimizer_state_dict"])
        sched.load_state_dict(resume_ck["scheduler_state_dict"])
        scaler.load_state_dict(resume_ck["scaler_state_dict"])
        start_epoch, global_step = int(resume_ck["epoch"]) + 1, int(resume_ck["global_step"])
        log(f"resumed at epoch {start_epoch} step {global_step}")
    start_digest = NL.params_digest(model)
    run.save_json("optimizer_info.json", dict(oinfo, total_steps=total_steps, batches_per_epoch=n_batches,
                                                chunks_per_seq=chunks))
    if route:
        if alpha != 0.0 or alpha_end is not None or gta or prev_head is not None or cfg.head_only:
            raise ValueError("routed truth: keep alpha 0, no alpha_end / GTA / prev-aux / head-only")
        ra = route["a"] if isinstance(route["a"], (tuple, list)) else (route["a"], route["a"])
        route = dict(route, a=(float(ra[0]), float(ra[1])))
        log(f"GRADIENT-ROUTED MIXED LOSS (per target): t0 = {1 - route['a'][0]:g} soft + {route['a'][0]:g} truth, "
            f"t1 = {1 - route['a'][1]:g} soft + {route['a'][1]:g} truth; soft term on the full model (L = {labels.short()}), "
            f"truth term (TRUE targets, level + Pearson) on the output head over the backbone features; the truth gradient "
            f"reaches the backbone scaled by gamma = {route['gamma']:g} (0 = stop-gradient: only the head learns truth)")
        lc_route_soft = copy.copy(loss_cfg)
        lc_route_soft.target_weights = (1.0 - route["a"][0], 1.0 - route["a"][1])
        lc_route_truth = copy.copy(loss_cfg)
        lc_route_truth.lambda_jump = lc_route_truth.lambda_delta = 0.0
        lc_route_truth.target_weights = (route["a"][0], route["a"][1])
        lc_route_t = []                                  # per-target truth configs for the gated version
        for j in range(2):
            c_ = copy.copy(lc_route_truth)
            c_.target_weights = (route["a"][0], 0.0) if j == 0 else (0.0, route["a"][1])
            lc_route_t.append(c_)
        if route.get("tau"):
            log(f"  + truth GATE (no selection): truth-term target = g*y + (1-g)*L per target, g = per-hold gate "
                f"exp(-d^2/2tau^2), d = |true hold level - hold mean of L|, tau {route['tau']:g}: every row stays in the truth "
                f"term, surprising holds carry the soft label instead of the unpredictable truth")
    if gta:
        if alpha != 0.0 or alpha_end is not None:
            raise ValueError("GTA replaces --alpha / --alpha-end (keep alpha 0, no alpha_end)")
        log(f"soft targets, GATED TRUTH ANNEALING (GTA): yt = (1 - lam*g)*clip(L) + lam*g*clip(y); g = per-hold gate "
            f"exp(-d^2/2tau^2), d = |true hold level - hold mean of L|, tau {gta['tau']:g}; lam 0 until {gta['start']:g} of "
            f"the steps, linear to {gta['lam']:g} at {gta['end']:g}; change-consistency weight {gta['cc']:g} x lam/lam_max "
            f"at marker rows; L = {labels.short()}; lr schedule {cfg.sched}")
    elif alpha_end is None:
        log(f"soft targets: yt = {alpha:g}*clip(y) + {1 - alpha:g}*clip(L), L = {labels.short()} "
            f"(weights / aux / eval on the hard label)")
    else:
        log(f"soft targets, TEACHER ANNEALING: yt = a*clip(y) + (1-a)*clip(L), a ramps linearly per step "
            f"{alpha:g} -> {alpha_end:g} over {total_steps} steps, L = {labels.short()} (weights / aux / eval on the hard label)")
    cache = NL.RamCache(cfg.ram_cache_gb) if cfg.ram_cache_gb > 0 else None
    step_ok = torch.zeros(NL.SEQ_LEN, dtype=torch.bool, device=device)
    step_ok[NL.WARMUP:] = True
    grad_ctx = torch.no_grad if cfg.dry_run else torch.enable_grad
    keys = ("total", "level", "corr", "jump", "delta") + HARD_KEYS + (("prev",) if prev_head is not None else ()) \
        + (("cc", "gate") if gta else ()) + (("truth",) if route else ())
    history = []
    crop_rng = np.random.default_rng(cfg.seed * 7919 + 17)
    if cfg.crop_max > 0:
        log(f"random-crop augmentation: start offset ~ U{{0..{cfg.crop_max}}} per batch (expected chunks/batch "
            f"{(NL.SEQ_LEN - cfg.crop_max / 2) / cfg.chunk:.1f} of {chunks})")
    K_ilv = int(getattr(cfg, "interleave", 1) or 1)
    if K_ilv > 1:
        bad = [n for n, v in (("gta", gta), ("route", route), ("prev_aux", prev_head is not None),
                              ("head_only", cfg.head_only), ("crop_max", cfg.crop_max > 0),
                              ("mtp", getattr(model, "is_mtp", False)), ("coarse", getattr(model, "is_coarse", False))) if v]
        if bad or getattr(model, "input_variant", None) != "stream":
            raise ValueError(f"--interleave supports only the plain soft/hard-target 'stream' path "
                             f"(conflicts: {bad or getattr(model, 'input_variant', None)})")
        log(f"INTERLEAVED TBPTT: {K_ilv} batches round-robin per chunk -> consecutive optimizer steps come from "
            f"different sequence sets (same rows, hidden-state carry, step count and lr schedule; chunk features "
            f"with a {ILV_HALO}-row EMA halo)")

    def chunk_feats(X, c):
        """stream features of chunk c from a halo slice (EMA init error decays as 0.9^ILV_HALO ~ 2e-12)."""
        s0 = c * cfg.chunk
        h0 = max(0, s0 - ILV_HALO)
        return NL.model_inputs_for(model, X[:, h0:s0 + cfg.chunk])[:, s0 - h0:]

    def interleaved_epoch(loader, lab, sums, t_ep):
        """one epoch of the plain soft-target path with K_ilv batches round-robined chunk by chunk."""
        nonlocal global_step
        nb = 0
        it = iter(loader)
        exhausted = False
        while not exhausted:
            group = []
            while len(group) < K_ilv:
                if cfg.max_batches and nb + len(group) >= cfg.max_batches:
                    exhausted = True
                    break
                try:
                    b = next(it)
                except StopIteration:
                    exhausted = True
                    break
                X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
                Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
                S = torch.from_numpy(b["S"]).to(device, non_blocking=True)
                L = torch.from_numpy(b["L"]).to(device, non_blocking=True)
                has_s = torch.from_numpy(b["has_scored"]).to(device)
                Bn = X.shape[0]
                s = NL.row_multiplier(S, has_s, cfg.u)
                chunks_b = X.shape[1] // cfg.chunk
                wsum = None
                if loss_cfg.norm == "batch":
                    wsum = NL.level_weight(Y, s, loss_cfg.w_floor).sum(dim=(0, 1)) / chunks_b
                if cfg.dry_run and nb == 0 and not group:
                    TL._check_weights(b, s, cfg, loss_cfg, log, run)
                    _check_batch_labels(b, lab, log, run)
                group.append(dict(X=X, Y=Y, L=L, s=s, wsum=wsum, chunks=chunks_b,
                                  aux=step_ok[None, : X.shape[1]].expand(Bn, -1), hs=model.zero_hidden(Bn, device),
                                  bl={k: 0.0 for k in keys}))
                del S, has_s, b
            if not group:
                break
            for c in range(max(g["chunks"] for g in group)):
                sl = slice(c * cfg.chunk, (c + 1) * cfg.chunk)
                for g in group:
                    if c >= g["chunks"]:
                        continue
                    a_t = annealed_alpha(alpha, alpha_end, global_step, total_steps)
                    yt = None if a_t >= 1.0 else mix_targets(g["Y"][:, sl], g["L"][:, sl], a_t)
                    feats_c = chunk_feats(g["X"], c)
                    with grad_ctx():
                        opt.zero_grad(set_to_none=True)
                        with torch.autocast(device_type=device.type, dtype=torch.float16,
                                            enabled=(cfg.amp and device.type == "cuda")):
                            y, p_log, delta, nhs = model.forward_seq(feats_c, g["hs"])
                            loss, parts = compute_loss_soft(y, p_log, delta, g["Y"][:, sl], yt, g["s"][:, sl],
                                                            loss_cfg, g["wsum"], g["aux"][:, sl])
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"non-finite loss at epoch {epoch} group batch {nb} chunk {c}")
                        if not cfg.dry_run:
                            TL.optimizer_step(loss, opt, scaler, sched, params, cfg.clip)
                            ema.update(global_step)
                            global_step += 1
                    g["hs"] = [h.detach() for h in nhs]
                    g["bl"]["total"] += float(loss)
                    for k, v in parts.items():
                        g["bl"][k] += float(v)
                    del feats_c
            for g in group:
                for k in sums:
                    sums[k] += g["bl"][k] / g["chunks"]
                nb += 1
                if nb % cfg.log_every == 0 or nb == n_batches:
                    el = time.time() - t_ep
                    log(f"epoch {epoch}/{cfg.epochs} batch {nb}/{n_batches} loss {sums['total'] / nb:.5f} "
                        f"(level {sums['level'] / nb:.5f} corr {sums['corr'] / nb:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                        + (f"alpha {annealed_alpha(alpha, alpha_end, global_step, total_steps):.3f} " if alpha_end is not None else "")
                        + f"ilv {K_ilv} {el / nb:.2f}s/batch gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB")
            del group
        return nb

    for epoch in range(start_epoch, cfg.epochs + 1):
        model.train()
        if cfg.head_only:
            model.eval()
            model.head_direct.train()
        lab = (label_schedule or {}).get(epoch, labels)
        if label_schedule:
            log(f"epoch {epoch}: labels L = {lab.short()}")
        loader = SoftBatchLoader(reader, train_items, cfg.batch, lab, shuffle_seed=cfg.seed * 1000 + epoch,
                                 prefetch=cfg.prefetch, cache=cache)
        t_ep = time.time()
        sums = {k: 0.0 for k in keys}
        nb = 0
        if K_ilv > 1:
            nb = interleaved_epoch(loader, lab, sums, t_ep)
        for b in (loader if K_ilv <= 1 else ()):
            if cfg.max_batches and nb >= cfg.max_batches:
                break
            X = torch.from_numpy(b["X"]).to(device, non_blocking=True)
            Y = torch.from_numpy(b["Y"]).to(device, non_blocking=True)
            S = torch.from_numpy(b["S"]).to(device, non_blocking=True)
            L = torch.from_numpy(b["L"]).to(device, non_blocking=True)
            has_s = torch.from_numpy(b["has_scored"]).to(device)
            Bn = X.shape[0]
            if cfg.crop_max > 0 and not cfg.dry_run:        # random crop start (see trainloop.fit)
                r = int(crop_rng.integers(0, cfg.crop_max + 1))
                if r:
                    X, Y, S, L = (t[:, r:].contiguous() for t in (X, Y, S, L))
            if prev_head is not None:
                pv_lab, pv_ok = TL.prev_level_labels(Y)
            G_b = hold_gate(Y, L, gta["tau"]) if gta else None
            G_route = hold_gate(Y, L, route["tau"]) if (route and route.get("tau")) else None
            chunks_b = X.shape[1] // cfg.chunk
            feats = NL.model_inputs_for(model, X)
            s = NL.row_multiplier(S, has_s, cfg.u)
            aux_mask = step_ok[None, : X.shape[1]].expand(Bn, -1)
            batch_wsum = None
            if loss_cfg.norm == "batch":
                batch_wsum = NL.level_weight(Y, s, loss_cfg.w_floor).sum(dim=(0, 1)) / chunks_b
            if cfg.dry_run and nb == 0:
                TL._check_weights(b, s, cfg, loss_cfg, log, run)
                _check_batch_labels(b, lab, log, run)
            hs = model.zero_hidden(Bn, device)
            bl = {k: 0.0 for k in keys}
            for c in range(chunks_b):
                sl = slice(c * cfg.chunk, (c + 1) * cfg.chunk)
                if gta:
                    lam_t = gta_lambda(gta, global_step, total_steps)
                    yt = gta_targets(Y[:, sl], L[:, sl], G_b[:, sl], lam_t)
                else:
                    a_t = annealed_alpha(alpha, alpha_end, global_step, total_steps)
                    yt = None if a_t >= 1.0 else mix_targets(Y[:, sl], L[:, sl], a_t)
                with grad_ctx():
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=(cfg.amp and device.type == "cuda")):
                        if cfg.head_only:
                            with torch.no_grad():
                                hfeat, nhs = model.backbone(feats[:, sl], hs)
                            y = model.direct_out(hfeat)
                            lc = copy.copy(loss_cfg)
                            lc.lambda_jump = lc.lambda_delta = 0.0
                            loss, parts = compute_loss_soft(y, None, None, Y[:, sl], yt, s[:, sl], lc, batch_wsum)
                        else:
                            if prev_head is not None or route:   # == forward_seq of the plain model, keeping h
                                h_bb, nhs = model.backbone(feats[:, sl], hs)
                                y, p_log = model.direct_out(h_bb), model.head_p(h_bb)
                                delta = model.head_delta(h_bb) if model.training else None
                            else:
                                y, p_log, delta, nhs = model.forward_seq(feats[:, sl], hs)
                            loss, parts = compute_loss_soft(y, p_log, delta, Y[:, sl], yt, s[:, sl],
                                                            lc_route_soft if route else loss_cfg, batch_wsum, aux_mask[:, sl])
                            if route:
                                g_r = float(route["gamma"])
                                h_r = h_bb.detach() if g_r == 0 else h_bb.detach() + g_r * (h_bb - h_bb.detach())
                                y_r = model.direct_out(h_r)
                                if G_route is None:
                                    loss_r, parts_r = compute_loss_soft(y_r, None, None, Y[:, sl], None, s[:, sl], lc_route_truth, batch_wsum)
                                else:                    # gated WITHOUT selection: surprising holds get the soft label as truth target
                                    g_ = G_route[:, sl]
                                    yt_r = g_ * Y[:, sl].clamp(-2.0, 2.0) + (1.0 - g_) * L[:, sl].clamp(-2.0, 2.0)
                                    loss_r, parts_r = compute_loss_soft(y_r, None, None, Y[:, sl], yt_r, s[:, sl], lc_route_truth, batch_wsum)
                                loss = loss + loss_r            # per target: 0.5*(1-a_t)*soft_t + 0.5*a_t*truth_t
                                parts = dict(parts, truth=parts_r["level"].detach())
                            if gta:
                                l_cc = change_consistency(y, yt, X[:, sl], G_b[:, sl], aux_mask[:, sl])
                                if gta["cc"] > 0 and lam_t > 0:
                                    loss = loss + float(gta["cc"]) * (lam_t / float(gta["lam"])) * l_cc
                                parts = dict(parts, cc=l_cc.detach(),
                                             gate=(G_b[:, sl] * aux_mask[:, sl, None]).sum() / (2.0 * aux_mask[:, sl].sum().clamp_min(1)))
                            if prev_head is not None:
                                ph = prev_head(h_bb).float()
                                mm = (pv_ok[:, sl] & aux_mask[:, sl, None]).float()
                                ww = (pv_lab[:, sl].abs() + 0.1) * mm
                                l_prev = (ww * (ph - pv_lab[:, sl]) ** 2).sum() / ww.sum().clamp_min(1.0)
                                loss = loss + prev_aux * l_prev
                                parts = dict(parts, prev=l_prev.detach())
                            if getattr(model, "is_mtp", False):      # MTP heads (mtp.py): hard targets at t+k
                                import mtp as MTP
                                loss = loss + MTP.mtp_loss(model, Y, s, X, sl)
                            if getattr(model, "is_coarse", False):   # coarse joint state head (coarse.py)
                                import coarse as CO
                                loss = loss + CO.joint_loss(model, Y, s, sl)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"non-finite loss at epoch {epoch} batch {nb} chunk {c}")
                    if not cfg.dry_run:
                        TL.optimizer_step(loss, opt, scaler, sched, params, cfg.clip)
                        ema.update(global_step)
                        global_step += 1
                hs = [h.detach() for h in nhs]
                bl["total"] += float(loss)
                for k, v in parts.items():
                    bl[k] += float(v)
            for k in sums:
                sums[k] += bl[k] / chunks_b
            nb += 1
            if nb % cfg.log_every == 0 or nb == n_batches:
                el = time.time() - t_ep
                log(f"epoch {epoch}/{cfg.epochs} batch {nb}/{n_batches} loss {sums['total'] / nb:.5f} "
                    f"(level {sums['level'] / nb:.5f} corr {sums['corr'] / nb:.4f}) lr {sched.get_last_lr()[0]:.2e} "
                    + (f"alpha {annealed_alpha(alpha, alpha_end, global_step, total_steps):.3f} " if alpha_end is not None else "")
                    + (f"prev-aux {sums['prev'] / nb:.4f} " if prev_head is not None else "")
                    + (f"truth-level {sums['truth'] / nb:.5f} " if route else "")
                    + (f"GTA lam {gta_lambda(gta, global_step, total_steps):.3f} gate {sums['gate'] / nb:.3f} "
                       f"cc {sums['cc'] / nb:.5f} " if gta else "")
                    + f"{el / nb:.2f}s/batch gpu {NL.gpu_mem_gb():.2f}GB rss {NL.rss_gb():.2f}GB")
            del X, Y, S, L, feats
        ep_time = time.time() - t_ep
        rec, _ = TL.evaluate_and_save(run, model, ema, reader, eval_groups, epoch, cfg, device, base_cache,
                                      flags=ckpt_extra.get("eval_flags"))
        rec.update(train_loss={k: v / max(1, nb) for k, v in sums.items()}, train_seconds=round(ep_time, 1),
                   batches=nb, global_step=global_step, lr=sched.get_last_lr()[0], dry_run=cfg.dry_run,
                   soft_targets=dict(alpha=alpha, labels=lab.short()) if alpha_end is None else
                   dict(alpha=alpha, alpha_end=alpha_end, alpha_now=annealed_alpha(alpha, alpha_end, global_step, total_steps),
                        labels=lab.short()))
        if cfg.eval_raw:
            rr, _ = TL.evaluate_and_save(run, model, None, reader, eval_groups, epoch, cfg, device, base_cache, tag="raw")
            rec["raw_weights"] = {k: rr[k] for k in ("wp", "t0", "t1")}
        log(f"epoch {epoch} eval ({len(eval_groups)} seqs, EMA): WP {rec['wp']:.6f} (t0 {rec['t0']:.6f} t1 {rec['t1']:.6f})"
            + (f" | vs base d={rec['vs_base']['all']['delta']:+.5f} CI {rec['vs_base']['all']['ci95']}" if 'vs_base' in rec else ""))
        run.append_metrics(rec)
        history.append(rec)
        TL.save_ckpt(run, epoch, global_step, model, ema, opt, sched, scaler,
                     dict(ckpt_extra, eval_wp=rec["wp"], metrics=rec, config=asdict(cfg), loss_cfg=asdict(loss_cfg)))
        if getattr(cfg, "stop_after", 0) and epoch >= cfg.stop_after:   # 2026-11-13: keep the full-length schedule
            log(f"stop after epoch {epoch} (--stop-after; schedule length {cfg.epochs} epochs)")
            break
    if cfg.dry_run:
        end_digest = NL.params_digest(model)
        if end_digest != start_digest:
            raise RuntimeError("dry run changed the weights!")
        log(f"dry run: weights unchanged (digest {end_digest})")
    exp = None
    if cfg.export:
        exp = TL.export_final(run, model, ema, reader, cfg, device, probe_group=int(eval_groups[0]), log=log)
    return history, exp, dict(start_digest=start_digest, end_digest=NL.params_digest(model))
