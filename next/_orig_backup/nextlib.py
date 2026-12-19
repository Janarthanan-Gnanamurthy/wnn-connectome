"""nextlib -- shared toolkit for valid-only fine-tuning, ensemble-member training and OOF gating.

Everything model-related is a faithful copy of src/trainy.py (the recipe of the 0.65662 LB model):
  * features   : [x, x - x_prev, x - ema_0.1(x)]                 (trainy.py:58-76, solution.py template)
  * model      : ResConnectomeAuxiliaryGRU + HighwayGRUBlock     (trainy.py:83-206)  -- state_dict compatible
                 with resgru_auxiliary_epoch5.pt ("model_state") and checkpoint_best.pt ("model_state_dict"
                 + "ema_state_dict" + optimizer/scheduler/scaler), incl. head_delta.
  * loss       : auxiliary_jump_delta_loss generalised to a float per-row weight      (trainy.py:255-347)
  * EMA        : warm-up decay min(d, (1+t)/(10+t))                                  (trainy.py:394-416)
  * schedule   : 5% linear warm-up, cosine to a 3% floor                             (trainy.py:848-857)
  * step export: CalibratedStepModel interface, opset 14, (1-g)*res + g*out (NO torch.lerp) (trainy.py:209-248, 600-628)

Safety: all outputs go to a NEW run directory  <runs_root>/<name>_<YYYYmmdd_HHMMSS>/ ; nothing is ever written
to a path containing an 'artifacts_*' or 'submission*' component, to the datasets folder, or (when this folder
lives inside the repo) anywhere in the repo outside this toolkit folder. Files are never overwritten.
"""
from __future__ import annotations

import contextlib
import copy
import datetime as _dt
import hashlib
import importlib.util
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # must precede CUDA init (determinism)
sys.dont_write_bytecode = True    # never drop __pycache__/*.pyc into the repo when importing utils.py / src/trainy.py

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------------------------- paths
TOOLKIT = Path(__file__).resolve().parent


def _find_repo() -> Path:
    cands = []
    if os.environ.get("WNN_REPO"):
        cands.append(Path(os.environ["WNN_REPO"]))
    cands += [TOOLKIT.parent, Path(r"D:\wnn_connectome_starterpack")]
    for c in cands:
        if (c / "utils.py").exists() and (c / "datasets").exists():
            return c.resolve()
    raise RuntimeError("cannot locate the competition repo (set WNN_REPO)")


REPO = _find_repo()
DATASETS = REPO / "datasets"
TRAIN_PQ = DATASETS / "train.parquet"
VALID_PQ = DATASETS / "valid.parquet"

_spec = importlib.util.spec_from_file_location("wnn_utils", str(REPO / "utils.py"))
U = importlib.util.module_from_spec(_spec)
sys.modules["wnn_utils"] = U
_spec.loader.exec_module(U)                      # official scorer + constants (not shadowing any module)
FEATURE_COLUMNS = list(U.FEATURE_COLUMNS)
TARGET_COLUMNS = list(U.TARGET_COLUMNS)
SEQ_LEN = int(U.SEQUENCE_LENGTH)
WARMUP = int(U.WARMUP)
N_VALID = 1873
EMA_ALPHA_FEAT = 0.10
UNITS = np.array([0.12543, 0.24133, 0.46854, 0.65687])   # per-sequence tick units (data report)

# Optional caches produced by earlier diagnosis agents (only read, never written).
_SCRATCH_GUESS = TOOLKIT.parent
ERR_CACHE = Path(os.environ.get("NEXT_ERR_CACHE", str(TOOLKIT / "cache")))
LOCAL_CACHE = TOOLKIT / "cache"


def find_base_cache(name: str) -> Optional[Path]:
    """Full-valid prediction caches (1873, 20000, 2) float32 in row-group order."""
    for d in (LOCAL_CACHE, ERR_CACHE):
        p = d / f"{name}.npy"
        if p.exists():
            return p
    return None


def heldout_groups(n: int = 256, seed: int = 42, num_groups: int = N_VALID) -> List[int]:
    """H = the held-out valid sequences used by trainy.py:381-382 and every recent trainer."""
    return sorted(random.Random(seed).sample(range(num_groups), min(n, num_groups)))


# ----------------------------------------------------------------------------------------------- safety
def _is_within(p: Path, root: Path) -> bool:
    try:
        p.relative_to(root)
        return True
    except ValueError:
        return False


def assert_safe_output(path: Path) -> Path:
    p = Path(path).resolve()
    for part in p.parts:
        low = part.lower()
        if low.startswith("artifacts_") or low.startswith("submission"):
            raise PermissionError(f"refusing to write into protected path component '{part}': {p}")
    if _is_within(p, DATASETS.resolve()):
        raise PermissionError(f"refusing to write into datasets: {p}")
    if _is_within(p, REPO) and not _is_within(p, TOOLKIT):
        raise PermissionError(f"refusing to write inside the repo outside the toolkit folder: {p}")
    return p


class RunDir:
    """New timestamped run directory; files inside are never overwritten (except append-only logs)."""

    def __init__(self, name: str, root: Optional[str | Path] = None):
        root = Path(root) if root else TOOLKIT / "runs"
        assert_safe_output(root)
        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(ch if (ch.isalnum() or ch in "-_.") else "_" for ch in name)
        self.path = assert_safe_output(root / f"{safe_name}_{ts}")
        self.path.mkdir(parents=True, exist_ok=False)      # refuses an existing dir
        self._log = open(self.path / "log.txt", "a", encoding="utf-8")

    def file(self, rel: str) -> Path:
        p = assert_safe_output(self.path / rel)
        if not _is_within(p, self.path.resolve()):
            raise PermissionError(f"{p} escapes the run dir")
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def save_json(self, rel: str, obj) -> Path:
        p = self.file(rel)
        p.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
        return p

    def save_torch(self, rel: str, obj) -> Path:
        p = self.file(rel)
        tmp = p.with_name(p.name + ".tmp")
        torch.save(obj, tmp)
        os.replace(tmp, p)
        return p

    def save_npy(self, rel: str, arr: np.ndarray) -> Path:
        p = self.file(rel)
        np.save(p, arr)
        return p

    def append_metrics(self, rec: dict):
        with open(self.path / "metrics.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, default=_json_default) + "\n")

    def log(self, *args):
        msg = " ".join(str(a) for a in args)
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self._log.write(line + "\n")
        self._log.flush()


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return repr(o)


def md5_file(path, n=12) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def params_digest(model: nn.Module) -> str:
    h = hashlib.md5()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------------------------- seeding
def seed_everything(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)


# ----------------------------------------------------------------------------------------------- model
class HighwayGRUBlock(nn.Module):
    """Identical to src/trainy.py:83-105 (no torch.lerp -> 104-node export)."""

    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(self, x, h):
        res = x
        out, next_h = self.gru(self.norm(x), h)
        out_d = self.drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        mixed = (1.0 - g) * res + g * out_d
        return mixed, next_h


class ResConnectomeAuxiliaryGRU(nn.Module):
    """src/trainy.py:108-206 generalised (hidden, layers, input variant). Defaults == trainy exactly:
    same module/parameter order, same state_dict keys (34 tensors for the 128x2 stream model).

    input_variant:
      'stream'  : input = [x, dx, x-ema] (336) -> LayerNorm(336) -> Linear(336->H)          (trainy)
      'raw_std' : input = clamp((x-mean)/std, +-8) (112) -> [LayerNorm(112) opt.] -> Linear  (jy447-style)
                  mean/std are buffers (x_mean/x_std), saved in the state_dict and baked into the ONNX.
                  The step ONNX still takes stream_features[1,1,336] and uses the first 112 columns, so the
                  solution template is unchanged (the C engine only supports 'stream' + 2 layers).
    """

    def __init__(self, raw_input_dim: int = 112, hidden_dim: int = 128, head_dim: int = 64, output_dim: int = 2,
                 dropout: float = 0.10, n_layers: int = 2, input_variant: str = "stream", use_in_norm: bool = True,
                 clamp_value: float = 8.0):
        super().__init__()
        assert input_variant in ("stream", "raw_std")
        self.raw_input_dim = raw_input_dim
        self.stream_input_dim = raw_input_dim * 3
        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.output_dim = output_dim
        self.dropout = dropout
        self.n_layers = n_layers
        self.input_variant = input_variant
        self.use_in_norm = use_in_norm
        self.clamp_value = clamp_value
        in_dim = self.stream_input_dim if input_variant == "stream" else raw_input_dim
        self.in_dim = in_dim
        self.in_norm = nn.LayerNorm(in_dim) if use_in_norm else nn.Identity()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.blocks = nn.ModuleList([HighwayGRUBlock(hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head_direct = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(),
                                         nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                         nn.Linear(head_dim, output_dim))
        self.head_p = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        self.head_delta = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)
        if input_variant == "raw_std":
            self.register_buffer("x_mean", torch.zeros(raw_input_dim))
            self.register_buffer("x_std", torch.ones(raw_input_dim))

    def arch(self) -> dict:
        return dict(raw_input_dim=self.raw_input_dim, hidden_dim=self.hidden_dim, head_dim=self.head_dim,
                    output_dim=self.output_dim, dropout=self.dropout, n_layers=self.n_layers,
                    input_variant=self.input_variant, use_in_norm=self.use_in_norm, clamp_value=self.clamp_value)

    def prep(self, feats):
        if self.input_variant == "stream":
            return feats
        x = feats[..., : self.raw_input_dim]
        return torch.clamp((x - self.x_mean) / self.x_std, -self.clamp_value, self.clamp_value)

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        return [torch.zeros(1, B, self.hidden_dim, device=device) for _ in range(self.n_layers)]

    def backbone(self, feats, hs):
        x = self.input_proj(self.in_norm(self.prep(feats)))
        nhs = []
        for blk, h in zip(self.blocks, hs):
            x, nh = blk(x, h)
            nhs.append(nh)
        return self.out_norm(x), nhs

    def forward_seq(self, feats, hs):
        """(B,T,in) -> y_direct (B,T,2), p_logits, delta (None in eval), next hidden list."""
        h, nhs = self.backbone(feats, hs)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        return y, p, d, nhs

    # trainy-compatible 2-layer API
    def forward_from_stream_features(self, stream_features, hidden_0, hidden_1):
        y, p, d, nhs = self.forward_seq(stream_features, [hidden_0, hidden_1])
        return y, p, d, nhs[0], nhs[1]


class StepExportModel(nn.Module):
    """CalibratedStepModel interface (trainy.py:209-248): stream_features[1,1,336], hidden_k[1,1,H]
    -> prediction = clamp(y*alpha+beta, +-2), jump_prob = sigmoid(head_p), next_hidden_k."""

    def __init__(self, model: ResConnectomeAuxiliaryGRU, alpha=(1.0, 1.0), beta=(0.0, 0.0)):
        super().__init__()
        self.model = copy.deepcopy(model).cpu().eval()
        for p in self.model.parameters():
            p.requires_grad = False
        self.register_buffer("cal_alpha", torch.tensor(np.asarray(alpha, np.float32).reshape(1, 1, 2)))
        self.register_buffer("cal_beta", torch.tensor(np.asarray(beta, np.float32).reshape(1, 1, 2)))

    def forward(self, stream_features, *hiddens):
        y, p_logits, _, nhs = self.model.forward_seq(stream_features, list(hiddens))
        pred = torch.clamp(y * self.cal_alpha + self.cal_beta, -2.0, 2.0)
        return (pred, torch.sigmoid(p_logits), *nhs)


class ModelEMA:
    """GPU-resident weight EMA; state_dict format == trainer_resume.py:441-478 ({'decay','shadow':[...]}).
    Decay schedule == trainy.py:405  min(decay, (1+step)/(10+step)).
    Tracks ALL parameters in model.parameters() order (frozen ones simply stay constant), so head-only runs
    produce a full 34-tensor shadow that load_checkpoint() can apply."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.params = list(model.parameters())
        self.shadow = [p.detach().clone() for p in self.params]

    @torch.no_grad()
    def update(self, step: int):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        torch._foreach_lerp_(self.shadow, [p.detach() for p in self.params], 1.0 - d)

    @torch.no_grad()
    def apply_to(self, model: nn.Module):
        tgt = list(model.parameters())
        assert len(tgt) == len(self.shadow)
        for s, t in zip(self.shadow, tgt):
            t.copy_(s.to(t.device))

    def state_dict(self):
        return {"decay": self.decay, "shadow": [s.detach().cpu() for s in self.shadow]}

    def load_state_dict(self, sd):
        self.decay = float(sd.get("decay", self.decay))
        assert len(sd["shadow"]) == len(self.shadow)
        for s, v in zip(self.shadow, sd["shadow"]):
            assert s.shape == v.shape
            s.copy_(v.to(s.device))


def infer_arch_from_state_dict(sd: dict) -> dict:
    W = sd["input_proj.weight"]
    n_layers = len({k.split(".")[1] for k in sd if k.startswith("blocks.") and k.endswith("gru.weight_ih_l0")})
    variant = "raw_std" if "x_mean" in sd else "stream"
    return dict(hidden_dim=int(W.shape[0]), n_layers=n_layers, input_variant=variant,
                head_dim=int(sd["head_direct.0.weight"].shape[0]), use_in_norm="in_norm.weight" in sd)


def load_checkpoint(path: str | Path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """Load any of: trainy format (model_state + cal_alpha/beta; e.g. resgru_auxiliary_epoch5.pt),
    trainer_resume format (model_state_dict + ema_state_dict + optimizer...; e.g. checkpoint_best.pt),
    or this toolkit's checkpoints (same keys as trainer_resume + 'arch' + 'config').
    weights: 'ema' (require EMA shadow), 'raw' (stored weights), 'auto' (EMA if present else stored).
    Returns (model on device, ckpt dict, meta)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if "model_state_dict" in ck:
        sd, fmt = ck["model_state_dict"], ("next" if "arch" in ck else "trainer_resume")
    elif "model_state" in ck:
        sd, fmt = ck["model_state"], "trainy"
    else:
        sd, fmt = ck, "state_dict"
    arch = dict(ck.get("arch") or infer_arch_from_state_dict(sd))
    arch["dropout"] = dropout
    model = ResConnectomeAuxiliaryGRU(**arch)
    model.load_state_dict(sd, strict=True)
    used = "raw"
    has_ema = isinstance(ck, dict) and "ema_state_dict" in ck
    if weights == "ema" and not has_ema:
        raise ValueError(f"{path} has no ema_state_dict")
    if weights in ("ema", "auto") and has_ema:
        params = list(model.parameters())
        shadow = ck["ema_state_dict"]["shadow"]
        assert len(params) == len(shadow), (len(params), len(shadow))
        with torch.no_grad():
            for p, s in zip(params, shadow):
                p.copy_(s)
        used = "ema"
    cal_a = np.asarray(ck.get("cal_alpha", [1.0, 1.0]), np.float32).reshape(2) if isinstance(ck, dict) else np.ones(2, np.float32)
    cal_b = np.asarray(ck.get("cal_beta", [0.0, 0.0]), np.float32).reshape(2) if isinstance(ck, dict) else np.zeros(2, np.float32)
    meta = dict(path=str(path), md5=md5_file(path), format=fmt, weights_used=used, arch=arch,
                epoch=ck.get("epoch") if isinstance(ck, dict) else None,
                best_val_wp=ck.get("best_val_wp") if isinstance(ck, dict) else None,
                has_optimizer="optimizer_state_dict" in ck, cal_alpha=cal_a.tolist(), cal_beta=cal_b.tolist())
    return model.to(device), ck, meta


# ----------------------------------------------------------------------------------------------- features
def ema_exact_np(X: np.ndarray, alpha: float = EMA_ALPHA_FEAT) -> np.ndarray:
    """float32 EMA with the exact op order of the deployed solution.py:  ema += a*(x-ema), ema_0 = x_0.
    X: (B,T,D) float32 -> (B,T,D)."""
    B, T, D = X.shape
    out = np.empty_like(X)
    ema = X[:, 0].copy()
    out[:, 0] = ema
    a = np.float32(alpha)
    for t in range(1, T):
        ema += a * (X[:, t] - ema)
        out[:, t] = ema
    return out


def stream_from_ema(X: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
    dx = torch.zeros_like(X)
    dx[:, 1:] = X[:, 1:] - X[:, :-1]
    return torch.cat([X, dx, X - E], dim=-1)


_DM_CACHE: Dict[tuple, torch.Tensor] = {}


@torch.no_grad()
def ema_fast_torch(X: torch.Tensor, alpha: float = EMA_ALPHA_FEAT, L: int = 128) -> torch.Tensor:
    """Blocked parallel EMA scan (fp32, ~1e-6 from the sequential recurrence). X (B,T,D) on any device."""
    B, T, D = X.shape
    q = 1.0 - alpha
    nb = (T + L - 1) // L
    pad = nb * L - T
    Xp = F.pad(X, (0, 0, 0, pad)) if pad else X
    key = (L, alpha, str(X.device))
    if key not in _DM_CACHE:
        k = torch.arange(L, dtype=torch.float64)
        diff = k[:, None] - k[None, :]
        Dm = torch.where(diff >= 0, alpha * q ** diff.clamp_min(0), torch.zeros(()).double())
        _DM_CACHE[key] = Dm.float().to(X.device)
    Dm = _DM_CACHE[key]
    with torch.autocast(device_type=X.device.type, enabled=False):
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            Xb = Xp.float().reshape(B, nb, L, D)
            local = torch.einsum("ij,bnjd->bnid", Dm, Xb)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        p = (q ** torch.arange(1, L + 1, dtype=torch.float64)).float().to(X.device)
        carries = torch.empty(B, nb, D, device=X.device, dtype=torch.float32)
        c = X[:, 0].float()
        qL = q ** L
        for n in range(nb):
            carries[:, n] = c
            c = qL * c + local[:, n, L - 1]
        E = local + p[None, None, :, None] * carries[:, :, None, :]
    return E.reshape(B, nb * L, D)[:, :T]


def model_inputs(X: torch.Tensor, variant: str, exact_ema: Optional[np.ndarray] = None) -> torch.Tensor:
    """Full-sequence model input on X's device. variant 'raw_std' needs only x (standardised in-model)."""
    if variant == "raw_std":
        return X
    E = torch.from_numpy(exact_ema).to(X.device) if exact_ema is not None else ema_fast_torch(X)
    return stream_from_ema(X, E)


# ----------------------------------------------------------------------------------------------- data
class SeqReader:
    """Row-group reader for train/valid parquet (one row group == one 20k sequence)."""

    def __init__(self):
        import pyarrow.parquet as pq
        self.pf = {"valid": pq.ParquetFile(str(VALID_PQ)), "train": pq.ParquetFile(str(TRAIN_PQ))}
        self.has_scored = {k: "is_scored" in v.schema_arrow.names for k, v in self.pf.items()}

    def n_groups(self, kind: str) -> int:
        return self.pf[kind].num_row_groups

    def read(self, kind: str, g: int, targets: bool = True):
        cols = FEATURE_COLUMNS + (TARGET_COLUMNS + (["is_scored"] if self.has_scored[kind] else []) if targets else [])
        t = self.pf[kind].read_row_group(int(g), columns=cols, use_threads=True)
        if t.num_rows != SEQ_LEN:
            raise ValueError("row group is not one 20k sequence")
        X = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32, copy=False)
        if not targets:
            return X, None, None
        Y = np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32, copy=False)
        S = t["is_scored"].to_numpy().astype(bool) if self.has_scored[kind] else None
        if S is not None:
            S[:WARMUP] = False
        return X, Y, S


class RamCache:
    """Optional in-RAM cache of whole sequences (X,Y,S) up to max_gb (never exceeds the budget)."""

    def __init__(self, max_gb: float = 0.0):
        self.max_bytes = int(max_gb * (1 << 30))
        self.used = 0
        self.d: Dict[tuple, tuple] = {}

    def get(self, key):
        return self.d.get(key)

    def put(self, key, val):
        nb = sum(a.nbytes for a in val if a is not None)
        if self.used + nb <= self.max_bytes and key not in self.d:
            self.d[key] = val
            self.used += nb


class BatchLoader:
    """Background-thread prefetching batch reader. items: list of (kind, group). Deterministic order."""

    def __init__(self, reader: SeqReader, items: Sequence[Tuple[str, int]], batch_size: int,
                 shuffle_seed: Optional[int] = None, prefetch: int = 2, cache: Optional[RamCache] = None,
                 drop_last: bool = False):
        self.reader, self.batch_size, self.prefetch, self.cache = reader, batch_size, prefetch, cache
        self.items = list(items)
        if shuffle_seed is not None:
            random.Random(shuffle_seed).shuffle(self.items)
        n = len(self.items)
        self.batches = [self.items[i:i + batch_size] for i in range(0, n, batch_size)]
        if drop_last and self.batches and len(self.batches[-1]) < batch_size:
            self.batches = self.batches[:-1]

    def __len__(self):
        return len(self.batches)

    def _load(self, batch):
        Xs, Ys, Ss = [], [], []
        for kind, g in batch:
            v = self.cache.get((kind, g)) if self.cache else None
            if v is None:
                v = self.reader.read(kind, g)
                if self.cache:
                    self.cache.put((kind, g), v)
            X, Y, S = v
            Xs.append(X); Ys.append(Y)
            Ss.append(S if S is not None else np.zeros(SEQ_LEN, bool))
        has_s = np.array([self.reader.has_scored[k] for k, _ in batch])
        return dict(X=np.stack(Xs), Y=np.stack(Ys), S=np.stack(Ss), has_scored=has_s, items=list(batch))

    def __iter__(self):
        q: "queue.Queue" = queue.Queue(maxsize=max(1, self.prefetch))
        stop = threading.Event()

        def work():
            try:
                for b in self.batches:
                    if stop.is_set():
                        return
                    q.put(self._load(b))
                q.put(None)
            except BaseException as e:  # noqa: BLE001
                q.put(e)

        th = threading.Thread(target=work, daemon=True)
        th.start()
        try:
            while True:
                v = q.get()
                if v is None:
                    return
                if isinstance(v, BaseException):
                    raise v
                yield v
        finally:
            stop.set()
            while th.is_alive():                   # drain so a blocked producer can see `stop` and exit
                try:
                    q.get_nowait()
                except queue.Empty:
                    th.join(timeout=0.05)


# ----------------------------------------------------------------------------------------------- classes / folds
def unit_class_from_targets(Y: np.ndarray) -> int:
    """Y (T,2) -> index into UNITS by min mean rounding residual over non-zero targets."""
    v = np.abs(Y[WARMUP:].ravel()).astype(np.float64)
    v = v[v > 1e-6]
    if v.size == 0:
        return -1
    v = v[:20000]
    res = [np.mean(np.abs(v / u - np.round(v / u))) for u in UNITS]
    return int(np.argmin(res))


def valid_classes(reader: Optional[SeqReader] = None) -> np.ndarray:
    """Tick-unit class (0..3 for UNITS) of every valid sequence; cached under TOOLKIT/folds/."""
    out = TOOLKIT / "folds" / "valid_unit_class.npy"
    if out.exists():
        return np.load(out)
    ycache = ERR_CACHE / "y.npy"
    cls = np.empty(N_VALID, np.int8)
    if ycache.exists():
        Yall = np.load(ycache, mmap_mode="r")
        for g in range(N_VALID):
            cls[g] = unit_class_from_targets(np.asarray(Yall[g, : 5000 + WARMUP]))
    else:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(VALID_PQ))
        for g in range(N_VALID):
            t = pf.read_row_group(g, columns=TARGET_COLUMNS)
            Y = np.column_stack([t[c].to_numpy() for c in TARGET_COLUMNS])
            cls[g] = unit_class_from_targets(Y[: 5000 + WARMUP])
    out.parent.mkdir(parents=True, exist_ok=True)
    assert_safe_output(out)
    np.save(out, cls)
    return cls


def make_folds(K: int, seed: int, classes: np.ndarray, H: Sequence[int]) -> np.ndarray:
    """Deterministic K-fold over all valid sequences, stratified by (tick class, in-H)."""
    Hs = set(H)
    fold = np.full(len(classes), -1, np.int16)
    rng = np.random.RandomState(seed)
    offset = 0
    for c in sorted(set(classes.tolist())):
        for inh in (True, False):
            ids = np.array([g for g in range(len(classes)) if classes[g] == c and ((g in Hs) == inh)], np.int64)
            ids = ids[rng.permutation(len(ids))]
            for j, g in enumerate(ids):
                fold[g] = (j + offset) % K
            offset += len(ids)              # rotate so remainders do not always land in fold 0
    assert (fold >= 0).all()
    return fold


def load_or_make_folds(K: int, seed: int = 2026) -> dict:
    p = TOOLKIT / "folds" / f"folds_K{K}_seed{seed}.json"
    cls = valid_classes()
    H = heldout_groups()
    fold = make_folds(K, seed, cls, H)
    rec = dict(K=K, seed=seed, n=int(len(fold)), fold=fold.tolist(), unit_class=cls.tolist(), H=H,
               units=UNITS.tolist(), method="stratified by (unit class, in-H); np.random.RandomState(seed)")
    if p.exists():
        old = json.loads(p.read_text())
        if old["fold"] != rec["fold"]:
            raise RuntimeError(f"fold file {p} disagrees with recomputation -- refusing to continue")
        return old
    assert_safe_output(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(rec))
    return rec


# ----------------------------------------------------------------------------------------------- loss
@dataclass
class LossCfg:
    w_floor: float = 0.10          # trainy: (|y|+0.10) in the level term; 0.0 == metric weighting
    lambda_jump: float = 0.05
    lambda_delta: float = 0.05
    lambda_corr: float = 0.15
    tau: float = 0.05
    huber_delta: float = 1.0
    pos_weight: Tuple[float, float] = (3.5, 3.5)
    norm: str = "chunk"            # 'chunk' (trainy: per-chunk weight normalisation) | 'batch' (global-like)
    eps: float = 1e-6


def row_multiplier(S: torch.Tensor, has_scored: torch.Tensor, u: Optional[float]) -> torch.Tensor:
    """Per-row multiplier s (B,T): 0 for steps < 99; for sequences with is_scored and u is not None:
    1[scored] + u*1[unscored]; otherwise 1 (uniform, like trainy.py:897-899)."""
    B, T = S.shape
    step_ok = torch.zeros(T, dtype=torch.bool, device=S.device)
    step_ok[WARMUP:] = True
    if u is None:
        s = torch.ones(B, T, device=S.device)
    else:
        sf = S.float()
        s = torch.where(has_scored[:, None], sf + u * (1.0 - sf), torch.ones_like(sf))
    return s * step_ok[None, :].float()


def level_weight(y: torch.Tensor, s: torch.Tensor, w_floor: float) -> torch.Tensor:
    """w (B,T,2) = (|clip(y,+-2)| + floor) * s"""
    return (y.clamp(-2.0, 2.0).abs() + w_floor) * s.unsqueeze(-1)


def compute_loss(pred, p_logits, delta, y, s, cfg: LossCfg, batch_wsum: Optional[torch.Tensor] = None,
                 aux_mask: Optional[torch.Tensor] = None):
    """Generalisation of trainy.py:255-347. s: float row multiplier (B,L) (0 on warm-up rows).
    level: sum w*(p-y)^2 / norm, w=(|y|+floor)*s ; corr: 1 - weighted Pearson with w=|y|*s (per chunk);
    jump/delta aux terms on aux_mask (default s>0, i.e. trainy's bool mask) exactly as trainy.
    With s = (step>=99) float, floor 0.10, norm 'chunk' this equals trainy's loss (verified in dryrun)."""
    eps = cfg.eps
    yc = y.clamp(-2.0, 2.0)
    m = s.unsqueeze(-1).to(pred.dtype)
    err = (pred - yc).square()
    w_mse = (yc.abs() + cfg.w_floor) * m
    if cfg.norm == "chunk":
        den = w_mse.sum(dim=(0, 1)).clamp_min(eps)
    elif cfg.norm == "batch":
        assert batch_wsum is not None
        den = batch_wsum.clamp_min(eps)
    else:
        raise ValueError(cfg.norm)
    loss_level = 0.5 * ((w_mse[..., 0] * err[..., 0]).sum() / den[0] + (w_mse[..., 1] * err[..., 1]).sum() / den[1])
    zero = torch.zeros((), device=pred.device, dtype=torch.float32)
    loss_jump, loss_delta, loss_corr = zero, zero, zero
    if (cfg.lambda_jump > 0 or cfg.lambda_delta > 0) and p_logits is not None:
        mb = (s > 0) if aux_mask is None else aux_mask.bool()
        dy = yc[:, 1:] - yc[:, :-1]
        adj = (mb[:, 1:] & mb[:, :-1]).to(pred.dtype)
        q = (dy.abs() > cfg.tau).to(pred.dtype)
        if cfg.lambda_jump > 0:
            pw = torch.tensor(list(cfg.pos_weight), device=pred.device, dtype=pred.dtype)
            bce = F.binary_cross_entropy_with_logits(p_logits[:, 1:], q, pos_weight=pw, reduction="none")
            den_adj = adj.sum().clamp_min(eps)
            loss_jump = 0.5 * ((adj * bce[..., 0]).sum() / den_adj + (adj * bce[..., 1]).sum() / den_adj)
        if cfg.lambda_delta > 0 and delta is not None:
            hub = F.huber_loss(delta[:, 1:], dy, delta=cfg.huber_delta, reduction="none")
            wd = q * adj.unsqueeze(-1)
            parts = []
            for j in range(2):
                dj = wd[..., j].sum()
                parts.append((wd[..., j] * hub[..., j]).sum() / dj if dj > 0 else zero)
            loss_delta = 0.5 * (parts[0] + parts[1])
    if cfg.lambda_corr > 0:
        w_corr = yc.abs() * m
        cl = []
        for j in range(2):
            w = w_corr[..., j]
            W = w.sum().clamp_min(eps)
            yj, pj = yc[..., j], pred[..., j]
            ym = (w * yj).sum() / W
            pm = (w * pj).sum() / W
            yc_, pc_ = yj - ym, pj - pm
            cov = (w * pc_ * yc_).sum()
            vp = (w * pc_.square()).sum()
            vy = (w * yc_.square()).sum()
            cl.append(1.0 - cov / (torch.sqrt(vp * vy + eps) + eps))
        loss_corr = 0.5 * (cl[0] + cl[1])
    total = loss_level + cfg.lambda_jump * loss_jump + cfg.lambda_delta * loss_delta + cfg.lambda_corr * loss_corr
    return total, dict(level=loss_level, jump=loss_jump, delta=loss_delta, corr=loss_corr)


# ----------------------------------------------------------------------------------------------- schedule
def make_lr_lambda(total_steps: int, warmup_frac: float = 0.05, floor: float = 0.03, kind: str = "cosine"):
    """trainy.py:848-857 (warm-up 5%, cosine to 3% floor); 'constant' = warm-up then flat."""
    warm = int(total_steps * warmup_frac)

    def f(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        if kind == "constant":
            return 1.0
        prog = min(1.0, float(step - warm) / float(max(1, total_steps - warm)))
        return 0.5 * (1.0 + math.cos(math.pi * prog)) * (1.0 - floor) + floor
    return f


# ----------------------------------------------------------------------------------------------- metric
def wp_official(Y: np.ndarray, P: np.ndarray, M: np.ndarray) -> dict:
    """Exact official metric (utils.GlobalAccumulator) over full 20k sequences. Y,P (n,T,2), M (n,T)."""
    acc = U.GlobalAccumulator()
    for i in range(Y.shape[0]):
        acc.add(np.asarray(Y[i]), np.asarray(P[i]), np.asarray(M[i]))
    r = acc.result()
    return dict(wp=r["weighted_pearson"], t0=r["t0"], t1=r["t1"], rows=r["selected_rows"])


def seq_moments(Y: np.ndarray, P: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Per-sequence weighted sufficient statistics (n,2,6): sum w, wy, wp, wyy, wpp, wyp (clipped, w=|y|)."""
    n = Y.shape[0]
    out = np.zeros((n, 2, 6))
    for i in range(n):
        m = np.asarray(M[i])
        y = np.clip(np.asarray(Y[i])[m], -2, 2).astype(np.float64)
        p = np.clip(np.asarray(P[i])[m], -2, 2).astype(np.float64)
        for k in range(2):
            w = np.abs(y[:, k])
            yy, pp = y[:, k], p[:, k]
            out[i, k] = [w.sum(), (w * yy).sum(), (w * pp).sum(), (w * yy * yy).sum(), (w * pp * pp).sum(), (w * yy * pp).sum()]
    return out


def wp_from_moments(Ms: np.ndarray):
    W, Sy, Sp, Syy, Spp, Syp = [Ms[..., j] for j in range(6)]
    cov = Syp - Sy * Sp / W
    vy = Syy - Sy * Sy / W
    vp = Spp - Sp * Sp / W
    r = cov / np.sqrt(vy * vp)
    return r.mean(-1), r


def paired_bootstrap(Ma: np.ndarray, Mb: np.ndarray, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap over sequences of WP(a) - WP(b). Ma, Mb (n,2,6) moments on identical rows."""
    n = Ma.shape[0]
    rng = np.random.default_rng(seed)
    C = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64)   # (B,n)
    A = (C @ Ma.reshape(n, -1)).reshape(n_boot, 2, 6)
    B = (C @ Mb.reshape(n, -1)).reshape(n_boot, 2, 6)
    da = wp_from_moments(A)[0] - wp_from_moments(B)[0]
    pa, ra = wp_from_moments(Ma.sum(0))
    pb, rb = wp_from_moments(Mb.sum(0))
    return dict(n_seqs=int(n), wp_a=float(pa), wp_b=float(pb), delta=float(pa - pb),
                t0_delta=float(ra[0] - rb[0]), t1_delta=float(ra[1] - rb[1]),
                boot_mean=float(da.mean()), boot_se=float(da.std(ddof=1)),
                ci95=[float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))], p_gt0=float((da > 0).mean()))


# ----------------------------------------------------------------------------------------------- inference
@torch.no_grad()
def predict_groups(model: ResConnectomeAuxiliaryGRU, reader: SeqReader, groups: Sequence[int], kind: str = "valid",
                   batch: int = 32, chunk: int = 1000, device="cuda", out: Optional[np.ndarray] = None,
                   log=None, want_targets: bool = True):
    """fp32 inference over whole sequences with the exact solution.py feature arithmetic.
    Returns (P (n,T,2) float32, Y (n,T,2), M (n,T) scored&step>=99)."""
    was_training = model.training
    model.eval()
    n = len(groups)
    P = out if out is not None else np.zeros((n, SEQ_LEN, 2), np.float32)
    Y = np.zeros((n, SEQ_LEN, 2), np.float32) if want_targets else None
    M = np.zeros((n, SEQ_LEN), bool) if want_targets else None
    items = [(kind, int(g)) for g in groups]
    loader = BatchLoader(reader, items, batch, shuffle_seed=None, prefetch=1)
    i0 = 0
    t0 = time.time()
    prev_tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        for b in loader:
            X = b["X"]
            B = X.shape[0]
            E = ema_exact_np(X) if model.input_variant == "stream" else None
            Xt = torch.from_numpy(X).to(device)
            feats = model_inputs(Xt, model.input_variant, exact_ema=E)
            hs = model.zero_hidden(B, device)
            outs = []
            for s in range(0, SEQ_LEN, chunk):
                y, _, _, hs = model.forward_seq(feats[:, s:s + chunk], hs)
                outs.append(y.float().cpu().numpy())
            P[i0:i0 + B] = np.concatenate(outs, 1)
            if want_targets:
                Y[i0:i0 + B] = b["Y"]
                M[i0:i0 + B] = b["S"]
            i0 += B
            if log and (i0 == n or (i0 // B) % 10 == 0):
                log(f"  predicted {i0}/{n} seqs ({time.time() - t0:.0f}s)")
            del Xt, feats
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prev_tf32
        model.train(was_training)
    return P, Y, M


# ----------------------------------------------------------------------------------------------- export
def export_step_onnx(model: ResConnectomeAuxiliaryGRU, path: Path, alpha=(1.0, 1.0), beta=(0.0, 0.0)) -> dict:
    import onnx
    step = StepExportModel(model, alpha, beta).eval()
    H, L = model.hidden_dim, model.n_layers
    dummy = (torch.zeros(1, 1, 336),) + tuple(torch.zeros(1, 1, H) for _ in range(L))
    in_names = ["stream_features"] + [f"hidden_{k}" for k in range(L)]
    out_names = ["prediction", "jump_prob"] + [f"next_hidden_{k}" for k in range(L)]
    with torch.no_grad():
        torch.onnx.export(step, dummy, str(path), export_params=True, opset_version=14, do_constant_folding=True,
                          input_names=in_names, output_names=out_names, dynamo=False)
    m = onnx.load(str(path))
    onnx.checker.check_model(m)
    ops = [n.op_type for n in m.graph.node]
    if "Where" in ops or "Less" in ops:
        raise RuntimeError("export contains Where/Less nodes (torch.lerp-style) -- refusing")
    return dict(nodes=len(ops), op_counts={o: ops.count(o) for o in sorted(set(ops))}, opset=14,
                bytes=os.path.getsize(path), inputs=in_names, outputs=out_names)


def rename_onnx_nodes(src: Path, dst: Path):
    """critic/rename_nodes.py: strip the '/model/' node-name prefix so the C packager's extractor finds nodes."""
    import onnx
    m = onnx.load(str(src))
    for n in m.graph.node:
        if n.name.startswith("/model/"):
            n.name = "/" + n.name[len("/model/"):]
    onnx.save(m, str(dst))


def ort_step_session(path: Path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def ort_run_sequence(sess, X: np.ndarray, hidden: int, n_layers: int = 2) -> np.ndarray:
    """Row-by-row ORT with exact solution.py feature arithmetic. X (T,112) -> pred (T,2)."""
    T = X.shape[0]
    hs = [np.zeros((1, 1, hidden), np.float32) for _ in range(n_layers)]
    buf = np.zeros((1, 1, 336), np.float32)
    prev = X[0].copy()
    ema = X[0].copy()
    out = np.zeros((T, 2), np.float32)
    a = np.float32(EMA_ALPHA_FEAT)
    for t in range(T):
        x = X[t]
        if t > 0:
            ema += a * (x - ema)
        buf[0, 0, :112] = x
        buf[0, 0, 112:224] = x - prev
        buf[0, 0, 224:] = x - ema
        prev = x
        feeds = {"stream_features": buf, **{f"hidden_{k}": hs[k] for k in range(n_layers)}}
        r = sess.run(None, feeds)
        out[t] = r[0][0, 0]
        hs = list(r[2:])
    return out


SOLUTION_ORT_TEMPLATE = '''"""ORT step solution generated by next/nextlib.py (same feature arithmetic as the deployed solution.py)."""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
EMA_ALPHA = 0.100000
HIDDEN = __HIDDEN__
N_LAYERS = __LAYERS__


class PredictionModel:
    def __init__(self):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        self.session = ort.InferenceSession(str(Path(__file__).resolve().parent / "model.onnx"), sess_options=so,
                                            providers=["CPUExecutionProvider"])
        self.cur = None
        self.h = [np.zeros((1, 1, HIDDEN), np.float32) for _ in range(N_LAYERS)]
        self.prev_x = np.zeros((112,), np.float32)
        self.ema_x = np.zeros((112,), np.float32)
        self.buf = np.zeros((1, 1, 336), np.float32)

    def predict(self, data_point):
        state = np.asarray(data_point.state, dtype=np.float32)
        if self.cur != data_point.seq_ix:
            self.cur = data_point.seq_ix
            for h in self.h:
                h.fill(0.0)
            np.copyto(self.prev_x, state)
            np.copyto(self.ema_x, state)
        else:
            self.ema_x += EMA_ALPHA * (state - self.ema_x)
        self.buf[0, 0, :112] = state
        self.buf[0, 0, 112:224] = state - self.prev_x
        self.buf[0, 0, 224:] = state - self.ema_x
        np.copyto(self.prev_x, state)
        feeds = {"stream_features": self.buf}
        for k in range(N_LAYERS):
            feeds["hidden_%d" % k] = self.h[k]
        out = self.session.run(None, feeds)
        self.h = list(out[2:])
        if not data_point.need_prediction:
            return None
        return np.asarray(out[0][0, 0], dtype=np.float32).copy()
'''


def write_ort_package(onnx_path: Path, out_dir: Path, hidden: int, n_layers: int) -> Path:
    import zipfile
    assert_safe_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(onnx_path, out_dir / "model.onnx")
    (out_dir / "solution.py").write_text(
        SOLUTION_ORT_TEMPLATE.replace("__HIDDEN__", str(hidden)).replace("__LAYERS__", str(n_layers)), encoding="utf-8")
    zp = assert_safe_output(out_dir.with_suffix(".zip"))
    if zp.exists():
        raise FileExistsError(zp)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out_dir / "solution.py", "solution.py")
        z.write(out_dir / "model.onnx", "model.onnx")
    return zp


def default_packager() -> Path:
    """Engine packager: env NEXT_PACKAGER (e.g. the 'engine' agent's improved packager, same CLI
    `make_solution.py <out_dir> m0.onnx [m1.onnx ...] [--fp16]`) else the vendored copy of
    speed/make_solution.py in engine_pkg/ (parity-verified by the critic on epoch5)."""
    if os.environ.get("NEXT_PACKAGER"):
        return Path(os.environ["NEXT_PACKAGER"])
    return TOOLKIT / "engine_pkg" / "make_solution.py"


def package_c_engine(onnx_paths: Sequence[Path], out_dir: Path, fp16: bool = False,
                     packager: Optional[Path] = None) -> dict:
    """C-engine package via the speed agent's make_solution.py (writes out_dir/ and out_dir.zip).
    Only for input_variant 'stream', 2 layers, hidden % 64 == 0, head_dim 64."""
    assert_safe_output(out_dir)
    if out_dir.exists() or out_dir.with_suffix(".zip").exists():
        raise FileExistsError(out_dir)
    packager = Path(packager) if packager else default_packager()
    tmp = out_dir.parent / (out_dir.name + "_renamed_onnx")
    tmp.mkdir(parents=True, exist_ok=False)
    renamed = []
    for i, p in enumerate(onnx_paths):
        r = tmp / f"m{i}.onnx"
        rename_onnx_nodes(Path(p), r)
        renamed.append(str(r))
    cmd = [sys.executable, str(packager), str(out_dir)] + renamed + (["--fp16"] if fp16 else [])
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"packager failed: {r.stderr[-2000:]}")
    return dict(packager=str(packager), stdout=r.stdout.strip(), zip=str(out_dir.with_suffix(".zip")),
                zip_bytes=os.path.getsize(out_dir.with_suffix(".zip")))


def engine_weights_from_model(model: ResConnectomeAuxiliaryGRU, alpha=(1.0, 1.0), beta=(0.0, 0.0)) -> Dict[str, np.ndarray]:
    """Weight dict in the C engine's layout (== engine_pkg/model_spec.extract of the exported ONNX), taken
    directly from the PyTorch state_dict: no dependence on ONNX node/initializer names (the exporter de-duplicates
    identical initializers, e.g. untrained LayerNorms). torch GRU gates (r,z,n) -> ONNX order (z,r,h)."""
    assert model.input_variant == "stream" and model.n_layers == 2 and model.head_dim == 64 and model.hidden_dim % 64 == 0
    sd = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    H = model.hidden_dim

    def zrh(a):
        return np.concatenate([a[H:2 * H], a[:H], a[2 * H:]], 0)
    W = {"in_ln_w": sd["in_norm.weight"], "in_ln_b": sd["in_norm.bias"],
         "ip_W": sd["input_proj.weight"].T, "ip_b": sd["input_proj.bias"],
         "out_ln_w": sd["out_norm.weight"], "out_ln_b": sd["out_norm.bias"],
         "hd0_W": sd["head_direct.0.weight"].T, "hd0_b": sd["head_direct.0.bias"],
         "hd3_W": sd["head_direct.3.weight"].T, "hd3_b": sd["head_direct.3.bias"],
         "hp0_W": sd["head_p.0.weight"].T, "hp0_b": sd["head_p.0.bias"],
         "hp2_W": sd["head_p.2.weight"].T, "hp2_b": sd["head_p.2.bias"],
         "cal_a": np.asarray(alpha, np.float32).reshape(2), "cal_b": np.asarray(beta, np.float32).reshape(2)}
    for k in range(2):
        p = f"blocks.{k}."
        W[f"b{k}_ln_w"], W[f"b{k}_ln_b"] = sd[p + "norm.weight"], sd[p + "norm.bias"]
        W[f"b{k}_W"] = zrh(sd[p + "gru.weight_ih_l0"])
        W[f"b{k}_R"] = zrh(sd[p + "gru.weight_hh_l0"])
        W[f"b{k}_B"] = np.concatenate([zrh(sd[p + "gru.bias_ih_l0"]), zrh(sd[p + "gru.bias_hh_l0"])])
        W[f"b{k}_g_W"] = sd[p + "highway_gate.weight"].T
        W[f"b{k}_g_b"] = sd[p + "highway_gate.bias"]
    return {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in W.items()}


def package_c_engine_from_weights(Ws: Sequence[Dict[str, np.ndarray]], out_dir: Path, fp16: bool = False) -> dict:
    """Same output as engine_pkg/make_solution.py (solution.py + gru_engine.c + weights.npz + model_packed.onnx
    and out_dir.zip; ensemble members averaged, ORT fallback = member 0), built from weight dicts."""
    import re
    import zipfile
    import onnx
    pkg = TOOLKIT / "engine_pkg"
    assert_safe_output(out_dir)
    zp = out_dir.with_suffix(".zip")
    if out_dir.exists() or zp.exists():
        raise FileExistsError(out_dir)
    out_dir.mkdir(parents=True)
    sys.path.insert(0, str(pkg))
    try:
        import build_onnx as bo
    finally:
        sys.path.pop(0)
    np.savez(out_dir / "weights.npz", **{f"m{i}/{k}": v for i, W in enumerate(Ws) for k, v in W.items()})
    m, _ = bo.build_packed([Ws[0]], impl="op", gelu_mode="ms", exact_where=False)
    onnx.save(m, str(out_dir / "model_packed.onnx"))
    shutil.copy(pkg / "cengine" / "gru_engine.c", out_dir)
    src = (pkg / "solution_c" / "solution.py").read_text()
    src = re.sub(r"^FP16_WEIGHTS = .*$", f"FP16_WEIGHTS = {fp16}", src, flags=re.M)
    src = re.sub(r"^TIMING_PROBE_COPIES = .*$", "TIMING_PROBE_COPIES = 0", src, flags=re.M)
    (out_dir / "solution.py").write_text(src)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in ["solution.py", "gru_engine.c", "weights.npz", "model_packed.onnx"]:
            z.write(out_dir / f, f)
    return dict(packager="nextlib.package_c_engine_from_weights (engine_pkg/ engine + template)", zip=str(zp),
                zip_bytes=os.path.getsize(zp), members=len(Ws), fp16=fp16)


def run_solution_dir(sol_dir: Path, X: np.ndarray, seq_ix: int = 0, env: Optional[dict] = None) -> Tuple[np.ndarray, str]:
    """Run a solution.py (C or ORT package) row-by-row with the official DataPoint contract."""
    old = {}
    for k, v in (env or {}).items():
        old[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        name = f"sol_{abs(hash(str(sol_dir))) % 10**8}"
        sys.path.insert(0, str(sol_dir))
        spec = importlib.util.spec_from_file_location(name, str(Path(sol_dir) / "solution.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.path.pop(0)
        m = mod.PredictionModel()
        out = np.full((X.shape[0], 2), np.nan, np.float32)
        for t in range(X.shape[0]):
            need = t >= WARMUP
            v = m.predict(U.DataPoint(seq_ix, t, need, X[t]))
            if need:
                out[t] = v
            elif v is not None:
                raise RuntimeError("solution returned a value during warm-up")
        return out, getattr(m, "engine", "ort")
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ----------------------------------------------------------------------------------------------- misc
class Tee:
    def __init__(self, run: RunDir):
        self.run = run

    def __call__(self, *a):
        self.run.log(*a)


def gpu_mem_gb() -> float:
    return torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0


def rss_gb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 30
    except Exception:  # noqa: BLE001
        return float("nan")
