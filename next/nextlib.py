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

Structural variants (all optional; defaults == trainy, state_dict/export unchanged for existing checkpoints):
  * input 'raw_std'    : clamp((x-mean)/std, +-8) on the 112 raw columns (mean/std buffers), optional in-norm
  * input 'multiscale' : [x, dx, x-ema(a_1), ..., x-ema(a_k)] (default a = 0.1, 0.01, 0.002; 'feat_alphas' buffer).
                         Deployed arithmetic: float64 recurrence ema_0 = x_0, ema_t = ema_{t-1} + a(x_t - ema_{t-1}),
                         dev = float32(x - ema). Training uses the blocked fp32 scan (<= ~2e-6 from it, measured).
  * block 'plain'      : GRU stack without the per-block LayerNorm and highway gate; optional --no-out-norm
  * block 'resscale'   : pre-norm residual x + s*GRU(LN(x)), per-unit scale s (no gate matrix)
  * block 'lrgate'     : highway block with a rank-64 bottleneck gate
  Packaging of every variant (and mixed ensembles) goes through engine2/ (package_engine2).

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
import warnings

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
# Optional feature ablation: raw columns zeroed in every sequence read (training, eval and export paths all go
# through SeqReader.read). Set via train_distill.py --drop-cols "52:104" (the i1 block) or NEXT_DROP_COLS.
DROP_COLS = None


def parse_drop_cols(spec):
    """'52:104' -> slice(52, 104); '1,5,7' -> [1, 5, 7]; '' / None -> None."""
    if spec is None or str(spec).strip() == "":
        return None
    spec = str(spec).strip()
    if ":" in spec:
        a, b = spec.split(":")
        return slice(int(a), int(b))
    return [int(x) for x in spec.split(",")]


if os.environ.get("NEXT_DROP_COLS"):
    DROP_COLS = parse_drop_cols(os.environ["NEXT_DROP_COLS"])
EMA_ALPHA_FEAT = 0.10
MS_DEFAULT_ALPHAS = (0.1, 0.01, 0.002)       # 'multiscale' input: EMA rates (half-lives ~7, 69, 346 rows)
INPUT_VARIANTS = ("stream", "raw_std", "multiscale")
BLOCK_TYPES = ("highway", "plain", "resscale", "lrgate")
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
# 2026-11-13 AWD-style RNN REGULARISATION (training only; state_dict, export and engines unchanged). Off by default:
#   wdrop  : DropConnect on the GRU's hidden-to-hidden matrix weight_hh_l0 (one Bernoulli mask per forward call = per
#            TBPTT chunk, shared by every row and sequence of the chunk; inverted scaling -> eval uses the raw weights).
#   locked : the block's output dropout uses ONE mask per (sequence, unit) for the whole chunk (variational / locked
#            dropout) instead of an independent mask per row.
#   Model-level in_drop: locked dropout on the projected input (AWD 'dropouti').
# Set with set_rnn_regularisation(model, ...). The plain nn.GRU call is used whenever wdrop == 0 or not training.
def set_rnn_regularisation(model: nn.Module, wdrop: float = 0.0, locked: bool = False, in_drop: float = 0.0,
                           log=None) -> int:
    """Switch the AWD-style training regularisers on every GRU block of `model` (returns the block count)."""
    n = 0
    for m in model.modules():
        if isinstance(m, _RegMixin):
            m.wdrop, m.locked = float(wdrop), bool(locked)
            n += 1
    if hasattr(model, "backbone"):
        model.in_drop = float(in_drop)
    if log is not None and (wdrop > 0 or locked or in_drop > 0):
        log(f"AWD RNN REGULARISATION: weight-drop {wdrop:g} on weight_hh (per chunk), locked output dropout "
            f"{'on' if locked else 'off'}, locked input dropout {in_drop:g} -> {n} GRU blocks (training only)")
    return n


def _locked_dropout(x: torch.Tensor, p: float) -> torch.Tensor:
    if p <= 0.0:
        return x
    m = x.new_empty(x.shape[0], 1, x.shape[-1]).bernoulli_(1.0 - p).div_(1.0 - p)
    return x * m


class _RegMixin:
    wdrop: float = 0.0
    locked: bool = False

    def _gru(self, x, h):
        if self.training and self.wdrop > 0.0:
            params = dict(self.gru.named_parameters())
            params["weight_hh_l0"] = F.dropout(params["weight_hh_l0"], p=self.wdrop, training=True)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")          # cuDNN "weights not in one contiguous chunk" (expected here)
                return torch.func.functional_call(self.gru, params, (x, h))
        return self.gru(x, h)

    def _drop(self, out):
        if self.training and self.locked and isinstance(self.drop, nn.Dropout) and self.drop.p > 0:
            return _locked_dropout(out, self.drop.p)
        return self.drop(out)


class HighwayGRUBlock(_RegMixin, nn.Module):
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
        out, next_h = self._gru(self.norm(x), h)
        out_d = self._drop(out)
        g = torch.sigmoid(self.highway_gate(torch.cat([res, out_d], dim=-1)))
        mixed = (1.0 - g) * res + g * out_d
        return mixed, next_h


class PlainGRUBlock(_RegMixin, nn.Module):
    """'plain' block (jy447-style, no normalisation): h = GRU(x); no pre-LayerNorm, no highway gate, no residual."""

    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, h):
        out, next_h = self._gru(x, h)
        return self._drop(out), next_h


RESSCALE_INIT = float(os.environ.get("RESSCALE_INIT", "0.1"))   # LayerScale-style init of the per-unit residual scale (env override; training only, the learned value is in the state dict)
LRGATE_RANK = 64        # bottleneck width of the low-rank highway gate (multiple of the engine's 64-wide tile)


class ResScaleGRUBlock(_RegMixin, nn.Module):
    """'resscale' block (2026-11-08): pre-norm residual with a learned per-unit scale (LayerScale / ReZero family):
    x + s * GRU(LN(x)). Keeps the highway block's pre-LayerNorm and skip path, drops its [2H,H] gate matrix
    (~25% of a highway layer's weights), so a wider model fits the same per-row budget."""

    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.scale = nn.Parameter(torch.full((hidden_dim,), RESSCALE_INIT))

    def forward(self, x, h):
        out, next_h = self._gru(self.norm(x), h)
        return x + self.scale * self._drop(out), next_h


class LowRankHighwayGRUBlock(_RegMixin, nn.Module):
    """'lrgate' block (2026-11-08): the highway block with its gate computed through a rank-64 bottleneck,
    g = sigmoid(up(down([x, out]))), mixed = (1 - g) * x + g * out. Gate cost 3*64*H instead of 2*H*H."""

    def __init__(self, hidden_dim: int, dropout: float = 0.10, rank: int = LRGATE_RANK):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.gate_down = nn.Linear(hidden_dim * 2, rank, bias=False)
        self.gate_up = nn.Linear(rank, hidden_dim)
        nn.init.constant_(self.gate_up.bias, 0.5)

    def forward(self, x, h):
        res = x
        out, next_h = self._gru(self.norm(x), h)
        out_d = self._drop(out)
        g = torch.sigmoid(self.gate_up(self.gate_down(torch.cat([res, out_d], dim=-1))))
        mixed = (1.0 - g) * res + g * out_d
        return mixed, next_h


BLOCK_CLASSES = {"highway": HighwayGRUBlock, "plain": PlainGRUBlock, "resscale": ResScaleGRUBlock,
                 "lrgate": LowRankHighwayGRUBlock}


class ResConnectomeAuxiliaryGRU(nn.Module):
    """src/trainy.py:108-206 generalised (hidden, layers, input variant, block type). Defaults == trainy exactly:
    same module/parameter order, same state_dict keys (34 tensors for the 128x2 stream model).

    input_variant:
      'stream'     : input = [x, dx, x-ema(0.1)] (336) -> LayerNorm(336) -> Linear(336->H)    (trainy)
      'raw_std'    : input = clamp((x-mean)/std, +-8) (112) -> [LayerNorm(112) opt.] -> Linear  (jy447-style)
                     mean/std are buffers (x_mean/x_std), saved in the state_dict and baked into the ONNX.
                     The step ONNX still takes stream_features[1,1,336] and uses the first 112 columns.
      'multiscale' : input = [x, dx, x-ema(a_1), ..., x-ema(a_k)] (112*(2+k)) -> [LayerNorm opt.] -> Linear;
                     alphas in ema_alphas (default MS_DEFAULT_ALPHAS) and in the float64 'feat_alphas' buffer.
                     The step ONNX takes stream_features[1,1,112*(2+k)].
    block: 'highway' (trainy HighwayGRUBlock) | 'plain' (PlainGRUBlock). use_out_norm: final LayerNorm on/off.
    """

    def __init__(self, raw_input_dim: int = 112, hidden_dim: int = 128, head_dim: int = 64, output_dim: int = 2,
                 dropout: float = 0.10, n_layers: int = 2, input_variant: str = "stream", use_in_norm: bool = True,
                 clamp_value: float = 8.0, ema_alphas: Optional[Sequence[float]] = None, block: str = "highway",
                 use_out_norm: bool = True, hl_bins: int = 0, hl_vmin: float = -2.25, hl_vmax: float = 2.25):
        super().__init__()
        assert input_variant in INPUT_VARIANTS, input_variant
        assert block in BLOCK_TYPES, block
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
        self.block = block
        self.use_out_norm = use_out_norm
        if input_variant == "multiscale":
            self.ema_alphas = tuple(float(a) for a in (ema_alphas if ema_alphas is not None else MS_DEFAULT_ALPHAS))
            assert 1 <= len(self.ema_alphas) <= 8 and all(0.0 < a <= 1.0 for a in self.ema_alphas), self.ema_alphas
        else:
            self.ema_alphas = None
        if input_variant == "stream":
            in_dim = self.stream_input_dim
        elif input_variant == "raw_std":
            in_dim = raw_input_dim
        else:
            in_dim = raw_input_dim * (2 + len(self.ema_alphas))
        self.in_dim = in_dim
        self.in_norm = nn.LayerNorm(in_dim) if use_in_norm else nn.Identity()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        blk = BLOCK_CLASSES[block]
        self.blocks = nn.ModuleList([blk(hidden_dim, dropout=dropout) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(hidden_dim) if use_out_norm else nn.Identity()
        self.head_direct = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(),
                                         nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
                                         nn.Linear(head_dim, output_dim))
        self.head_p = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        self.head_delta = nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.GELU(), nn.Linear(head_dim, output_dim))
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)
        # 2026-11-12 HL-Gauss output (hl_bins > 0): head_direct ends in output_dim * hl_bins logits; the output is the mean of
        # the per-target softmax over bin centres on [hl_vmin, hl_vmax] (continuous, like the regression head); the logits
        # ride on the output tensor (y.hl_logits) for the HL-Gauss cross-entropy in compute_loss / compute_loss_soft.
        self.hl_bins, self.hl_vmin, self.hl_vmax = int(hl_bins), float(hl_vmin), float(hl_vmax)
        if self.hl_bins > 0:
            self.head_direct[-1] = nn.Linear(head_dim, output_dim * self.hl_bins)
            nn.init.zeros_(self.head_direct[-1].weight)
            nn.init.zeros_(self.head_direct[-1].bias)
            self.register_buffer("hl_centers", hl_centers(self.hl_bins, self.hl_vmin, self.hl_vmax))
        if input_variant == "raw_std":
            self.register_buffer("x_mean", torch.zeros(raw_input_dim))
            self.register_buffer("x_std", torch.ones(raw_input_dim))
        if input_variant == "multiscale":
            self.register_buffer("feat_alphas", torch.tensor(self.ema_alphas, dtype=torch.float64))

    def arch(self) -> dict:
        d = dict(raw_input_dim=self.raw_input_dim, hidden_dim=self.hidden_dim, head_dim=self.head_dim,
                 output_dim=self.output_dim, dropout=self.dropout, n_layers=self.n_layers,
                 input_variant=self.input_variant, use_in_norm=self.use_in_norm, clamp_value=self.clamp_value)
        if self.input_variant == "multiscale" or self.block != "highway" or not self.use_out_norm:
            d.update(ema_alphas=list(self.ema_alphas) if self.ema_alphas else None, block=self.block,
                     use_out_norm=self.use_out_norm)      # legacy models keep the legacy arch dict
        if getattr(self, "hl_bins", 0) > 0:
            d.update(hl_bins=self.hl_bins, hl_vmin=self.hl_vmin, hl_vmax=self.hl_vmax)
        return d

    def direct_out(self, h):
        """head_direct output (B,T,output_dim); HL-Gauss models: the softmax mean over the bin centres (float32), with the
        logits attached as .hl_logits (B,T,output_dim,bins) and the support as .hl_support."""
        z = self.head_direct(h)
        if getattr(self, "hl_bins", 0) <= 0:
            return z
        logits = z.float().reshape(*z.shape[:-1], self.output_dim, self.hl_bins)
        y = (torch.softmax(logits, dim=-1) * self.hl_centers).sum(-1)
        y.hl_logits = logits
        y.hl_support = (self.hl_vmin, self.hl_vmax)
        return y

    @property
    def feature_alphas(self) -> Tuple[float, ...]:
        """EMA rates of the model's input features (empty for raw_std)."""
        if self.input_variant == "stream":
            return (EMA_ALPHA_FEAT,)
        return tuple(self.ema_alphas or ())

    @property
    def export_in_dim(self) -> int:
        """width of the step-ONNX 'stream_features' input (raw_std keeps the legacy 336 interface)."""
        return self.in_dim if self.input_variant == "multiscale" else self.stream_input_dim

    def prep(self, feats):
        if self.input_variant in ("stream", "multiscale"):
            return feats
        x = feats[..., : self.raw_input_dim]
        return torch.clamp((x - self.x_mean) / self.x_std, -self.clamp_value, self.clamp_value)

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        return [torch.zeros(1, B, self.hidden_dim, device=device) for _ in range(self.n_layers)]

    in_drop: float = 0.0          # 2026-11-13 locked input dropout (training only; set_rnn_regularisation)

    def backbone(self, feats, hs):
        x = self.input_proj(self.in_norm(self.prep(feats)))
        if self.training and self.in_drop > 0.0:
            x = _locked_dropout(x, self.in_drop)
        nhs = []
        for blk, h in zip(self.blocks, hs):
            x, nh = blk(x, h)
            nhs.append(nh)
        return self.out_norm(x), nhs

    def forward_seq(self, feats, hs):
        """(B,T,in) -> y_direct (B,T,2), p_logits, delta (None in eval), next hidden list."""
        h, nhs = self.backbone(feats, hs)
        y = self.direct_out(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        return y, p, d, nhs

    # trainy-compatible 2-layer API
    def forward_from_stream_features(self, stream_features, hidden_0, hidden_1):
        y, p, d, nhs = self.forward_seq(stream_features, [hidden_0, hidden_1])
        return y, p, d, nhs[0], nhs[1]


# ----------------------------------------------------------------------------------------------- Siamese (2026-11-15)
def _siam_index(raw_dim: int = 112, groups: int = 3):
    """Column indices of the instrument-0 / instrument-1 / a0-a7 blocks inside the 'stream' input [x, dx, x-ema]
    (groups x raw_dim). Raw layout: columns 0-51 = i0, 52-103 = i1 (same 52-column layout), 104-111 = a0..a7."""
    i0 = [g * raw_dim + c for g in range(groups) for c in range(0, 52)]
    i1 = [g * raw_dim + c for g in range(groups) for c in range(52, 104)]
    ia = [g * raw_dim + c for g in range(groups) for c in range(104, raw_dim)]
    return i0, i1, ia


class SiamInputProj(nn.Module):
    """Shared input projection: ONE Linear maps [instrument block, a block] of i0 and of i1 to half the hidden width
    each; output = [f(i0, a), f(i1, a)]. dense() returns the exactly equivalent Linear(in_dim -> H) weight and bias."""

    def __init__(self, in_dim: int, hidden_dim: int, raw_dim: int = 112):
        super().__init__()
        assert hidden_dim % 2 == 0 and in_dim % raw_dim == 0
        self.in_dim, self.hidden_dim = in_dim, hidden_dim
        i0, i1, ia = _siam_index(raw_dim, in_dim // raw_dim)
        self.register_buffer("idx0", torch.tensor(i0 + ia), persistent=False)
        self.register_buffer("idx1", torch.tensor(i1 + ia), persistent=False)
        self.lin = nn.Linear(len(i0) + len(ia), hidden_dim // 2)

    def forward(self, z):
        return torch.cat([self.lin(z[..., self.idx0]), self.lin(z[..., self.idx1])], dim=-1)

    def dense(self):
        hb = self.hidden_dim // 2
        w = self.lin.weight.detach().cpu()
        W = torch.zeros(self.hidden_dim, self.in_dim, dtype=w.dtype)
        W[:hb, self.idx0.cpu()] = w
        W[hb:, self.idx1.cpu()] = w
        b = self.lin.bias.detach().cpu()
        return W, torch.cat([b, b])


class SiamHighwayGRUBlock(_RegMixin, nn.Module):
    """HighwayGRUBlock with block-diagonal TIED weights = two towers (hidden/2 each) that share one GRU and one highway
    gate; the pre-LayerNorm stays over the full width, as in the dense block. Exactly equal to a HighwayGRUBlock holding
    dense_state() -> a Siamese model exports to the existing engines as an ordinary dense model."""

    def __init__(self, hidden_dim: int, dropout: float = 0.10):
        super().__init__()
        assert hidden_dim % 2 == 0
        self.hidden_dim, self.hb = hidden_dim, hidden_dim // 2
        self.norm = nn.LayerNorm(hidden_dim)
        self.gru = nn.GRU(self.hb, self.hb, batch_first=True)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.highway_gate = nn.Linear(self.hb * 2, self.hb)
        nn.init.constant_(self.highway_gate.bias, 0.5)

    def forward(self, x, h):
        B, hb = x.shape[0], self.hb
        xn = self.norm(x)
        res2 = torch.cat([x[..., :hb], x[..., hb:]], dim=0)            # (2B, T, hb): tower a rows, then tower b rows
        x2 = torch.cat([xn[..., :hb], xn[..., hb:]], dim=0)
        h2 = torch.cat([h[..., :hb], h[..., hb:]], dim=1).contiguous()
        out2, nh2 = self._gru(x2, h2)
        out_d = self._drop(out2)
        g = torch.sigmoid(self.highway_gate(torch.cat([res2, out_d], dim=-1)))
        mixed2 = (1.0 - g) * res2 + g * out_d
        mixed = torch.cat([mixed2[:B], mixed2[B:]], dim=-1)
        next_h = torch.cat([nh2[:, :B], nh2[:, B:]], dim=-1)
        return mixed, next_h

    def dense_state(self) -> dict:
        H, hb = self.hidden_dim, self.hb
        sd = {"norm.weight": self.norm.weight.detach().cpu().clone(), "norm.bias": self.norm.bias.detach().cpu().clone()}
        for nm in ("weight_ih_l0", "weight_hh_l0"):
            w = getattr(self.gru, nm).detach().cpu()
            W = torch.zeros(3 * H, H, dtype=w.dtype)
            for g in range(3):                                          # gate chunks r, z, n
                s = w[g * hb:(g + 1) * hb]
                W[g * H:g * H + hb, :hb] = s
                W[g * H + hb:(g + 1) * H, hb:] = s
            sd[f"gru.{nm}"] = W
        for nm in ("bias_ih_l0", "bias_hh_l0"):
            b = getattr(self.gru, nm).detach().cpu()
            sd[f"gru.{nm}"] = torch.cat([b[g * hb:(g + 1) * hb].repeat(2) for g in range(3)])
        G = self.highway_gate.weight.detach().cpu()                     # (hb, 2hb) over [res_tower, out_tower]
        W = torch.zeros(H, 2 * H, dtype=G.dtype)                        # dense input = [res_a, res_b, out_a, out_b]
        W[:hb, :hb] = G[:, :hb]
        W[:hb, H:H + hb] = G[:, hb:]
        W[hb:, hb:H] = G[:, :hb]
        W[hb:, H + hb:] = G[:, hb:]
        sd["highway_gate.weight"] = W
        sd["highway_gate.bias"] = self.highway_gate.bias.detach().cpu().repeat(2)
        return sd


class SiameseGRU(ResConnectomeAuxiliaryGRU):
    """2026-11-15 Siamese-instrument GRU (after the shared-weight book-side branches of arXiv 2505.22678; here the two
    branches are the two INSTRUMENTS, whose 52-column blocks share one layout -- the bid/ask split is not recoverable
    from the anonymised columns). Shared input projection + the first `siam_layers` highway GRU blocks run as two
    weight-tied towers (hidden/2 each); the remaining blocks are ordinary dense blocks that fuse the towers.
    to_dense_state_dict() gives the exactly equivalent ResConnectomeAuxiliaryGRU state (fine-tune / export / engines)."""

    def __init__(self, siam_layers: int = 1, **kw):
        super().__init__(**kw)
        assert self.input_variant == "stream" and self.block == "highway" and self.use_in_norm, "siamese: stream + highway only"
        assert 1 <= siam_layers <= self.n_layers
        self.siam_layers = int(siam_layers)
        self.input_proj = SiamInputProj(self.in_dim, self.hidden_dim, self.raw_input_dim)
        for i in range(self.siam_layers):
            self.blocks[i] = SiamHighwayGRUBlock(self.hidden_dim, dropout=self.dropout)

    def arch(self) -> dict:
        d = super().arch()
        d["siam_layers"] = self.siam_layers
        return d

    def to_dense_state_dict(self) -> dict:
        skip = ("input_proj.",) + tuple(f"blocks.{i}." for i in range(self.siam_layers))
        sd = {k: v.detach().cpu().clone() for k, v in self.state_dict().items() if not k.startswith(skip)}
        sd["input_proj.weight"], sd["input_proj.bias"] = self.input_proj.dense()
        for i in range(self.siam_layers):
            for k, v in self.blocks[i].dense_state().items():
                sd[f"blocks.{i}.{k}"] = v
        return sd


A6_COL_RAW = 110                       # FEATURE_COLUMNS.index("a6"): the quote-change marker column of the raw row x
MARKER_VALUE, MARKER_TOL = -5.19934, 1e-3


class TwoSpeedGRU(ResConnectomeAuxiliaryGRU):
    """'Hold & Strike' (2026-11-08): event-driven two-speed GRU.
    Fact it exploits: the targets change ONLY on quote-change marker rows (x[a6] == -5.19934, ~17% of rows; 858,264 of
    858,264 changes on H), so model capacity spent on the other ~83% of rows buys less; but information keeps arriving
    between markers (freezing the LB-best's prediction between markers costs -0.13 WP), so a real model must run every row.
      fast lane : the base model (input projection, n_layers blocks of width hidden_dim, out_norm) on EVERY row
      slow lane : slow_layers highway blocks of width slow_hidden, stepped ONLY on marker rows; input at a marker row =
                  slow_in([fast-lane output, normalised model input] at that row)
      heads     : read [fast output at t | slow output after the latest marker <= t] on every row
    Hidden list = fast blocks (1,B,H) ..., slow blocks (1,B,S) ..., then the slow lane's latest output (1,B,S), so chunked
    training and row-by-row inference carry it across chunk / row boundaries (the generic hs list of trainloop).
    Per-row cost ~ fast lane + (marker rate ~0.17) x slow lane; weights read per non-marker row = the fast lane only."""

    def __init__(self, slow_hidden: int = 512, slow_layers: int = 3, **kw):
        super().__init__(**kw)
        H, S, D = self.hidden_dim, int(slow_hidden), self.in_dim
        self.slow_hidden, self.slow_layers = S, int(slow_layers)
        self.slow_in = nn.Linear(H + D, S)
        self.slow_blocks = nn.ModuleList([HighwayGRUBlock(S, dropout=self.dropout) for _ in range(self.slow_layers)])
        self.slow_norm = nn.LayerNorm(S)
        hd, od, dp = self.head_dim, self.output_dim, self.dropout
        self.head_direct = nn.Sequential(nn.Linear(H + S, hd), nn.GELU(), nn.Dropout(dp) if dp > 0 else nn.Identity(),
                                         nn.Linear(hd, od))
        self.head_p = nn.Sequential(nn.Linear(H + S, hd), nn.GELU(), nn.Linear(hd, od))
        self.head_delta = nn.Sequential(nn.Linear(H + S, hd), nn.GELU(), nn.Linear(hd, od))
        nn.init.constant_(self.head_p[-1].bias, -2.5)
        nn.init.zeros_(self.head_delta[-1].weight)
        nn.init.zeros_(self.head_delta[-1].bias)

    def arch(self) -> dict:
        d = super().arch()
        d.update(ema_alphas=list(self.ema_alphas) if self.ema_alphas else None, block=self.block,
                 use_out_norm=self.use_out_norm, slow_hidden=self.slow_hidden, slow_layers=self.slow_layers)
        return d

    def zero_hidden(self, B: int, device) -> List[torch.Tensor]:
        return super().zero_hidden(B, device) + [torch.zeros(1, B, self.slow_hidden, device=device)
                                                 for _ in range(self.slow_layers + 1)]

    @staticmethod
    def marker(feats) -> torch.Tensor:
        """(B,T) bool: quote-change rows. Every input variant starts with the raw row x, so x[a6] is feats[..., 110]."""
        return (feats[..., A6_COL_RAW] - MARKER_VALUE).abs() < MARKER_TOL

    def forward_seq(self, feats, hs):
        """(B,T,in) -> y_direct (B,T,2), p_logits, delta (None in eval), next hidden list (see the class docstring)."""
        L, Ls = self.n_layers, self.slow_layers
        fast_hs, slow_hs, slow_last = hs[:L], hs[L:L + Ls], hs[L + Ls]
        xin = self.in_norm(self.prep(feats))
        x = self.input_proj(xin)
        nfast = []
        for blk, h in zip(self.blocks, fast_hs):
            x, nh = blk(x, h)
            nfast.append(nh)
        hf = self.out_norm(x)                                                   # (B,T,H)
        mk = self.marker(feats)                                                 # (B,T)
        B, T = mk.shape
        cnt = mk.sum(1)                                                         # markers per sequence in this chunk
        K = int(cnt.max().item()) if B > 0 else 0
        if K > 0:
            dev = feats.device
            pos = torch.arange(T, device=dev).expand(B, T)
            mpos = torch.where(mk, pos, pos + T).argsort(dim=1)[:, :K]          # marker rows in order, padding after
            z = torch.cat([hf, xin], -1)
            s = self.slow_in(torch.gather(z, 1, mpos[..., None].expand(B, K, z.shape[-1])))   # (B,K,S)
            has = cnt > 0
            last_i = (cnt - 1).clamp_min(0)                                     # each sequence's last real marker
            bi = torch.arange(B, device=dev)
            nslow = []
            for blk, h in zip(self.slow_blocks, slow_hs):                        # HighwayGRUBlock, step = marker
                res = s
                out, _ = blk.gru(blk.norm(s), h)                                # out[:, k] = state after marker k
                hk = out[bi, last_i]                                            # (B,S): state after the last REAL marker
                nslow.append(torch.where(has[None, :, None], hk[None], h))       # (padding steps come last: ignored)
                out_d = blk.drop(out)
                g = torch.sigmoid(blk.highway_gate(torch.cat([res, out_d], -1)))
                s = (1.0 - g) * res + g * out_d
            so = self.slow_norm(s)                                              # (B,K,S)
            new_last = torch.where(has[:, None], so[bi, last_i], slow_last[0])[None]
            ext = torch.cat([slow_last.transpose(0, 1), so], 1)                 # (B,K+1,S); 0 = carried from before
            ci = mk.long().cumsum(1)                                            # markers seen up to and incl. row t
            srow = torch.gather(ext, 1, ci[..., None].expand(B, T, ext.shape[-1]))
        else:
            nslow, new_last = list(slow_hs), slow_last
            srow = slow_last.transpose(0, 1).expand(B, T, self.slow_hidden)
        h = torch.cat([hf, srow], -1)
        y = self.head_direct(h)
        p = self.head_p(h)
        d = self.head_delta(h) if self.training else None
        return y, p, d, nfast + nslow + [new_last]

    def macs_per_row(self, marker_rate: float = 0.168) -> dict:
        """multiply-accumulates per row (weights read per row ~ the same count): fast lane every row, slow lane
        marker_rate of rows; highway block = W (3H x H) + R (3H x H) + gate (2H x H)."""
        H, S, D, hd = self.hidden_dim, self.slow_hidden, self.in_dim, self.head_dim
        fast = D * H + self.n_layers * 8 * H * H
        slow = (H + D) * S + self.slow_layers * 8 * S * S
        heads = (H + S) * hd + hd * 2
        return dict(fast=fast, slow=slow, heads=heads, per_row=fast + heads + marker_rate * slow)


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
    variant = "raw_std" if "x_mean" in sd else ("multiscale" if "feat_alphas" in sd else "stream")
    d = dict(hidden_dim=int(W.shape[0]), n_layers=n_layers, input_variant=variant,
             head_dim=int(sd["head_direct.0.weight"].shape[0]), use_in_norm="in_norm.weight" in sd)
    if variant == "multiscale":
        d["ema_alphas"] = [float(a) for a in sd["feat_alphas"].double().cpu().reshape(-1).tolist()]
    if "blocks.0.highway_gate.weight" in sd:
        pass                                           # legacy default 'highway' (not written into the dict)
    elif "blocks.0.scale" in sd:
        d["block"] = "resscale"
    elif "blocks.0.gate_down.weight" in sd:
        d["block"] = "lrgate"
    else:
        d["block"] = "plain"
    if "out_norm.weight" not in sd:
        d["use_out_norm"] = False
    if "hl_centers" in sd:                             # HL-Gauss output head
        c = sd["hl_centers"].double().cpu().reshape(-1)
        w = float(c[1] - c[0])
        d.update(hl_bins=int(c.numel()), hl_vmin=round(float(c[0]) - w / 2, 6), hl_vmax=round(float(c[-1]) + w / 2, 6))
    if "slow_in.weight" in sd:                         # TwoSpeedGRU ('Hold & Strike')
        d["slow_hidden"] = int(sd["slow_in.weight"].shape[0])
        d["slow_layers"] = len({k.split(".")[1] for k in sd if k.startswith("slow_blocks.") and k.endswith("gru.weight_ih_l0")})
    return d


_ARCH_KEYS = ("raw_input_dim", "hidden_dim", "head_dim", "output_dim", "dropout", "n_layers", "input_variant",
              "use_in_norm", "clamp_value", "ema_alphas", "block", "use_out_norm", "slow_hidden", "slow_layers",
              "hl_bins", "hl_vmin", "hl_vmax")


def _arch_from_run_config(path: Path) -> Optional[dict]:
    """arch stored in <run dir>/config.json (toolkit runs), for checkpoints saved without an 'arch' key."""
    p = Path(path).resolve()
    for d in (p.parent.parent, p.parent):
        cj = d / "config.json"
        if cj.exists():
            try:
                a = json.loads(cj.read_text(encoding="utf-8")).get("arch")
            except Exception:  # noqa: BLE001
                a = None
            if a:
                return dict(a)
    return None


def load_checkpoint(path: str | Path, weights: str = "auto", dropout: float = 0.10, device="cpu"):
    """Load any of: trainy format (model_state + cal_alpha/beta; e.g. resgru_auxiliary_epoch5.pt),
    trainer_resume format (model_state_dict + ema_state_dict + optimizer...; e.g. checkpoint_best.pt),
    or this toolkit's checkpoints (same keys as trainer_resume + 'arch' + 'config').
    Architecture: ckpt['arch'], else the run's config.json['arch'] (if it matches the state_dict), else inferred.
    weights: 'ema' (require EMA shadow), 'raw' (stored weights), 'auto' (EMA if present else stored).
    Returns (model on device, ckpt dict, meta)."""
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    if "model_state_dict" in ck:
        sd, fmt = ck["model_state_dict"], ("next" if "arch" in ck else "trainer_resume")
    elif "model_state" in ck:
        sd, fmt = ck["model_state"], "trainy"
    else:
        sd, fmt = ck, "state_dict"
    arch = ck.get("arch")
    if not arch:
        inferred = infer_arch_from_state_dict(sd)
        cfg_arch = _arch_from_run_config(path)
        arch = inferred
        if cfg_arch and all(cfg_arch.get(k) == v for k, v in inferred.items() if k in cfg_arch and k != "ema_alphas"):
            arch = cfg_arch
    arch = {k: v for k, v in dict(arch).items() if k in _ARCH_KEYS}
    arch["dropout"] = dropout
    model = (TwoSpeedGRU if arch.get("slow_hidden") else ResConnectomeAuxiliaryGRU)(**arch)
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
def ema_exact_np(X: np.ndarray, alpha: float = EMA_ALPHA_FEAT, dtype=np.float32) -> np.ndarray:
    """EMA with the exact op order of the deployed engines:  ema += a*(x-ema), ema_0 = x_0.
    dtype float32 (default): 'stream' features (solution.py / C engine float32 recurrence);
    dtype float64: 'multiscale' features (engine2 float64 recurrence). X: (B,T,D) float32 -> (B,T,D) dtype."""
    B, T, D = X.shape
    out = np.empty(X.shape, dtype)
    ema = X[:, 0].astype(dtype)
    out[:, 0] = ema
    a = dtype(alpha)
    for t in range(1, T):
        ema += a * (X[:, t].astype(dtype, copy=False) - ema)
        out[:, t] = ema
    return out


def multiscale_exact_np(X: np.ndarray, alphas: Sequence[float], state: Optional[tuple] = None,
                        return_state: bool = False):
    """'multiscale' model input with the deployed arithmetic: [x, dx, float32(x - ema64(a)) for a in alphas].
    X (B,T,112) float32 -> (B,T,112*(2+k)) float32. All rates advance together in one float64 loop over t.
    state=(ema64 (k,B,D), prev (B,D)) continues a sequence chunk-wise (None = X[:,0] starts the sequence)."""
    X = np.asarray(X, np.float32)
    B, T, D = X.shape
    k = len(alphas)
    out = np.empty((B, T, D * (2 + k)), np.float32)
    out[:, :, :D] = X
    a = np.asarray(alphas, np.float64).reshape(k, 1, 1)
    if state is None:
        ema = np.repeat(X[None, :, 0].astype(np.float64), k, axis=0)      # (k,B,D)
        prev = X[:, 0]
        t_start = 1
    else:
        ema = state[0].copy()
        prev = state[1]
        t_start = 0
    out[:, 0, D:2 * D] = X[:, 0] - prev
    out[:, 1:, D:2 * D] = X[:, 1:] - X[:, :-1]
    dev = np.empty((B, k, D), np.float64)
    for t in range(T):
        xt = X[:, t].astype(np.float64)
        if t >= t_start:
            ema += a * (xt[None] - ema)
        np.subtract(xt[:, None, :], ema.transpose(1, 0, 2), out=dev)
        out[:, t, 2 * D:] = dev.reshape(B, k * D)
    if return_state:
        return out, (ema, X[:, -1].copy())
    return out


def multiscale_fast_torch(X: torch.Tensor, alphas: Sequence[float]) -> torch.Tensor:
    """training-time 'multiscale' input: blocked fp32 EMA scans (measured <= ~2e-6 from the float64 recurrence on
    valid data for rates >= 5e-4), written into one preallocated tensor."""
    B, T, D = X.shape
    k = len(alphas)
    out = torch.empty(B, T, D * (2 + k), device=X.device, dtype=torch.float32)
    out[:, :, :D] = X
    out[:, 0, D:2 * D] = 0.0
    out[:, 1:, D:2 * D] = X[:, 1:] - X[:, :-1]
    for j, a in enumerate(alphas):
        E = ema_fast_torch(X, float(a))
        torch.sub(X, E, out=out[:, :, (2 + j) * D:(3 + j) * D])
        del E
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


def model_inputs(X: torch.Tensor, variant: str, exact_ema: Optional[np.ndarray] = None,
                 alphas: Optional[Sequence[float]] = None) -> torch.Tensor:
    """Full-sequence model input on X's device (training path: blocked scans).
    'raw_std' needs only x (standardised in-model); 'multiscale' needs alphas."""
    if variant == "raw_std":
        return X
    if variant == "multiscale":
        return multiscale_fast_torch(X, alphas if alphas is not None else MS_DEFAULT_ALPHAS)
    E = torch.from_numpy(exact_ema).to(X.device) if exact_ema is not None else ema_fast_torch(X)
    return stream_from_ema(X, E)


def model_inputs_for(model: "ResConnectomeAuxiliaryGRU", X: torch.Tensor, exact: bool = False) -> torch.Tensor:
    """Model input for X (B,T,112) on X's device. exact=False: training path (blocked scans, == model_inputs);
    exact=True: the deployed engines' arithmetic (float32 EMA for 'stream', float64 EMAs for 'multiscale')."""
    v = model.input_variant
    if not exact:
        return model_inputs(X, v, alphas=model.ema_alphas)
    Xn = X.detach().cpu().numpy().astype(np.float32, copy=False)
    if v == "stream":
        return model_inputs(X, v, exact_ema=ema_exact_np(Xn))
    if v == "multiscale":
        return torch.from_numpy(multiscale_exact_np(Xn, model.ema_alphas)).to(X.device)
    return X


def exact_features_np(model: "ResConnectomeAuxiliaryGRU", X: np.ndarray) -> np.ndarray:
    """(T,112) or (B,T,112) float32 -> the step-ONNX 'stream_features' rows with the deployed arithmetic:
    336 columns [x, dx, x-ema32(0.1)] for 'stream' and 'raw_std' (legacy interface), 112*(2+k) for 'multiscale'."""
    X = np.asarray(X, np.float32)
    one = X.ndim == 2
    Xb = X[None] if one else X
    if model.input_variant == "multiscale":
        F_ = multiscale_exact_np(Xb, model.ema_alphas)
    else:
        F_ = stream_from_ema(torch.from_numpy(Xb), torch.from_numpy(ema_exact_np(Xb))).numpy()
    return F_[0] if one else F_


# ----------------------------------------------------------------------------------------------- data
class SeqReader:
    """Row-group reader for train/valid parquet (one row group == one 20k sequence)."""

    def __init__(self):
        import pyarrow.parquet as pq
        self.pf = {"valid": pq.ParquetFile(str(VALID_PQ)), "train": pq.ParquetFile(str(TRAIN_PQ))}
        self.has_scored = {k: "is_scored" in v.schema_arrow.names for k, v in self.pf.items()}
        self.has_scored["trainswap"] = False
        self._swap_a6 = None

    def n_groups(self, kind: str) -> int:
        return self.pf["train" if kind == "trainswap" else kind].num_row_groups

    def read(self, kind: str, g: int, targets: bool = True):
        if kind == "trainswap":
            # instrument-swap recipe (research/clean_v2_20261111): train sequence g with i0 <-> i1 column blocks
            # swapped and a6 replaced by the rebuilt a6 of i1 (cache/iswap_a6_train.npy, iswap_build_a6.py).
            X, Y, S = self.read("train", g, targets)
            if self._swap_a6 is None:
                self._swap_a6 = np.load(os.environ.get("ISWAP_A6", str(TOOLKIT / "cache" / "iswap_a6_train.npy")),
                                        mmap_mode="r")
            a6 = np.asarray(self._swap_a6[int(g)], np.float32)
            if not np.isfinite(a6).all():
                raise ValueError(f"no rebuilt a6 for train group {g}")
            Xs = X.copy()
            Xs[:, 0:52] = X[:, 52:104]
            Xs[:, 52:104] = X[:, 0:52]
            Xs[:, 110] = a6
            return Xs, Y, S
        cols = FEATURE_COLUMNS + (TARGET_COLUMNS + (["is_scored"] if self.has_scored[kind] else []) if targets else [])
        t = self.pf[kind].read_row_group(int(g), columns=cols, use_threads=True)
        if t.num_rows != SEQ_LEN:
            raise ValueError("row group is not one 20k sequence")
        X = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32, copy=False)
        if DROP_COLS is not None:
            X[:, DROP_COLS] = 0.0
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
    lambda_rank: float = 0.0       # ROUND 5 "QR": + lambda_rank * rank_loss (pairwise row ordering, metric-weighted)
    rank_pairs: int = 8192         # random row pairs per chunk and target
    rank_tau: float = 0.5          # logistic scale in units of the chunk's prediction std
    hl_weight: float = 1.0         # HL-Gauss models only (pred carries .hl_logits): the level term is hl_weight * CE;
                                   #   hl_weight <= 0 -> the usual squared error on the HL output mean (e.g. MSE fine-tune)
    hl_sigma: float = 0.75         #   of the HL-Gauss target (Gaussian of std hl_sigma bin widths), same row weights
    lambda_level: float = 0.0      # level head (level.py LevelGRU): + lambda_level * CE of the true tick level
    lambda_seq: float = 0.0        # level sequence model (level.py LevelSeqGRU): + lambda_seq * causal filter NLL
    level_weight: str = "uniform"  # level loss row weights: uniform | absy (|y|+floor, metric-like) | sqrty
    level_floor: float = 0.1
    target_weights: Tuple[float, float] = (1.0, 1.0)   # per-target loss weights (softlabels.compute_loss_soft only);
                                                       # (2, 0) = a t0-only model; (1, 1) runs the original code path
    # Lattice Latch (latch.py LatchGRU): all 0 = off (original code path)
    lambda_stair: float = 0.0      # + lambda_stair * [(|y|+stair_floor)-weighted MSE + stair_corr * (1 - wPearson)] of
    stair_floor: float = 0.1       #   the HARD staircase output (straight-through)
    stair_corr: float = 0.15
    lambda_jumpk: float = 0.0      # + lambda_jumpk * CE of the true tick change on change-marker rows (jump kernel)
    latch_rate: float = 0.02       # target revisions per row without a marker (dual ascent on the revision price)
    latch_dual_lr: float = 1.0
    latch_ramp: int = 0            # optimizer steps over which the staircase / revision terms ramp in (0 = none)
    latch_hit: float = 0.0         # + latch_hit * (|y|-weighted share of big target rows whose committed level misses)
    latch_hit_big: float = 1.0     #   big target row: |y| >= this
    # Orthogonal Move/Spread & Per-Sequence Directional Loss (2026-11-10; all 0.0 = off, original code path)
    lambda_move_seq: float = 0.0   # + lambda_move_seq * per-sequence |y|-weighted (1 - Pearson) on (t0, t1) & Move
    lambda_dir: float = 0.0        # + lambda_dir * scale-free big-move directional sign-margin loss on Move = (t0 - t1)/2
    dir_tau: float = 0.35          # margin temperature in units of per-sequence detached std(pred_move)
    dir_min_move: float = 1.20     # minimum |hard_move| = |t0 - t1|/2 to apply the big-move directional sign-margin loss


def move_dir_loss(pred: torch.Tensor, target: torch.Tensor, yc: torch.Tensor, s: torch.Tensor,
                  cfg: "LossCfg") -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-sequence weighted Pearson on (t0, t1) + Move m = (t0 - t1)/2, plus scale-free big-move sign-margin loss.
    pred, target, yc: (B, T, 2); s: (B, T) row multiplier.
    Returns (loss_move_seq, loss_dir) as float32 scalars."""
    eps = cfg.eps
    sf = s.float()
    zero = torch.zeros((), device=pred.device, dtype=torch.float32)

    # 1. Per-sequence |y_k|-weighted Pearson on t0 and t1 (gives coarse sequences equal gradient weight per sequence)
    seq_losses = []
    for k in range(2):
        pk = pred[..., k].float()
        tk = target[..., k].float()
        wk = yc[..., k].float().abs() * sf
        Wk = wk.sum(dim=1).clamp_min(eps)
        pm = (wk * pk).sum(dim=1, keepdim=True) / Wk[:, None]
        tm = (wk * tk).sum(dim=1, keepdim=True) / Wk[:, None]
        pc, tc = pk - pm, tk - tm
        vp = (wk * pc.square()).sum(dim=1)
        vt = (wk * tc.square()).sum(dim=1)
        cov = (wk * pc * tc).sum(dim=1)
        corr = cov / (torch.sqrt(vp * vt + eps) + eps)
        ok = (Wk > 0.5) & (vt > 1e-4)
        if ok.any():
            seq_losses.append((1.0 - corr[ok]).mean())

    # Plus per-sequence Pearson on Move = (t0 - t1)/2
    p_m = 0.5 * (pred[..., 0].float() - pred[..., 1].float())
    t_m = 0.5 * (target[..., 0].float() - target[..., 1].float())
    y_m = 0.5 * (yc[..., 0].float() - yc[..., 1].float())
    w_m = 0.5 * (yc[..., 0].float().abs() + yc[..., 1].float().abs()) * sf
    W_seq = w_m.sum(dim=1).clamp_min(eps)
    pm_seq = (w_m * p_m).sum(dim=1, keepdim=True) / W_seq[:, None]
    tm_seq = (w_m * t_m).sum(dim=1, keepdim=True) / W_seq[:, None]
    pc_m = p_m - pm_seq
    tc_m = t_m - tm_seq
    vp_seq = (w_m * pc_m.square()).sum(dim=1)
    vt_seq = (w_m * tc_m.square()).sum(dim=1)
    cov_seq = (w_m * pc_m * tc_m).sum(dim=1)
    corr_seq = cov_seq / (torch.sqrt(vp_seq * vt_seq + eps) + eps)
    valid_seq = (W_seq > 0.5) & (vt_seq > 1e-4)
    if valid_seq.any():
        seq_losses.append((1.0 - corr_seq[valid_seq]).mean())

    loss_move_seq = sum(seq_losses) / len(seq_losses) if seq_losses else zero

    # 2. Scale-free big-move directional sign-margin loss (only on genuinely large moves |y_m| >= dir_min_move)
    loss_dir = zero
    if cfg.lambda_dir > 0:
        big = (y_m.abs() >= cfg.dir_min_move) & (t_m.abs() > 1e-3) & (sf > 0)
        if big.any():
            std_seq = torch.sqrt(vp_seq / W_seq + eps).detach().clamp_min(0.05)[:, None]
            z = torch.sign(t_m) * p_m / (cfg.dir_tau * std_seq)
            w_d = w_m * big.float()
            loss_dir = (w_d * F.softplus(-z)).sum() / w_d.sum().clamp_min(eps)
    return loss_move_seq, loss_dir


_RANK_GEN: Dict[str, torch.Generator] = {}


def rank_loss(pred: torch.Tensor, target: torch.Tensor, yc: torch.Tensor, s: torch.Tensor, cfg: "LossCfg") -> torch.Tensor:
    """Pairwise ordering loss (RankNet-style) for the quantile-mapped output, which depends only on the ORDER of the
    predictions. Random pairs (i, j) of rows of the chunk (any sequence; s > 0): softplus(-sign(t_i - t_j) *
    (p_i - p_j) / (tau * std(p))), weighted by (|y_i| + |y_j|) / 2 * s_i * s_j (the metric's |y| weights on the hard
    label); pairs with |t_i - t_j| <= 1e-3 are skipped. target t = the level/Pearson target (soft or hard).
    Scale-free (prediction std detached), so it does not fight the level term over the output scale. A private
    generator (fixed seed per device) draws the pairs, leaving the global RNG streams untouched."""
    eps = cfg.eps
    B, T, K = pred.shape
    P = pred.reshape(B * T, K).float()
    G = target.reshape(B * T, K).float()
    Wy = yc.abs().reshape(B * T, K).float()
    S = s.reshape(B * T).float()
    idx = (S > 0).nonzero().squeeze(1)
    zero = torch.zeros((), device=pred.device, dtype=torch.float32)
    if idx.numel() < 2:
        return zero
    key = str(pred.device)
    if key not in _RANK_GEN:
        _RANK_GEN[key] = torch.Generator(device=pred.device).manual_seed(20261104)
    g = _RANK_GEN[key]
    i = idx[torch.randint(idx.numel(), (cfg.rank_pairs,), device=pred.device, generator=g)]
    j = idx[torch.randint(idx.numel(), (cfg.rank_pairs,), device=pred.device, generator=g)]
    out = zero
    for c in range(K):
        d = G[i, c] - G[j, c]
        w = 0.5 * (Wy[i, c] + Wy[j, c]) * S[i] * S[j] * (d.abs() > 1e-3).float()
        sp = P[idx, c].std().detach().clamp_min(eps)
        z = torch.sign(d) * (P[i, c] - P[j, c]) / (cfg.rank_tau * sp)
        out = out + (w * F.softplus(-z)).sum() / w.sum().clamp_min(eps)
    return out / K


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
    hl = getattr(pred, "hl_logits", None)
    err = (pred - yc).square() if (hl is None or cfg.hl_weight <= 0) else cfg.hl_weight * hl_ce(hl, yc, pred.hl_support, cfg.hl_sigma)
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
    if cfg.lambda_rank > 0:       # not added to the returned parts (trainers sum a fixed key set)
        total = total + cfg.lambda_rank * rank_loss(pred, yc, yc, s, cfg)
    if cfg.lambda_move_seq > 0 or cfg.lambda_dir > 0:
        l_mseq, l_dir = move_dir_loss(pred, yc, yc, s, cfg)
        total = total + cfg.lambda_move_seq * l_mseq + cfg.lambda_dir * l_dir
    if cfg.lambda_level > 0:      # level head: logits of the forward call that produced pred (level.LAST)
        import level as LV
        total = total + cfg.lambda_level * LV.level_ce(y, s, mode=cfg.level_weight, floor=cfg.level_floor)
    if cfg.lambda_seq > 0 and torch.is_grad_enabled():   # level sequence model: filter NLL (training only)
        import level as LV
        total = total + cfg.lambda_seq * LV.seq_filter_loss(LV.SEQ_MODEL["model"], y, s)
    if (cfg.lambda_stair > 0 or cfg.lambda_jumpk > 0) and torch.is_grad_enabled():   # Lattice Latch (training only;
        import latch as LT                                                          # softlabels' nested hard-label
        total = total + LT.latch_loss(y, s, cfg)                                    # log call runs under no_grad)
    return total, dict(level=loss_level, jump=loss_jump, delta=loss_delta, corr=loss_corr)


# ----------------------------------------------------------------------------------------------- schedule
def hl_centers(bins: int, vmin: float, vmax: float) -> torch.Tensor:
    """HL-Gauss bin centres (float32): bins equal-width bins on [vmin, vmax]."""
    w = (vmax - vmin) / bins
    return (vmin + w * (torch.arange(bins, dtype=torch.float64) + 0.5)).float()


def hl_gauss_target(t: torch.Tensor, bins: int, vmin: float, vmax: float, sigma_bins: float = 0.75) -> torch.Tensor:
    """HL-Gauss target (Imani & White 2018; Farebrother et al. 2024): N(t, (sigma_bins * width)^2) integrated over each
    bin of [vmin, vmax], renormalised over the support. t (...) -> (..., bins) float32."""
    w = (vmax - vmin) / bins
    edges = vmin + w * torch.arange(bins + 1, device=t.device, dtype=torch.float32)
    cdf = 0.5 * (1.0 + torch.erf((edges - t.float().unsqueeze(-1)) / (sigma_bins * w * math.sqrt(2.0))))
    q = cdf[..., 1:] - cdf[..., :-1]
    return q / q.sum(-1, keepdim=True).clamp_min(1e-12)


def hl_ce(logits: torch.Tensor, t: torch.Tensor, support, sigma_bins: float = 0.75) -> torch.Tensor:
    """per-row, per-target cross-entropy of the HL-Gauss target of t under the head's logits: (B,T,K,bins) -> (B,T,K)."""
    q = hl_gauss_target(t.clamp(-2.0, 2.0), logits.shape[-1], support[0], support[1], sigma_bins)
    return -(q * torch.log_softmax(logits.float(), dim=-1)).sum(-1)


def make_lr_lambda(total_steps: int, warmup_frac: float = 0.05, floor: float = 0.03, kind: str = "cosine"):
    """trainy.py:848-857 (warm-up 5%, cosine to 3% floor); 'constant' = warm-up then flat.
    'wsd' / 'wsd<frac>' (2026-11-12, warmup-stable-decay): warm-up, flat at the peak, then the cosine to the floor only over
    the last <frac> of the steps (default 0.15) -- keeps the lr high while late-training targets change (GTA)."""
    warm = int(total_steps * warmup_frac)
    wsd = kind.startswith("wsd")
    dfrac = float(kind[3:]) if wsd and len(kind) > 3 else 0.15
    dstart = max(warm, int(round(total_steps * (1.0 - dfrac))))

    def f(step: int) -> float:
        if step < warm:
            return float(step + 1) / float(max(1, warm))
        if kind == "constant":
            return 1.0
        if wsd:
            if step < dstart:
                return 1.0
            prog = min(1.0, float(step - dstart) / float(max(1, total_steps - dstart)))
            return 0.5 * (1.0 + math.cos(math.pi * prog)) * (1.0 - floor) + floor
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
            ms = model.input_variant == "multiscale"
            if ms:                         # exact float64-EMA features computed chunk by chunk (low memory)
                Xt = feats = None
                ms_state = None
            else:
                E = ema_exact_np(X) if model.input_variant == "stream" else None
                Xt = torch.from_numpy(X).to(device)
                feats = model_inputs(Xt, model.input_variant, exact_ema=E)
            hs = model.zero_hidden(B, device)
            outs = []
            for s in range(0, SEQ_LEN, chunk):
                if ms:
                    fc, ms_state = multiscale_exact_np(X[:, s:s + chunk], model.ema_alphas, ms_state, return_state=True)
                    y, _, _, hs = model.forward_seq(torch.from_numpy(fc).to(device), hs)
                else:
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
    dummy = (torch.zeros(1, 1, model.export_in_dim),) + tuple(torch.zeros(1, 1, H) for _ in range(L))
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


def ort_run_sequence(sess, X: np.ndarray, hidden: int, n_layers: int = 2, feats: Optional[np.ndarray] = None) -> np.ndarray:
    """Row-by-row ORT with exact solution.py feature arithmetic. X (T,112) -> pred (T,2).
    feats: precomputed (T,F) step inputs (exact_features_np) -- required for 'multiscale' models."""
    if feats is not None:
        T = feats.shape[0]
        hs = [np.zeros((1, 1, hidden), np.float32) for _ in range(n_layers)]
        out = np.zeros((T, 2), np.float32)
        for t in range(T):
            r = sess.run(None, {"stream_features": feats[t].reshape(1, 1, -1),
                                **{f"hidden_{k}": hs[k] for k in range(n_layers)}})
            out[t] = r[0][0, 0]
            hs = list(r[2:])
        return out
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


SOLUTION_ORT_MS_TEMPLATE = '''"""ORT step solution ('multiscale' input) generated by next/nextlib.py.
Features per row: [x, dx, float32(x - ema64(a)) for a in ALPHAS], ema64 = float64 recurrence ema += a*(x-ema)."""
from pathlib import Path
import os
import numpy as np
import onnxruntime as ort

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")
ALPHAS = __ALPHAS__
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
        self.k = len(ALPHAS)
        self.a = np.asarray(ALPHAS, np.float64).reshape(-1, 1)
        self.h = [np.zeros((1, 1, HIDDEN), np.float32) for _ in range(N_LAYERS)]
        self.prev_x = np.zeros((112,), np.float32)
        self.ema = np.zeros((self.k, 112), np.float64)
        self.buf = np.zeros((1, 1, 112 * (2 + self.k)), np.float32)

    def predict(self, data_point):
        state = np.asarray(data_point.state, dtype=np.float32)
        xd = state.astype(np.float64)
        if self.cur != data_point.seq_ix or data_point.step_in_seq == 0:
            self.cur = data_point.seq_ix
            for h in self.h:
                h.fill(0.0)
            np.copyto(self.prev_x, state)
            self.ema[:] = xd
        else:
            self.ema += self.a * (xd - self.ema)
        self.buf[0, 0, :112] = state
        self.buf[0, 0, 112:224] = state - self.prev_x
        self.buf[0, 0, 224:] = (xd - self.ema).reshape(-1)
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


def write_ort_package(onnx_path: Path, out_dir: Path, hidden: int, n_layers: int,
                      alphas: Optional[Sequence[float]] = None) -> Path:
    """ORT step package. alphas=None: legacy 'stream'/'raw_std' template (unchanged); else 'multiscale' template."""
    import zipfile
    assert_safe_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(onnx_path, out_dir / "model.onnx")
    if alphas is None:
        src = SOLUTION_ORT_TEMPLATE.replace("__HIDDEN__", str(hidden)).replace("__LAYERS__", str(n_layers))
    else:
        src = SOLUTION_ORT_MS_TEMPLATE.replace("__ALPHAS__", repr([float(a) for a in alphas])) \
            .replace("__HIDDEN__", str(hidden)).replace("__LAYERS__", str(n_layers))
    (out_dir / "solution.py").write_text(src, encoding="utf-8")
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
    assert legacy_c_compatible(model), "legacy engine_pkg supports only stream/highway/2 layers/in+out norm/head 64"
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


def legacy_c_compatible(model: ResConnectomeAuxiliaryGRU) -> bool:
    """True when the verified legacy engine (engine_pkg/) can run the model."""
    return (model.input_variant == "stream" and model.n_layers == 2 and model.head_dim == 64
            and model.hidden_dim % 64 == 0 and getattr(model, "block", "highway") == "highway"
            and model.use_in_norm and getattr(model, "use_out_norm", True))


def engine2_modules():
    """engine2/e2_extract and engine2/e2_package (unique module names; engine2/ is put on sys.path)."""
    d = str(TOOLKIT / "engine2")
    if d not in sys.path:
        sys.path.append(d)
    import e2_extract
    import e2_package
    return e2_extract, e2_package


def engine2_member(model: ResConnectomeAuxiliaryGRU, alpha=(1.0, 1.0), beta=(0.0, 0.0), desc: str = "",
                   verify: bool = True):
    """(W, cfg, desc) of one engine2 member, taken from the model's state_dict (EMA weights must already be
    applied) and its arch; verified against an independent float64 torch module (engine2/e2_extract.py)."""
    ex, _ = engine2_modules()
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    W, cfg, d = ex.member_from_model_state(sd, model.arch(), cal=(np.asarray(alpha, np.float32), np.asarray(beta, np.float32)),
                                           verify=verify)
    return W, cfg, (desc + " " if desc else "") + d


def package_engine2(members, out_dir: Path, fp16: bool = False, weights: Optional[Sequence[float]] = None,
                    fallback: int = 1, probe: int = 0, signature: bool = False, log=None) -> dict:
    """engine2 C package (mixed variants / hidden sizes) -> out_dir/ and out_dir.zip. members: [(W, cfg, desc)].
    The ORT fallback holds the first `fallback` members (default member 0 only)."""
    _, ep = engine2_modules()
    assert_safe_output(out_dir)
    zp = out_dir.with_suffix(".zip")
    if out_dir.exists() or zp.exists():
        raise FileExistsError(out_dir)
    assert_safe_output(zp)
    info = ep.build(out_dir, members, weights=weights, fp16=fp16, probe=probe, signature=signature, fallback=fallback,
                    log=log or (lambda *a: None))
    info["packager"] = "engine2 (next/engine2/e2_package.py)"
    return info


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
