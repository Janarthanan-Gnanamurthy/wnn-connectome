"""Train a stateful GRU for the Alfa Connectome task, focused on the rows that are scored.

Model: the baseline's architecture (stacked GRU over the 112 features, linear head for
[t0, t1], state carried over all 20,000 rows of a sequence) with a larger hidden size.
Training mirrors inference: every batch slot streams one sequence from step 0 to 19,999 in
chunks; the hidden state is carried between chunks (truncated BPTT) and reset only when the
slot starts a new sequence.

Objective. The metric counts only rows with is_scored (about 10% of rows) and those rows
behave differently from the rest. valid.parquet has that mask, train.parquet does not, but
the mask is largely predictable from the features (AUC about 0.88 with boosted trees). So:

  * validation sequences are split into folds: one fold is held out for scoring, the others
    teach a third output of the network to predict is_scored;
  * the target loss, on train.parquet rows, weights every row by |target| (as the metric
    does) times the network's own estimate of how scored the row is. Rows judged unscored
    keep a small weight (--unscored-weight).

Validation targets are not trained on: validation sequences only supply is_scored labels,
so the targets are learned from train.parquet alone (measured cost: none, 0.676 vs 0.677).
--valid-targets also fits the targets of the non-held-out validation sequences.

Regime focus (--regime-focus, off by default). Validation sequences come from a different
regime than most training sequences: a linear classifier on per-sequence feature summaries
tells them apart with AUC 0.96. With --regime-focus S, training sequences are drawn in
proportion to (how validation-like their features are)^S. Only features are used for this,
never validation targets, and the held-out fold takes no part in it.

The reported validation score is the official Global Weighted Pearson on the held-out fold,
i.e. on sequences the model never saw. With --fold -1 every validation sequence supplies
is_scored labels and the reported fold is no longer unseen.

    python train.py                                        # 2 x 192 GRU -> runs/focus_2x192_fold0/
    python train.py --conv 64 --out runs/conv              # causal convolutions in front of the GRU
    python train.py --attention 32 --out runs/attention    # the head also reads 32 past GRU states
    python train.py --init runs/gru_2x192/best.pt --lr 5e-4 --epochs 3   # start from a checkpoint
    python train.py --resume runs/focus_2x192_fold0/last.pt              # continue an interrupted run
    python train.py --export runs/focus_2x192_fold0/best.pt              # re-package, no training
    python train.py --export runs/a/last.pt runs/b/last.pt --out runs/pair   # average two models

Outputs in --out: best.pt, last.pt, train.log, metrics.jsonl, submission/ (solution.py,
engine.c, rows.npy and weights*.npz) and submission.zip, which is ready to upload.

Inference time is what limits model size: the scorer allows 60 minutes on one vCPU for
39.4M rows (91 us per row) and baseline.onnx already needs 30-45 us per row on a fast
laptop core. The exported solution.py therefore does not use ONNX Runtime. It compiles
engine.c with the machine's C compiler when it starts (the scorer image has gcc) and runs
the networks there, 2-3 times faster than numpy; if no compiler is available or the
compiled engine does not reproduce numpy on rows.npy, it runs the same networks in plain
numpy, which is itself about twice as fast as ONNX Runtime. Packaging checks both paths
against PyTorch and ends with a timing report that compares them with baseline.onnx here.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import threading
import time
import warnings
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from utils import (  # noqa: E402
    FEATURE_COLUMNS, METRIC_CLIP, N_FEATURES, SEQUENCE_LENGTH, TARGET_COLUMNS, WARMUP, DataPoint,
)

N_TARGETS = len(TARGET_COLUMNS)
MASK = N_FEATURES + N_TARGETS    # channel with is_scored: 1, 0, or -1 where the file has no mask
N_CHANNELS = MASK + 1
SCORED_PRIOR_LOGIT = -2.2        # about 10% of rows are scored
TEST_ROWS = 39_400_000           # docs/faq.md: 1,970 test sequences of 20,000 rows
TIME_LIMIT_MINUTES = 60
EVAL_CHUNK = 2_000               # rows per forward call during validation


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------

class Source:
    """A parquet file in which every row group is one 20,000-row sequence."""

    def __init__(self, path, has_mask):
        self.path = str(path)
        self.metadata = pq.read_metadata(self.path)
        self.n_sequences = self.metadata.num_row_groups
        self.columns = [*FEATURE_COLUMNS, *TARGET_COLUMNS, *(["is_scored"] if has_mask else [])]
        self.local = threading.local()

    def read(self, group):
        """float32 [N_CHANNELS, 20000]: features, targets, is_scored (-1 if the file has none)."""
        if not hasattr(self.local, "parquet"):
            # One handle per thread, all sharing the parsed footer: for train.parquet the
            # footer alone takes ~0.9 GB of RAM.
            self.local.parquet = pq.ParquetFile(self.path, metadata=self.metadata)
        table = self.local.parquet.read_row_group(int(group), columns=self.columns, use_threads=False)
        out = np.full((N_CHANNELS, table.num_rows), -1.0, dtype=np.float32)
        for j in range(len(self.columns)):          # read_row_group keeps the requested order
            out[j] = table.column(j).to_numpy()
        return out


class TeacherSource:
    """A validation source whose targets are replaced by a teacher's predictions; features and mask are the file's."""

    def __init__(self, source, predictions):
        self.source, self.predictions = source, predictions      # predictions: [sequences, 2, 20000]

    def read(self, group):
        out = self.source.read(group)
        out[N_FEATURES:MASK] = self.predictions[int(group)]
        return out


def sequence_stream(items, workers):
    """Yield source.read(group) for each (source, group) in `items`, in order.

    `workers` threads decode a few sequences ahead of the consumer.
    """
    pool = ThreadPoolExecutor(max_workers=workers)
    pending = deque()
    try:
        for source, group in items:
            pending.append(pool.submit(source.read, group))
            if len(pending) > 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def shuffled_forever(items, rng):
    while True:
        for index in rng.permutation(len(items)):
            yield items[index]


def sampled_forever(items, weights, rng):
    """Like shuffled_forever, but every pass draws len(items) items with probability ~ weights."""
    probability = np.asarray(weights, dtype=np.float64) / np.sum(weights)
    while True:
        for index in rng.choice(len(items), size=len(items), p=probability):
            yield items[index]


def subset(groups, limit):
    """All of `groups`, or `limit` of them spread evenly."""
    if not limit or limit >= len(groups):
        return groups
    return groups[np.unique(np.linspace(0, len(groups) - 1, limit).astype(np.int64))]


def split_validation(n_sequences, folds, fold):
    """Row groups of valid.parquet to train on and to hold out for scoring."""
    groups = np.arange(n_sequences)
    held = groups % folds == max(fold, 0)
    return (groups if fold < 0 else groups[~held]), groups[held]


class ChunkBatcher:
    """Batches for stateful truncated BPTT.

    Each of the `batch` slots holds one sequence and hands out its next `chunk` rows per
    step. A slot that reaches the end loads the next sequence and reports `fresh` so the
    caller zeroes that slot's hidden state. Slots start at different (chunk-aligned)
    offsets so that every batch mixes early and late parts of sequences; only the very
    first sequence of each slot is therefore entered mid-way with a zero state.
    """

    def __init__(self, stream, batch, chunk, rng):
        self.stream, self.chunk = stream, chunk
        self.sequences = [next(stream) for _ in range(batch)]
        self.position = rng.integers(0, SEQUENCE_LENGTH // chunk, size=batch) * chunk
        self.offsets = np.arange(chunk)

    def next(self):
        for slot in np.flatnonzero(self.position >= SEQUENCE_LENGTH):
            self.sequences[slot] = next(self.stream)
            self.position[slot] = 0
        fresh = self.position == 0
        data = np.stack([seq[:, p:p + self.chunk] for seq, p in zip(self.sequences, self.position)])
        need = (self.position[:, None] + self.offsets) >= WARMUP     # need_prediction rows
        self.position += self.chunk
        return data, need, fresh                                     # data: [batch, channels, chunk]


def feature_statistics(items, workers):
    """Per-feature mean and standard deviation over the given sequences."""
    total = np.zeros(N_FEATURES)
    total_sq = np.zeros(N_FEATURES)
    rows = 0
    for seq in sequence_stream(items, workers):
        seq = seq[:N_FEATURES].astype(np.float64)
        total += seq.sum(axis=1)
        total_sq += (seq * seq).sum(axis=1)
        rows += seq.shape[1]
    mean = total / rows
    std = np.sqrt(np.maximum(total_sq / rows - mean * mean, 0.0))
    return mean.astype(np.float32), np.maximum(std, 1e-3).astype(np.float32)


# --------------------------------------------------------------------------------------
# Regime focus: draw training sequences by how validation-like their features are
# --------------------------------------------------------------------------------------

def sequence_summary(sequence):
    """The regime of one sequence: mean, spread and mean row-to-row change of every feature."""
    x = sequence[:N_FEATURES, WARMUP:]
    return np.concatenate([x.mean(axis=1), x.std(axis=1), np.abs(np.diff(x, axis=1)).mean(axis=1)])


def regime_summaries(source, workers, log):
    """sequence_summary of every sequence of `source`, [sequences, 3 * 112]; computed once and cached."""
    cache = ROOT / "runs" / f"regime_{Path(source.path).stem}.npy"
    if cache.exists():
        cached = np.load(cache)
        if len(cached) == source.n_sequences:
            return cached
    log(f"summarising the {source.n_sequences} sequences of {Path(source.path).name} (once; cached in {cache})")
    items = [(source, group) for group in range(source.n_sequences)]
    summaries = np.stack([sequence_summary(seq) for seq in sequence_stream(items, workers)]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, summaries)
    return summaries


def regime_log_ratio(train_summaries, valid_summaries, decay=1e-3):
    """log p_valid(x) / p_train(x) for every training sequence, from feature summaries alone.

    A logistic regression "is this a validation sequence?" on the standardised summaries;
    its logit minus the log of the class sizes is the log density ratio. Also returns the
    classifier's AUC on the sequences it was fitted on.
    """
    x = np.concatenate([train_summaries, valid_summaries]).astype(np.float64)
    x = torch.from_numpy((x - x.mean(axis=0)) / (x.std(axis=0) + 1e-9))
    label = torch.cat([torch.zeros(len(train_summaries)), torch.ones(len(valid_summaries))]).double()
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    bias = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weight, bias], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(x @ weight + bias, label) + decay * weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        logit = (x @ weight + bias).numpy()
    auc = area_under_curve(logit, label.numpy() > 0.5)
    return logit[:len(train_summaries)] - math.log(len(valid_summaries) / len(train_summaries)), auc


def regime_weights(log_ratio, strength, limit):
    """Sampling weights exp(strength * log ratio), kept within `limit` times the median, mean 1."""
    weights = np.exp(np.clip(strength * (log_ratio - np.median(log_ratio)), -math.log(limit), math.log(limit)))
    return weights / weights.mean()


# --------------------------------------------------------------------------------------
# Step classes: every target of a sequence is a whole multiple of one of four steps
# --------------------------------------------------------------------------------------

TARGET_STEPS = (0.1254, 0.2413, 0.4685, 0.6569)


def sequence_step_class(sequence):
    """Index into TARGET_STEPS of the step this sequence's targets are multiples of (-1 if none fits)."""
    values = np.abs(sequence[N_FEATURES:MASK, WARMUP:]).astype(np.float64).ravel()
    values = values[values > 1e-6][::7]
    if not len(values):
        return -1
    error = [np.abs(values / step - np.round(values / step)).mean() for step in TARGET_STEPS]
    best = int(np.argmin(error))
    return best if error[best] < 0.02 else -1


def step_classes(train_source, valid_source, workers, log):
    """Step class of every training sequence (from its targets) and validation sequence (from its features).

    Validation classes come from a ridge classifier on the feature summaries that is fitted
    on training sequences (99.6% correct in cross-validation), so no validation target is used.
    """
    cache = ROOT / "runs" / f"steps_{Path(train_source.path).stem}.npy"
    if cache.exists() and len(np.load(cache)) == train_source.n_sequences:
        train_class = np.load(cache)
    else:
        log(f"finding the target step of the {train_source.n_sequences} training sequences (once; cached in {cache})")
        items = [(train_source, group) for group in range(train_source.n_sequences)]
        train_class = np.array([sequence_step_class(seq) for seq in sequence_stream(items, workers)])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, train_class)
    summaries = regime_summaries(train_source, workers, log).astype(np.float64)
    mean, std = summaries.mean(axis=0), summaries.std(axis=0) + 1e-9
    z = ((summaries - mean) / std)[train_class >= 0]
    onehot = np.eye(len(TARGET_STEPS))[train_class[train_class >= 0]]
    prior = onehot.mean(axis=0)
    weights = np.linalg.solve(z.T @ z + 10.0 * np.eye(z.shape[1]), z.T @ (onehot - prior))
    valid_z = (regime_summaries(valid_source, workers, log).astype(np.float64) - mean) / std
    return train_class, (valid_z @ weights + prior).argmax(axis=1)


# --------------------------------------------------------------------------------------
# Model, loss, metric
# --------------------------------------------------------------------------------------

class GRUModel(nn.Module):
    """Standardised features -> stacked GRU -> linear head with outputs [t0, t1, is_scored logit].

    Two optional additions, both causal and both cheap at inference:

      * conv: a stack of causal convolutions over the last few rows (kernel k, dilations 1, k,
        k^2, ...; ReLU after each). Its output is fed to the GRU next to the features, so
        the GRU gets ready-made short-term patterns (changes, order flow) with every row.
      * attention: every `attention_stride` rows the top GRU state is stored in a memory of
        the last `attention` such states. Each row's top state queries that memory
        (multi-head dot-product attention with learned age embeddings) and the head reads
        the result next to the state itself.

    The state carried between calls is a tuple, batch first: GRU hidden states, the input
    rows the convolutions still need, the attention memory, and which memory slots are filled.
    """

    def __init__(self, hidden, layers, dropout=0.0, feature_clip=8.0, weight_drop=0.0, feature_drop=0.0,
                 conv=0, conv_kernel=4, conv_layers=2, attention=0, attention_stride=25, attention_dim=64,
                 attention_heads=4):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "dropout": dropout, "feature_clip": feature_clip,
                       "weight_drop": weight_drop, "feature_drop": feature_drop, "conv": conv,
                       "conv_kernel": conv_kernel, "conv_layers": conv_layers, "attention": attention,
                       "attention_stride": attention_stride, "attention_dim": attention_dim,
                       "attention_heads": attention_heads}
        self.feature_clip, self.weight_drop, self.feature_drop = feature_clip, weight_drop, feature_drop
        self.register_buffer("mean", torch.zeros(N_FEATURES))
        self.register_buffer("std", torch.ones(N_FEATURES))

        self.conv, self.receptive = None, 0            # receptive: earlier rows the convolutions read
        if conv:
            blocks, width = [], N_FEATURES
            for i in range(conv_layers):
                blocks += [nn.Conv1d(width, conv, conv_kernel, dilation=conv_kernel ** i), nn.ReLU()]
                width = conv
            self.conv = nn.Sequential(*blocks)
            self.receptive = (conv_kernel - 1) * sum(conv_kernel ** i for i in range(conv_layers))

        self.gru = nn.GRU(N_FEATURES + conv, hidden, num_layers=layers, batch_first=True,
                          dropout=dropout if layers > 1 else 0.0)

        self.slots, self.stride, self.heads = attention, attention_stride, attention_heads
        if attention:
            self.query = nn.Linear(hidden, attention_dim)
            self.key = nn.Linear(hidden, attention_dim)
            self.value = nn.Linear(hidden, attention_dim)
            # One embedding per memory slot, i.e. per age: slot 0 is the oldest state, the last the newest.
            self.key_position = nn.Parameter(0.1 * torch.randn(attention_heads, attention_dim // attention_heads, attention))
            self.value_position = nn.Parameter(torch.zeros(attention_heads, attention_dim // attention_heads, attention))

        self.head = nn.Linear(hidden + (attention_dim if attention else 0), N_TARGETS + 1)
        with torch.no_grad():
            self.head.bias[N_TARGETS:] = SCORED_PRIOR_LOGIT

    def describe(self):
        text = f"GRU {self.gru.num_layers} x {self.gru.hidden_size}"
        if self.conv is not None:
            c = self.config
            text += f" after {c['conv_layers']} causal convolutions ({c['conv']} channels, {self.receptive + 1} rows)"
        if self.slots:
            text += f" with attention over {self.slots} past states, {self.stride} rows apart"
        return text

    def initial_state(self, batch, device=None):
        """The state at the start of a sequence, for `batch` sequences: all zeros."""
        layers, hidden = self.gru.num_layers, self.gru.hidden_size
        return (torch.zeros(batch, layers, hidden, device=device),
                torch.zeros(batch, self.receptive, N_FEATURES, device=device),
                torch.zeros(batch, self.slots, hidden, device=device),
                torch.zeros(batch, self.slots, device=device))

    def attend(self, out, memory, filled):
        """Append to every top state `out` [batch, steps, hidden] what it reads from the memory."""
        batch, steps, _ = out.shape
        slots, stride, heads = self.slots, self.stride, self.heads
        if steps % stride:
            raise ValueError(f"{steps} rows per call is not a multiple of the attention stride {stride}")
        blocks = steps // stride
        # The memory during this call: what was stored before it, then the state at the end of
        # each block of `stride` rows. Block i reads entries i ... i + slots - 1, oldest first.
        bank = torch.cat([memory, out[:, stride - 1::stride]], dim=1)          # [batch, slots + blocks, hidden]
        known = torch.cat([filled, filled.new_ones(batch, blocks)], dim=1)

        def windows(entries):                                                  # [batch, blocks, ..., slots]
            return entries.unfold(1, slots, 1)[:, :blocks]

        keys = windows(self.key(bank)).reshape(batch, blocks, heads, -1, slots) + self.key_position
        values = windows(self.value(bank)).reshape(batch, blocks, heads, -1, slots) + self.value_position
        query = self.query(out).reshape(batch, blocks, stride, heads, -1)
        scores = torch.einsum("bishd,bihdk->bishk", query, keys) / math.sqrt(query.shape[-1])
        scores = scores.masked_fill(windows(known)[:, :, None, None] < 0.5, float("-inf"))
        # One more slot that is always there and holds nothing: lets a row read nothing at all.
        scores = torch.cat([scores, scores.new_zeros(*scores.shape[:-1], 1)], dim=-1)
        weights = scores.softmax(dim=-1)[..., :slots]
        context = torch.einsum("bishk,bihdk->bishd", weights, values).reshape(batch, steps, -1)
        return torch.cat([out, context], dim=-1), bank[:, blocks:], known[:, blocks:]

    def forward(self, features, state=None):
        if state is None:
            state = self.initial_state(features.shape[0], features.device)
        hidden, window, memory, filled = state
        # The price-like features have tiny spreads around large offsets (std 0.03-0.3) and
        # rare outliers tens of sigmas away, hence standardise and clamp.
        x = ((features - self.mean) / self.std).clamp(-self.feature_clip, self.feature_clip)
        if self.conv is not None:
            x = torch.cat([window, x], dim=1)          # the rows just before this chunk, then the chunk
            window = x[:, x.shape[1] - self.receptive:]
        if self.training and self.feature_drop > 0:
            # Hide whole features from a sequence for the whole chunk, so no single input can be leaned on.
            keep = torch.rand(x.shape[0], 1, x.shape[2], device=x.device) >= self.feature_drop
            x = x * keep / (1.0 - self.feature_drop)
        if self.conv is not None:
            local = self.conv(x.transpose(1, 2)).transpose(1, 2)               # [batch, steps, conv]
            x = torch.cat([x[:, self.receptive:], local], dim=2)
        hidden = hidden.transpose(0, 1).contiguous()                           # nn.GRU wants layers first
        if self.training and self.weight_drop > 0:
            # Weight drop: zero a random share of the hidden-to-hidden weights for this chunk
            # (one mask for all its time steps), which is what stops a GRU memorising sequences.
            weights = list(self.gru._flat_weights)
            for layer in range(self.gru.num_layers):
                weights[4 * layer + 1] = F.dropout(weights[4 * layer + 1], self.weight_drop, True)
            out, hidden = torch._VF.gru(x, hidden, weights, True, self.gru.num_layers, self.gru.dropout,
                                        True, False, True)
        else:
            out, hidden = self.gru(x, hidden)
        if self.slots:
            out, memory, filled = self.attend(out, memory, filled)
        return self.head(out), (hidden.transpose(0, 1), window, memory, filled)


def load_weights(model, state):
    """Load a checkpoint. Checkpoints from before the is_scored output get that output freshly initialised."""
    state = dict(state)
    if state["head.weight"].shape[0] == N_TARGETS:
        state["head.weight"] = torch.cat([state["head.weight"], torch.zeros(1, state["head.weight"].shape[1])])
        state["head.bias"] = torch.cat([state["head.bias"], torch.full((1,), SCORED_PRIOR_LOGIT)])
    model.load_state_dict(state)


def training_loss(output, targets, mask, need, unscored_weight, valid_targets=False):
    """The pieces of the loss for one batch.

    Target part: squared error on clipped targets, each row weighted by |target|, exactly
    like the metric, times a focus factor in [unscored_weight, 1] that says how scored the
    row is: the network's own (detached) is_scored prediction. For a model with a linear
    head, minimising |target|-weighted squared error is the same as maximising Weighted
    Pearson, and it keeps predictions on the target scale (the metric clips predictions to
    [-2, 2]). Rows whose mask is known (validation sequences) are left out unless
    `valid_targets` is set, in which case their true mask is the focus factor.

    Mask part: cross-entropy of the is_scored output on rows whose mask is known.

    Returns (weighted squared error per target, weight sum per target, mask loss, y, weight).
    """
    pred, logit = output[..., :N_TARGETS], output[..., N_TARGETS]
    known = mask >= 0
    scored = torch.where(known, mask, torch.sigmoid(logit.detach()))
    focus = (unscored_weight + (1.0 - unscored_weight) * scored) * need
    if not valid_targets:
        focus = focus * ~known
    y = targets.clamp(-METRIC_CLIP, METRIC_CLIP)
    weight = y.abs() * focus.unsqueeze(-1)
    error = (weight * (pred - y) ** 2).sum(dim=(0, 1))
    known = known & need
    mask_loss = F.binary_cross_entropy_with_logits(logit[known], mask[known]) if known.any() else logit.new_zeros(())
    return error, weight.sum(dim=(0, 1)), mask_loss, y, weight


def weighted_moments(y, p, w):
    """Sums needed for Weighted Pearson, per target: [6, targets]."""
    return torch.stack([w.sum((0, 1)), (w * y).sum((0, 1)), (w * p).sum((0, 1)),
                        (w * y * y).sum((0, 1)), (w * p * p).sum((0, 1)), (w * y * p).sum((0, 1))])


def pearson_from_moments(moments):
    """Weighted Pearson per target from the sums of `weighted_moments` (0 if degenerate, as in utils.py)."""
    w, sy, sp, syy, spp, syp = moments
    w = w.clamp_min(1e-12)
    mean_y, mean_p = sy / w, sp / w
    cov = syp / w - mean_y * mean_p
    var_y = (syy / w - mean_y * mean_y).clamp_min(0.0)
    var_p = (spp / w - mean_p * mean_p).clamp_min(0.0)
    denom = (var_y * var_p).sqrt()
    return torch.where(denom > 1e-16, cov / denom.clamp_min(1e-16), torch.zeros_like(cov))


def area_under_curve(score, label):
    """ROC AUC of `score` for the boolean `label` (rank formula)."""
    positives = int(label.sum())
    negatives = len(label) - positives
    if not positives or not negatives:
        return float("nan")
    ranks = np.empty(len(score), dtype=np.float64)
    ranks[np.argsort(score, kind="stable")] = np.arange(1, len(score) + 1)
    return float((ranks[label].sum() - positives * (positives + 1) / 2) / (positives * negatives))


@torch.no_grad()
def evaluate(model, source, groups, device, args):
    """Global Weighted Pearson (METRIC.md) on the given validation sequences, run statefully.

    Returns the official score on `need_prediction AND is_scored` rows ("scored"), the same
    metric over every need_prediction row ("all") and the AUC of the is_scored output.
    """
    stream = sequence_stream(((source, group) for group in groups), args.workers)
    need_all = torch.arange(SEQUENCE_LENGTH, device=device) >= WARMUP
    moments = torch.zeros(2, 6, N_TARGETS, dtype=torch.float64)
    logits, labels = [], []
    was_training = model.training
    model.eval()
    while True:
        batch = list(islice(stream, args.valid_batch))
        if not batch:
            break
        data = torch.from_numpy(np.stack(batch))                     # [batch, channels, 20000]
        state = None
        for start in range(0, SEQUENCE_LENGTH, EVAL_CHUNK):
            part = data[:, :, start:start + EVAL_CHUNK].to(device)
            out, state = model(part[:, :N_FEATURES].transpose(1, 2).contiguous(), state)
            p = out[..., :N_TARGETS].double().clamp(-METRIC_CLIP, METRIC_CLIP)
            y = part[:, N_FEATURES:MASK].transpose(1, 2).double().clamp(-METRIC_CLIP, METRIC_CLIP)
            need = need_all[start:start + EVAL_CHUNK].expand(len(batch), -1)
            scored = (part[:, MASK] > 0.5) & need
            for k, rows in enumerate((scored, need)):
                moments[k] += weighted_moments(y, p, y.abs() * rows.unsqueeze(-1)).cpu()
            keep = need[0].nonzero().squeeze(1)[::8]                 # every 8th row is plenty for an AUC
            logits.append(out[..., N_TARGETS][:, keep].float().cpu().flatten())
            labels.append(scored[:, keep].cpu().flatten())
    model.train(was_training)
    result = {"mask_auc": area_under_curve(torch.cat(logits).numpy(), torch.cat(labels).numpy())}
    for k, name in enumerate(("scored", "all")):
        corr = pearson_from_moments(moments[k])
        result[name] = {"t0": corr[0].item(), "t1": corr[1].item(), "wp": corr.mean().item()}
    return result


# --------------------------------------------------------------------------------------
# Export: numpy inference
# --------------------------------------------------------------------------------------

SOLUTION_PY = r'''"""Stateful inference for the networks trained by train.py (weights*.npz), one row at a time.

Two implementations of the same arithmetic:
  * Engine: engine.c, compiled when the model is created with the C compiler found on this
    machine. Used if it compiles, loads and reproduces the numpy result on rows.npy.
  * Network: plain numpy. The reference, and the fallback when there is no compiled engine.
    If that fallback is too slow for an average of several networks, the last ones are left out.
Set SOLUTION_ENGINE=numpy to force the numpy path (with every network).
"""
from pathlib import Path
import os
import sys
import time

# One BLAS thread: the scorer has a single vCPU and the matrices are small.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np


class Network:
    """One model, advanced one row at a time: [causal convolutions ->] stacked GRU [-> attention].

    Every matrix carries its bias as a last column that multiplies a constant 1 appended to
    the vector it is applied to, and the feature standardisation is folded into whatever
    reads the features.

    GRU: per layer, W = [W_ih | b_ih] and R = [W_hh | b_hh] in PyTorch gate order (r, z, n),
    with the r/z rows pre-halved so that sigmoid(a) = 0.5 * tanh(a / 2) + 0.5 needs a single tanh.

    Convolutions (present if the file has C0, C1, ...): stage i keeps the rows of its input
    that its taps still need, oldest first, as one flat vector; C{i} is the convolution
    written as a matrix on that vector, with zero columns for the rows between taps. The
    last stage writes next to the features in the GRU's input vector.

    Attention (present if the file has Q): every `stride` rows the top GRU state is stored,
    as a key and a value, in a memory of `slots` entries. Each row turns its top state into
    a query, takes a softmax per head over the memory plus one empty entry, and the head
    reads the weighted values next to the top state. M and Vt hold the keys and the values
    of all heads, each head in its own block, so one product serves all heads.
    """

    def __init__(self, path):
        with np.load(path) as file:
            w = {name: file[name] for name in file.files}
        self.lo, self.hi = w["lo"], w["hi"]                        # feature clamp, in raw units
        self.head = np.ascontiguousarray(w["head"])
        n = len(self.lo)

        convolutions = []
        while f"C{len(convolutions)}" in w:
            convolutions.append(np.asfortranarray(w[f"C{len(convolutions)}"]))
        local = convolutions[-1].shape[0] if convolutions else 0
        self.x = np.ones(n + local + 1, dtype=np.float32)          # GRU input: features, convolutions, constant 1
        self.features = self.x[:n]
        histories = [np.ones(C.shape[1], dtype=np.float32) for C in convolutions]
        self.stages, self.shifts, width, kept_rows = [], [], n, 0
        for i, C in enumerate(convolutions):
            history = histories[i]
            kept_rows += (len(history) - 1) // width
            # Dropping the oldest row moves the rest down by `width`; the newest row is the last before the 1.
            self.shifts.append((history[:-1 - width], history[width:-1]))
            out = histories[i + 1][-1 - C.shape[0]:-1] if i + 1 < len(convolutions) else self.x[n:n + local]
            self.stages.append((C, history, out))
            width = C.shape[0]
        self.newest = histories[0][-1 - n:-1] if convolutions else None

        self.layers, self.states = [], []
        attention = "Q" in w
        below, i = self.x, 0
        while f"W{i}" in w:
            W, R = np.asfortranarray(w[f"W{i}"]), np.asfortranarray(w[f"R{i}"])
            H = R.shape[1] - 1
            last = f"W{i + 1}" not in w
            # hidden state + constant 1 (+ what the attention read, for the top layer)
            buffer = np.zeros(H + 1 + (w["Q"].shape[0] if last and attention else 0), dtype=np.float32)
            buffer[H] = 1.0
            h_aug, h = buffer[:H + 1], buffer[:H]
            gi = np.empty(3 * H, dtype=np.float32)
            gh = np.empty(3 * H, dtype=np.float32)
            self.layers.append((W, R, below, h_aug, h, gi, gh, gi[:2 * H], gh[:2 * H],
                                gi[:H], gi[H:2 * H], gi[2 * H:], gh[2 * H:], np.empty(H, dtype=np.float32)))
            self.states.append(h)
            below, i = h_aug, i + 1
        self.top, self.top_state = buffer, h_aug

        self.slots = 0
        if attention:
            self.slots, self.stride, self.heads = (int(v) for v in w["attention"])
            self.Q, self.K, self.V = (np.asfortranarray(w[name]) for name in "QKV")
            self.key_position, self.value_position = w["key_position"], w["value_position"]   # [heads, slots, width]
            D = self.Q.shape[0]
            rows = self.heads * (self.slots + 1)
            self.M = np.zeros((rows, D + 1), dtype=np.float32, order="F")      # scores = M [query, 1]
            self.Vt = np.zeros((D, rows), dtype=np.float32, order="F")         # read = Vt weights
            self.q = np.ones(D + 1, dtype=np.float32)
            self.query = self.q[:D]
            self.scores = np.empty(rows, dtype=np.float32)
            self.scores2 = self.scores.reshape(self.heads, self.slots + 1)
            self.peak = np.empty(self.heads, dtype=np.float32)
            self.total = np.empty(self.heads, dtype=np.float32)
            self.peak2, self.total2 = self.peak[:, None], self.total[:, None]
            self.ones = np.ones(self.slots + 1, dtype=np.float32)
            self.read = self.top[H + 1:]
            self.read2 = self.read.reshape(self.heads, D // self.heads)
            self.keys = np.zeros((self.slots, D), dtype=np.float32)
            self.values = np.zeros((self.slots, D), dtype=np.float32)

        self.initial = []
        self.reset()
        if convolutions:
            # Before the first row every earlier row counts as the feature mean (a standardised
            # zero). Feed the mean until every stage holds nothing else and keep that as the start.
            mean = w["mean"]
            for _ in range(kept_rows):
                self.step(mean)
            self.initial = [history.copy() for history in histories]
            self.reset()

    def reset(self):
        for h in self.states:
            h.fill(0.0)
        for (_, history, _), start in zip(self.stages, self.initial):
            history[:] = start
        if self.slots:
            self.row = self.filled = 0
            self.M.fill(0.0)
            self.M[:, -1] = -1e30                                   # an empty memory entry is never read ...
            self.M[self.slots::self.slots + 1, -1] = 0.0            # ... the extra entry of each head always can be
            self.Vt.fill(0.0)
            self.read.fill(0.0)

    def store(self):
        """Put the top state into the memory as its newest entry; the oldest entry drops out."""
        slots, D = self.slots, self.keys.shape[1]
        d = D // self.heads
        self.keys[:-1] = self.keys[1:]
        self.values[:-1] = self.values[1:]
        np.dot(self.K, self.top_state, out=self.keys[-1])
        np.dot(self.V, self.top_state, out=self.values[-1])
        self.filled = min(self.filled + 1, slots)
        for head in range(self.heads):
            first, columns = head * (slots + 1), slice(head * d, (head + 1) * d)
            self.M[first:first + slots, columns] = self.keys[:, columns] + self.key_position[head]
            self.M[first + slots - self.filled:first + slots, -1] = 0.0
            self.Vt[columns, first:first + slots] = (self.values[:, columns] + self.value_position[head]).T

    def step(self, features):
        """Advance the state by one row and return float32 [t0, t1]."""
        dot, tanh, add, subtract = np.dot, np.tanh, np.add, np.subtract
        if self.stages:
            for older, newer in self.shifts:
                older[:] = newer
            np.clip(features, self.lo, self.hi, out=self.newest)
            self.features[:] = self.newest
            for C, history, out in self.stages:
                dot(C, history, out=out)
                np.maximum(out, 0.0, out=out)
        else:
            np.clip(features, self.lo, self.hi, out=self.features)
        for W, R, below, h_aug, h, gi, gh, gi_rz, gh_rz, r, z, gi_n, gh_n, tmp in self.layers:
            dot(W, below, out=gi)                  # W_ih x + b_ih
            dot(R, h_aug, out=gh)                  # W_hh h + b_hh
            add(gi_rz, gh_rz, out=gi_rz)
            tanh(gi_rz, out=gi_rz)
            gi_rz *= 0.5
            gi_rz += 0.5                           # r and z gates
            gh_n *= r
            gh_n += gi_n
            tanh(gh_n, out=gh_n)                   # n = tanh(W_in x + b_in + r * (W_hn h + b_hn))
            subtract(h, gh_n, out=tmp)
            tmp *= z
            add(gh_n, tmp, out=h)                  # h = n + z * (h - n), in place
        if self.slots:
            dot(self.Q, self.top_state, out=self.query)
            dot(self.M, self.q, out=self.scores)
            np.maximum.reduce(self.scores2, axis=1, out=self.peak)
            self.scores2 -= self.peak2
            np.exp(self.scores2, out=self.scores2)
            dot(self.scores2, self.ones, out=self.total)
            dot(self.Vt, self.scores, out=self.read)
            self.read2 /= self.total2
            output = dot(self.head, self.top)
            self.row += 1
            if self.row % self.stride == 0:        # stored after this row's output: a row never reads itself
                self.store()
            return output
        return dot(self.head, self.top)


def pack(path):
    """One weights*.npz as (int32 sizes, float32 values) in the order engine_add of engine.c reads them."""
    with np.load(path) as file:
        w = {name: file[name] for name in file.files}
    n = len(w["lo"])
    stages, layers = [], []
    while f"C{len(stages)}" in w:
        stages.append(w[f"C{len(stages)}"].astype(np.float64))
    while f"W{len(layers)}" in w:
        layers.append((w[f"W{len(layers)}"].astype(np.float64), w[f"R{len(layers)}"].astype(np.float64)))
    slots, stride, heads = (int(v) for v in w["attention"]) if "Q" in w else (0, 0, 0)
    sizes = [n, len(stages), len(layers), slots, stride, heads, w["Q"].shape[0] if slots else 0]
    # The engine maps the clamped features from [lo, hi] to [-1, 1]. The weights in the file act
    # on raw features (large offsets, tiny spreads); rewritten for the scaled features they
    # lose the cancellation between large terms.
    lo, hi = w["lo"].astype(np.float64), w["hi"].astype(np.float64)
    center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-30)
    values = [w["lo"], w["hi"], center, 1.0 / half]
    width = n
    for C in stages:
        out = C.shape[0]
        taps, bias = C[:, :-1].reshape(out, -1, width), C[:, -1]       # taps: [out, rows, width], oldest row first
        rows = taps.shape[1]
        used = [r for r in range(rows) if np.any(taps[:, r])]         # the rows between taps are all zero
        if width == n:
            bias = bias + taps.sum(axis=1) @ center
            taps = taps * half
        sizes += [out, width, len(used), rows, *[rows - 1 - r for r in used]]
        values += [taps[:, r].T for r in used] + [bias]
        width = out
    for i, (W, R) in enumerate(layers):
        weights, bias = W[:, :-1].copy(), W[:, -1]
        if i == 0:
            bias = bias + weights[:, :n] @ center
            weights[:, :n] *= half
        sizes += [weights.shape[1], R.shape[1] - 1]
        values += [weights.T, bias, R[:, :-1].T, R[:, -1]]             # matrices column by column
    if slots:
        values += [w["Q"].T, w["K"].T, w["V"].T, w["key_position"], w["value_position"]]
    values.append(w["head"])
    flat = np.concatenate([np.ascontiguousarray(a, dtype=np.float32).ravel() for a in values])
    return np.asarray(sizes, dtype=np.int32), flat


class Engine:
    """The networks of the given weight files inside engine.c, compiled here and now."""

    # Tried in order until one compiles. HALF_PRECISION takes effect only on CPUs with F16C, FMA and AVX2.
    FLAGS = (["-O3", "-march=native", "-fno-math-errno", "-fno-trapping-math", "-DHALF_PRECISION"],
             ["-O3", "-fno-math-errno", "-fno-trapping-math"],
             ["-O2"])

    def __init__(self, source, paths):
        import ctypes
        import shutil
        import subprocess
        import tempfile

        compiler = next((name for name in ("gcc", "cc", "clang") if shutil.which(name)), None)
        if compiler is None:
            raise RuntimeError("no C compiler found")
        # The compiler's own folder first on PATH: on Windows its helper programs need the DLLs next to it.
        search = {**os.environ, "PATH": os.path.dirname(shutil.which(compiler)) + os.pathsep + os.environ.get("PATH", "")}
        probe = "import ctypes, sys; sys.exit(ctypes.CDLL(sys.argv[1]).engine_selftest())"
        lib, problem = None, "nowhere to build"
        # Build in the temporary folder, or else next to this file, in the working folder or in the cache folder.
        for place in (None, str(Path(source).parent), os.getcwd(), os.environ.get("XDG_CACHE_HOME")):
            try:
                library = Path(tempfile.mkdtemp(prefix="engine_", dir=place)) / ("engine.dll" if os.name == "nt" else "engine.so")
            except OSError as error:
                problem = str(error)
                continue
            for flags in self.FLAGS:
                run = subprocess.run([compiler, *flags, "-shared", "-fPIC", "-o", str(library), str(source), "-lm"],
                                     capture_output=True, text=True, timeout=600, env=search)
                if run.returncode:
                    problem = f"compiler exit code {run.returncode}: {run.stderr[-300:]}"
                    continue
                # The self-test runs in another process: if this build cannot run here, only that process dies.
                test = subprocess.run([sys.executable, "-c", probe, str(library)], capture_output=True, timeout=600)
                if test.returncode:
                    problem = f"self-test exit code {test.returncode}"
                    continue
                lib = ctypes.CDLL(str(library))
                break
            if lib is not None:
                break
        if lib is None:
            raise RuntimeError(f"engine.c could not be built ({problem})")
        lib.engine_create.restype = ctypes.c_void_p
        lib.engine_add.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.engine_reset.argtypes = [ctypes.c_void_p]
        lib.engine_reset.restype = None
        lib.engine_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.engine_step.restype = None
        self.lib, self.handle = lib, ctypes.c_void_p(lib.engine_create())
        for path in paths:
            sizes, values = pack(path)
            if lib.engine_add(self.handle, sizes.ctypes.data, values.ctypes.data):
                raise RuntimeError(f"engine.c could not load {path.name}")
        self.features = np.zeros(int(sizes[0]), dtype=np.float32)
        self.output = np.zeros(2, dtype=np.float32)
        self.arguments = (self.handle, ctypes.c_void_p(self.features.ctypes.data), ctypes.c_void_p(self.output.ctypes.data))
        self.advance = lib.engine_step
        self.description = f"{compiler} {' '.join(flags)}, {'half' if lib.engine_half() else 'full'} precision"

    def reset(self):
        self.lib.engine_reset(self.handle)

    def step(self, features):
        """Advance every network by one row; returns the mean [t0, t1] in a buffer that the next call overwrites."""
        self.features[:] = features
        self.advance(*self.arguments)
        return self.output


def compiled_engine(source, paths, networks, rows, tolerance=5e-3):
    """An Engine that reproduces the mean of the numpy `networks` on `rows`, or None."""
    try:
        engine = Engine(source, paths)
        for row in rows:
            expected = sum(network.step(row) for network in networks) / len(networks)
            if not np.abs(engine.step(row) - expected).max() < tolerance:      # also catches NaN
                raise RuntimeError("the compiled engine does not reproduce numpy")
        engine.reset()
        return engine
    except Exception as error:
        print(f"solution.py: no compiled engine ({error}); running in numpy", file=sys.stderr)
        return None


def affordable(networks, rows, budget=55.0):
    """The leading networks whose numpy time stays within `budget` microseconds per row.

    Only matters when an average of several networks has to run without the compiled
    engine: better to answer with fewer networks than to run out of time.
    """
    kept, spent = [], 0.0
    for network in networks:
        best = float("inf")
        for _ in range(3):
            started = time.perf_counter()
            for row in rows:
                network.step(row)
            best = min(best, time.perf_counter() - started)
        spent += best / len(rows) * 1e6
        if kept and spent > budget:
            print(f"solution.py: numpy is too slow for {len(networks)} networks; using {len(kept)}", file=sys.stderr)
            break
        kept.append(network)
    return kept


class PredictionModel:
    """Averages the networks stored next to this file (weights*.npz); state resets when seq_ix changes."""

    def __init__(self):
        folder = Path(__file__).resolve().parent
        paths = sorted(folder.glob("weights*.npz"))
        self.networks = [Network(path) for path in paths]
        if (folder / "rows.npy").exists():
            rows = np.load(folder / "rows.npy")            # real feature rows, for the self-check
        else:
            spread = (self.networks[0].hi - self.networks[0].lo) / 16
            rows = (self.networks[0].lo + 8 * spread + spread * np.random.default_rng(0).standard_normal((200, len(spread)))).astype(np.float32)
        self.engine = None
        if os.environ.get("SOLUTION_ENGINE", "") != "numpy":
            self.engine = compiled_engine(folder / "engine.c", paths, self.networks, rows)
            if self.engine is None and len(self.networks) > 1:
                self.networks = affordable(self.networks, rows)
        self.scale = np.float32(1.0 / len(self.networks))
        self.seq_ix = None

    def predict(self, data_point):
        if self.engine is not None:
            if data_point.seq_ix != self.seq_ix:
                self.seq_ix = data_point.seq_ix
                self.engine.reset()
            output = self.engine.step(data_point.state)
            return output.copy() if data_point.need_prediction else None
        if data_point.seq_ix != self.seq_ix:
            self.seq_ix = data_point.seq_ix
            for network in self.networks:
                network.reset()
        features = np.asarray(data_point.state, dtype=np.float32)
        total = self.networks[0].step(features)
        for network in self.networks[1:]:
            total += network.step(features)
        if not data_point.need_prediction:
            return None
        return total * self.scale if len(self.networks) > 1 else total     # float32 [t0, t1]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--validation", help="score a labeled validation parquet row by row")
    parser.add_argument("--benchmark", type=int, default=0, metavar="ROWS",
                        help="print microseconds per row on synthetic rows")
    args = parser.parse_args()

    if args.benchmark:
        class Row:
            __slots__ = ("seq_ix", "step_in_seq", "need_prediction", "state")

            def __init__(self, step, state):
                self.seq_ix, self.step_in_seq, self.need_prediction, self.state = 0, step, step >= 99, state

        states = np.random.default_rng(0).standard_normal((args.benchmark, 112)).astype(np.float32)
        rows = [Row(step, state) for step, state in enumerate(states)]
        model = PredictionModel()
        print("engine:", model.engine.description if model.engine else "numpy", file=sys.stderr)
        best = float("inf")
        for _ in range(5):
            model.seq_ix = None
            started = time.perf_counter()
            for row in rows:
                model.predict(row)
            best = min(best, time.perf_counter() - started)
        print(f"{best / len(rows) * 1e6:.2f}")

    if args.validation:
        here = Path(__file__).resolve()
        for folder in (Path.cwd(), *here.parents):        # utils.py lives in the starterpack root
            if (folder / "utils.py").exists():
                sys.path.insert(0, str(folder))
                break
        from utils import ScorerStepByStep
        print(ScorerStepByStep(args.validation).score(PredictionModel()))
'''


ENGINE_C = r'''/* Row-by-row inference for the models of train.py:
 *     [causal convolutions ->] stacked GRU [-> attention over past states] -> linear head.
 * solution.py compiles this file with the C compiler of the machine it runs on and falls
 * back to numpy if that fails. Several networks can be loaded; their outputs are averaged.
 *
 * Every matrix is stored column by column, so a matrix-vector product is a sum of scaled
 * columns: plain loops the compiler vectorises without needing -ffast-math.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif

/* -DHALF_PRECISION keeps the GRU matrices that read hidden states as 16-bit floats (needs
 * F16C, FMA and AVX2): half the memory to stream through per row, which wins when the weights
 * do not fit the cache. Hidden states lie in [-1, 1], so the rounding (relative 2.4e-4 per
 * weight) stays harmless; the matrix that reads the features is always kept in full precision. */
#if defined(HALF_PRECISION) && defined(__F16C__) && defined(__FMA__) && defined(__AVX2__)
#include <immintrin.h>
typedef uint16_t weight;
#define HALF 1
#else
typedef float weight;
#define HALF 0
#endif

#define MAX_NETS 16
#define MAX_STAGES 8
#define MAX_LAYERS 8
#define MAX_TAPS 16

typedef struct {
    int out, width, taps, rows, newest;
    int offset[MAX_TAPS];        /* how many rows before the newest each tap reads */
    float *weight[MAX_TAPS];     /* per tap [width][out] */
    float *bias;                 /* [out] */
    float *ring;                 /* [rows][width]: the last `rows` inputs, circular */
    float *start;                /* [width]: what every row before a sequence counts as */
    float *result;               /* [out] */
} Stage;

typedef struct {
    int inputs, hidden;
    float *W_features;           /* layer 0: [inputs][3 hidden] */
    weight *W, *R;               /* later layers: [inputs][3 hidden]; every layer: [hidden][3 hidden] */
    float *bias_w, *bias_r;      /* [3 hidden] each */
    float *h, *gi, *gh;
} Layer;

typedef struct {
    int n, n_stages, n_layers;
    int slots, stride, heads, dim, row, filled;
    float *lo, *hi, *center, *scale;
    Stage stage[MAX_STAGES];
    Layer layer[MAX_LAYERS];
    float *input;                /* GRU input: scaled features, then the last convolution's output */
    float *Q, *K, *V;            /* [hidden + 1][dim]; last column is the bias */
    float *key_position, *value_position;      /* [heads][slots][dim / heads] */
    float *raw_keys, *raw_values;              /* [slots][dim], oldest first */
    float *keys, *values;                      /* the same with the position embeddings added */
    float *query, *read, *score;
    float *head;                 /* [2][hidden + 1 + dim]: top state, bias, attention read */
} Net;

typedef struct {
    int count;
    Net *net[MAX_NETS];
} Engine;

static float *floats(size_t count) {
    size_t bytes = ((count * sizeof(float) + 63) / 64 + 1) * 64;
    void *p;
#ifdef _WIN32
    p = _aligned_malloc(bytes, 64);
#else
    if (posix_memalign(&p, 64, bytes)) p = NULL;
#endif
    if (p) memset(p, 0, bytes);
    return (float *)p;
}

static float *copy_floats(const float **data, size_t count) {
    float *p = floats(count);
    if (p) memcpy(p, *data, count * sizeof(float));
    *data += count;
    return p;
}

/* y += A x, with A[j * rows + i] the entry in row i, column j. Eight columns per pass. */
static void add_product(const float *restrict A, const float *restrict x, float *restrict y, int rows, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const float *restrict a0 = A + (size_t)j * rows;
        const float *restrict a1 = a0 + rows, *restrict a2 = a1 + rows, *restrict a3 = a2 + rows;
        const float *restrict a4 = a3 + rows, *restrict a5 = a4 + rows, *restrict a6 = a5 + rows;
        const float *restrict a7 = a6 + rows;
        const float x0 = x[j], x1 = x[j + 1], x2 = x[j + 2], x3 = x[j + 3];
        const float x4 = x[j + 4], x5 = x[j + 5], x6 = x[j + 6], x7 = x[j + 7];
        for (int i = 0; i < rows; i++)
            y[i] += (a0[i] * x0 + a1[i] * x1 + a2[i] * x2 + a3[i] * x3)
                  + (a4[i] * x4 + a5[i] * x5 + a6[i] * x6 + a7[i] * x7);
    }
    for (; j < cols; j++) {
        const float *restrict a = A + (size_t)j * rows;
        const float xj = x[j];
        for (int i = 0; i < rows; i++)
            y[i] += a[i] * xj;
    }
}

#if HALF
static weight *copy_weights(const float **data, size_t count) {
    weight *p = (weight *)floats(count);         /* more room than needed */
    if (p) for (size_t i = 0; i < count; i++) p[i] = _cvtss_sh((*data)[i], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    *data += count;
    return p;
}

#define WIDEN(a) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(a)))

/* add_product for a half-precision matrix. */
static void add_product_w(const weight *A, const float *x, float *y, int rows, int cols) {
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        const weight *a0 = A + (size_t)j * rows;
        const weight *a1 = a0 + rows, *a2 = a1 + rows, *a3 = a2 + rows;
        const weight *a4 = a3 + rows, *a5 = a4 + rows, *a6 = a5 + rows, *a7 = a6 + rows;
        const __m256 x0 = _mm256_set1_ps(x[j]), x1 = _mm256_set1_ps(x[j + 1]);
        const __m256 x2 = _mm256_set1_ps(x[j + 2]), x3 = _mm256_set1_ps(x[j + 3]);
        const __m256 x4 = _mm256_set1_ps(x[j + 4]), x5 = _mm256_set1_ps(x[j + 5]);
        const __m256 x6 = _mm256_set1_ps(x[j + 6]), x7 = _mm256_set1_ps(x[j + 7]);
        int i = 0;
        for (; i + 8 <= rows; i += 8) {
            __m256 s = _mm256_mul_ps(WIDEN(a0 + i), x0);
            __m256 t = _mm256_mul_ps(WIDEN(a4 + i), x4);
            s = _mm256_fmadd_ps(WIDEN(a1 + i), x1, s);
            t = _mm256_fmadd_ps(WIDEN(a5 + i), x5, t);
            s = _mm256_fmadd_ps(WIDEN(a2 + i), x2, s);
            t = _mm256_fmadd_ps(WIDEN(a6 + i), x6, t);
            s = _mm256_fmadd_ps(WIDEN(a3 + i), x3, s);
            t = _mm256_fmadd_ps(WIDEN(a7 + i), x7, t);
            _mm256_storeu_ps(y + i, _mm256_add_ps(_mm256_loadu_ps(y + i), _mm256_add_ps(s, t)));
        }
        for (; i < rows; i++)
            y[i] += (_cvtsh_ss(a0[i]) * x[j] + _cvtsh_ss(a1[i]) * x[j + 1] + _cvtsh_ss(a2[i]) * x[j + 2] + _cvtsh_ss(a3[i]) * x[j + 3])
                  + (_cvtsh_ss(a4[i]) * x[j + 4] + _cvtsh_ss(a5[i]) * x[j + 5] + _cvtsh_ss(a6[i]) * x[j + 6] + _cvtsh_ss(a7[i]) * x[j + 7]);
    }
    for (; j < cols; j++) {
        const weight *a = A + (size_t)j * rows;
        const __m256 xj = _mm256_set1_ps(x[j]);
        int i = 0;
        for (; i + 8 <= rows; i += 8)
            _mm256_storeu_ps(y + i, _mm256_fmadd_ps(WIDEN(a + i), xj, _mm256_loadu_ps(y + i)));
        for (; i < rows; i++)
            y[i] += _cvtsh_ss(a[i]) * x[j];
    }
}
#else
#define copy_weights copy_floats
#define add_product_w add_product
#endif

/* tanh as a ratio of two polynomials (the approximation used by Eigen); error below 4e-7. */
static inline float fast_tanh(float x) {
    x = x < -7.90531110763549805f ? -7.90531110763549805f : x;
    x = x > 7.90531110763549805f ? 7.90531110763549805f : x;
    const float x2 = x * x;
    float p = -2.76076847742355e-16f;
    p = p * x2 + 2.00018790482477e-13f;
    p = p * x2 + -8.60467152213735e-11f;
    p = p * x2 + 5.12229709037114e-08f;
    p = p * x2 + 1.48572235717979e-05f;
    p = p * x2 + 6.37261928875436e-04f;
    p = p * x2 + 4.89352455891786e-03f;
    float q = 1.19825839466702e-06f;
    q = q * x2 + 1.18534705686654e-04f;
    q = q * x2 + 2.26843463243900e-03f;
    q = q * x2 + 4.89352518554385e-03f;
    return p * x / q;
}

static void stage_output(const Stage *st, float *restrict out) {
    memcpy(out, st->bias, (size_t)st->out * sizeof(float));
    for (int t = 0; t < st->taps; t++) {
        int r = st->newest - st->offset[t];
        if (r < 0) r += st->rows;
        add_product(st->weight[t], st->ring + (size_t)r * st->width, out, st->out, st->width);
    }
    for (int i = 0; i < st->out; i++)
        out[i] = out[i] > 0.0f ? out[i] : 0.0f;
}

static void net_reset(Net *net) {
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        for (int r = 0; r < st->rows; r++)
            memcpy(st->ring + (size_t)r * st->width, st->start, (size_t)st->width * sizeof(float));
        st->newest = 0;
    }
    for (int l = 0; l < net->n_layers; l++)
        memset(net->layer[l].h, 0, (size_t)net->layer[l].hidden * sizeof(float));
    net->row = net->filled = 0;
}

static void attention_store(Net *net, const float *restrict h) {
    const int slots = net->slots, dim = net->dim, heads = net->heads, width = net->dim / net->heads;
    const int hidden = net->layer[net->n_layers - 1].hidden;
    const size_t kept = (size_t)(slots - 1) * dim * sizeof(float);
    float *restrict key = net->raw_keys + (size_t)(slots - 1) * dim;
    float *restrict value = net->raw_values + (size_t)(slots - 1) * dim;
    memmove(net->raw_keys, net->raw_keys + dim, kept);          /* the oldest entry drops out */
    memmove(net->raw_values, net->raw_values + dim, kept);
    memcpy(key, net->K + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->K, h, key, dim, hidden);
    memcpy(value, net->V + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->V, h, value, dim, hidden);
    if (net->filled < slots) net->filled++;
    for (int s = 0; s < slots; s++)
        for (int a = 0; a < heads; a++) {
            const float *kp = net->key_position + ((size_t)a * slots + s) * width;
            const float *vp = net->value_position + ((size_t)a * slots + s) * width;
            const size_t at = (size_t)s * dim + (size_t)a * width;
            for (int j = 0; j < width; j++) {
                net->keys[at + j] = net->raw_keys[at + j] + kp[j];
                net->values[at + j] = net->raw_values[at + j] + vp[j];
            }
        }
}

static void attention_read(Net *net, const float *restrict h) {
    const int slots = net->slots, dim = net->dim, heads = net->heads, width = net->dim / net->heads;
    const int hidden = net->layer[net->n_layers - 1].hidden;
    const int first = slots - net->filled;
    float *restrict query = net->query, *restrict read = net->read, *restrict score = net->score;
    memcpy(query, net->Q + (size_t)hidden * dim, (size_t)dim * sizeof(float));
    add_product(net->Q, h, query, dim, hidden);
    for (int a = 0; a < heads; a++) {
        const float *restrict q = query + a * width;
        float *restrict out = read + a * width;
        float peak = 0.0f;                           /* the always-present empty entry scores 0 */
        for (int s = first; s < slots; s++) {
            const float *restrict key = net->keys + (size_t)s * dim + a * width;
            float sum = 0.0f;
            for (int j = 0; j < width; j++) sum += q[j] * key[j];
            score[s] = sum;
            if (sum > peak) peak = sum;
        }
        float total = expf(-peak);
        for (int j = 0; j < width; j++) out[j] = 0.0f;
        for (int s = first; s < slots; s++) {
            const float *restrict value = net->values + (size_t)s * dim + a * width;
            const float weight_s = expf(score[s] - peak);
            total += weight_s;
            for (int j = 0; j < width; j++) out[j] += weight_s * value[j];
        }
        const float scale = 1.0f / total;
        for (int j = 0; j < width; j++) out[j] *= scale;
    }
}

static void net_step(Net *net, const float *restrict features, float *restrict out) {
    const int n = net->n;
    float *restrict x = net->input;
    for (int i = 0; i < n; i++) {                /* clamp, then map [lo, hi] to [-1, 1] */
        float v = features[i];
        v = v < net->lo[i] ? net->lo[i] : v;
        v = v > net->hi[i] ? net->hi[i] : v;
        x[i] = (v - net->center[i]) * net->scale[i];
    }

    const float *below = x;
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        if (++st->newest == st->rows) st->newest = 0;
        memcpy(st->ring + (size_t)st->newest * st->width, below, (size_t)st->width * sizeof(float));
        float *result = s + 1 < net->n_stages ? st->result : x + n;
        stage_output(st, result);
        below = result;
    }

    const float *restrict in = x;
    for (int l = 0; l < net->n_layers; l++) {
        Layer *layer = &net->layer[l];
        const int H = layer->hidden, H3 = 3 * layer->hidden, I = layer->inputs;
        float *restrict gi = layer->gi, *restrict gh = layer->gh, *restrict h = layer->h;
        memcpy(gi, layer->bias_w, (size_t)H3 * sizeof(float));
        if (l == 0) add_product(layer->W_features, in, gi, H3, I);     /* W_ih x + b_ih */
        else add_product_w(layer->W, in, gi, H3, I);
        memcpy(gh, layer->bias_r, (size_t)H3 * sizeof(float));
        add_product_w(layer->R, h, gh, H3, H);                   /* W_hh h + b_hh */
        for (int i = 0; i < 2 * H; i++)                          /* r and z; their rows are pre-halved */
            gi[i] = 0.5f * fast_tanh(gi[i] + gh[i]) + 0.5f;
        for (int i = 0; i < H; i++) {
            const float cand = fast_tanh(gi[2 * H + i] + gi[i] * gh[2 * H + i]);
            h[i] = cand + gi[H + i] * (h[i] - cand);
        }
        in = h;
    }

    const int H = net->layer[net->n_layers - 1].hidden;
    const float *restrict top = net->layer[net->n_layers - 1].h;
    if (net->slots) attention_read(net, top);
    const int total = H + 1 + net->dim;
    for (int t = 0; t < 2; t++) {
        const float *restrict w = net->head + (size_t)t * total;
        float sum = w[H];
        for (int i = 0; i < H; i++) sum += w[i] * top[i];
        for (int i = 0; i < net->dim; i++) sum += w[H + 1 + i] * net->read[i];
        out[t] = sum;
    }
    if (net->slots && ++net->row % net->stride == 0)             /* stored after the output: a row never reads itself */
        attention_store(net, top);
}

EXPORT int engine_half(void) {
    return HALF;
}

/* Runs every vectorised kernel once. solution.py calls it in a separate process first, so a
 * build that uses instructions this CPU lacks fails there and not in the scoring run. */
EXPORT int engine_selftest(void) {
    enum { ROWS = 48, COLS = 19 };
    float matrix[ROWS * COLS], x[COLS], y[ROWS], z[ROWS];
    const float *source = matrix;
    for (int i = 0; i < ROWS * COLS; i++) matrix[i] = (float)((i * 37) % 101 - 50) / 64.0f;
    for (int j = 0; j < COLS; j++) x[j] = (float)(j - 9) / 16.0f;
    memset(y, 0, sizeof y);
    memset(z, 0, sizeof z);
    weight *stored = copy_weights(&source, ROWS * COLS);
    if (!stored) return 2;
    add_product(matrix, x, y, ROWS, COLS);
    add_product_w(stored, x, z, ROWS, COLS);
    float worst = 0.0f, total = 0.0f;
    for (int i = 0; i < ROWS; i++) {
        const float gap = fabsf(y[i] - z[i]);
        if (gap > worst) worst = gap;
        total += fast_tanh(y[i]) + expf(-fabsf(z[i]));
    }
    return worst < 1e-2f && total == total ? 0 : 1;
}

EXPORT void *engine_create(void) {
    return calloc(1, sizeof(Engine));
}

/* meta: n, stages, layers, slots, stride, heads, dim; per stage: out, width, taps, rows, offsets;
 * per layer: inputs, hidden. data: the arrays in the order they are read below. Returns 0 if loaded. */
EXPORT int engine_add(void *handle, const int32_t *meta, const float *data) {
    Engine *engine = (Engine *)handle;
    if (engine->count >= MAX_NETS) return 1;
    Net *net = (Net *)calloc(1, sizeof(Net));
    if (!net) return 2;
    net->n = *meta++; net->n_stages = *meta++; net->n_layers = *meta++;
    net->slots = *meta++; net->stride = *meta++; net->heads = *meta++; net->dim = *meta++;
    if (net->n_stages > MAX_STAGES || net->n_layers > MAX_LAYERS || net->n_layers < 1) return 3;
    const int n = net->n;
    net->lo = copy_floats(&data, n);
    net->hi = copy_floats(&data, n);
    net->center = copy_floats(&data, n);
    net->scale = copy_floats(&data, n);

    int local = 0;
    for (int s = 0; s < net->n_stages; s++) {
        Stage *st = &net->stage[s];
        st->out = *meta++; st->width = *meta++; st->taps = *meta++; st->rows = *meta++;
        if (st->taps > MAX_TAPS) return 4;
        for (int t = 0; t < st->taps; t++) st->offset[t] = *meta++;
        st->start = floats(st->width);           /* stage 0: the feature means, which are 0 once scaled */
        if (s > 0) {                             /* later stages: the previous stage's output on its start rows */
            Stage *before = &net->stage[s - 1];
            for (int r = 0; r < before->rows; r++)
                memcpy(before->ring + (size_t)r * before->width, before->start, (size_t)before->width * sizeof(float));
            stage_output(before, st->start);
        }
        for (int t = 0; t < st->taps; t++) st->weight[t] = copy_floats(&data, (size_t)st->width * st->out);
        st->bias = copy_floats(&data, st->out);
        st->ring = floats((size_t)st->rows * st->width);
        st->result = floats(st->out);
        local = st->out;
    }
    net->input = floats(n + local);

    for (int l = 0; l < net->n_layers; l++) {
        Layer *layer = &net->layer[l];
        layer->inputs = *meta++; layer->hidden = *meta++;
        const size_t H3 = 3 * (size_t)layer->hidden;
        if (l == 0) layer->W_features = copy_floats(&data, layer->inputs * H3);
        else layer->W = copy_weights(&data, layer->inputs * H3);
        layer->bias_w = copy_floats(&data, H3);
        layer->R = copy_weights(&data, layer->hidden * H3);
        layer->bias_r = copy_floats(&data, H3);
        layer->h = floats(layer->hidden);
        layer->gi = floats(H3);
        layer->gh = floats(H3);
    }

    const int H = net->layer[net->n_layers - 1].hidden;
    if (net->slots) {
        const size_t dim = net->dim, entries = (size_t)net->slots * net->dim;
        net->Q = copy_floats(&data, (H + 1) * dim);
        net->K = copy_floats(&data, (H + 1) * dim);
        net->V = copy_floats(&data, (H + 1) * dim);
        net->key_position = copy_floats(&data, entries);
        net->value_position = copy_floats(&data, entries);
        net->raw_keys = floats(entries); net->raw_values = floats(entries);
        net->keys = floats(entries); net->values = floats(entries);
        net->query = floats(dim); net->score = floats(net->slots);
    }
    net->read = floats(net->dim + 1);
    net->head = copy_floats(&data, 2 * (size_t)(H + 1 + net->dim));
    net_reset(net);
    engine->net[engine->count++] = net;
    return 0;
}

EXPORT void engine_reset(void *handle) {
    Engine *engine = (Engine *)handle;
    for (int k = 0; k < engine->count; k++) net_reset(engine->net[k]);
}

/* Advance every network by one row; out[0..1] is the mean of their [t0, t1]. */
EXPORT void engine_step(void *handle, const float *features, float *out) {
    Engine *engine = (Engine *)handle;
    float sum0 = 0.0f, sum1 = 0.0f, one[2];
    for (int k = 0; k < engine->count; k++) {
        net_step(engine->net[k], features, one);
        sum0 += one[0]; sum1 += one[1];
    }
    out[0] = sum0 / (float)engine->count;
    out[1] = sum1 / (float)engine->count;
}
'''

CHECK_ROWS = 400                 # real feature rows shipped for the solution's self-check


def export_arrays(model):
    """Convert the PyTorch weights into the layout solution.py expects (see its docstring)."""
    params = {k: v.detach().cpu().double().numpy() for k, v in model.state_dict().items()}
    hidden, clip = model.gru.hidden_size, model.feature_clip
    mean, std = params["mean"], params["std"]
    arrays = {"lo": mean - clip * std, "hi": mean + clip * std}

    def with_bias(weight, bias):
        return np.concatenate([weight, bias[:, None]], axis=1)

    if model.conv is not None:
        arrays["mean"] = mean
        for i, conv in enumerate(m for m in model.conv if isinstance(m, nn.Conv1d)):
            weight, bias = params[f"conv.{2 * i}.weight"], params[f"conv.{2 * i}.bias"]   # [out, in, kernel]
            if i == 0:                 # reads the raw features: fold the standardisation in
                weight = weight / std[None, :, None]
                bias = bias - weight.sum(axis=2) @ mean
            dilation = conv.dilation[0]
            # As a matrix on the kept input rows, oldest first: tap j reads row j * dilation.
            dense = np.zeros((weight.shape[0], (weight.shape[2] - 1) * dilation + 1, weight.shape[1]))
            dense[:, ::dilation] = weight.transpose(0, 2, 1)
            arrays[f"C{i}"] = with_bias(dense.reshape(len(bias), -1), bias)

    for layer in range(model.gru.num_layers):
        w_ih, w_hh = params[f"gru.weight_ih_l{layer}"], params[f"gru.weight_hh_l{layer}"]
        b_ih, b_hh = params[f"gru.bias_ih_l{layer}"], params[f"gru.bias_hh_l{layer}"]
        if layer == 0:                 # W ((x - mean) / std) + b  ==  (W / std) x + (b - (W / std) mean)
            w_ih = w_ih.copy()         # (the columns after the features read the convolutions, as they are)
            w_ih[:, :N_FEATURES] /= std
            b_ih = b_ih - w_ih[:, :N_FEATURES] @ mean
        w, r = with_bias(w_ih, b_ih), with_bias(w_hh, b_hh)
        w[:2 * hidden] *= 0.5          # r and z rows: sigmoid(a) = 0.5 * tanh(a / 2) + 0.5
        r[:2 * hidden] *= 0.5
        arrays[f"W{layer}"], arrays[f"R{layer}"] = w, r

    # Only t0 and t1 are needed at inference; the is_scored output is dropped.
    head, head_bias = params["head.weight"][:N_TARGETS], params["head.bias"][:N_TARGETS]
    if model.slots:
        width = params["query.weight"].shape[0] // model.heads
        arrays["attention"] = np.array([model.slots, model.stride, model.heads])
        arrays["Q"] = with_bias(params["query.weight"], params["query.bias"]) / math.sqrt(width)
        arrays["K"] = with_bias(params["key.weight"], params["key.bias"])
        arrays["V"] = with_bias(params["value.weight"], params["value.bias"])
        arrays["key_position"] = params["key_position"].transpose(0, 2, 1)       # [heads, slots, width]
        arrays["value_position"] = params["value_position"].transpose(0, 2, 1)
        # solution.py keeps [top state, 1, what the attention read] in one vector
        arrays["head"] = np.concatenate([head[:, :hidden], head_bias[:, None], head[:, hidden:]], axis=1)
    else:
        arrays["head"] = with_bias(head, head_bias)
    return {k: v.astype(np.float32) for k, v in arrays.items()}


def time_baseline(rows=5_000):
    """Microseconds per row of baseline/baseline.onnx on this machine, or None if unavailable."""
    path = ROOT / "baseline" / "baseline.onnx"
    try:
        import onnxruntime as ort
    except ImportError:
        return None
    if not path.exists():
        return None
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
    states = np.random.default_rng(0).standard_normal((rows, 1, 1, N_FEATURES)).astype(np.float32)
    best = float("inf")
    for _ in range(5):
        feed = {i.name: np.zeros(i.shape, dtype=np.float32) for i in session.get_inputs()}
        started = time.perf_counter()
        for state in states:
            feed["features"] = state
            _, feed["hidden_0"], feed["hidden_1"] = session.run(None, feed)
        best = min(best, time.perf_counter() - started)
    return best / rows * 1e6


def package_submission(models, out, valid_path, log):
    """Write submission/ and submission.zip, then check them against PyTorch.

    `models` is a list: with more than one, the submission averages their predictions.
    """
    models = [model.cpu().eval() for model in models]
    folder = out / "submission"
    folder.mkdir(parents=True, exist_ok=True)
    for stale in folder.glob("weights*.npz"):
        stale.unlink()
    table = pq.ParquetFile(valid_path).read_row_group(0, columns=FEATURE_COLUMNS, use_threads=False)
    features = np.ascontiguousarray(np.stack([table.column(j).to_numpy() for j in range(N_FEATURES)], axis=1))
    names = ["solution.py", "engine.c", "rows.npy"]
    for i, model in enumerate(models):
        names.append("weights.npz" if len(models) == 1 else f"weights_{i}.npz")
        np.savez(folder / names[-1], **export_arrays(model))
    (folder / "solution.py").write_text(SOLUTION_PY, encoding="utf-8")
    (folder / "engine.c").write_text(ENGINE_C, encoding="utf-8")
    np.save(folder / "rows.npy", features[:CHECK_ROWS])
    with zipfile.ZipFile(out / "submission.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in names:
            archive.write(folder / name, name)
    size_mb = (out / "submission.zip").stat().st_size / 1e6
    log(f"wrote {out / 'submission.zip'} with {len(models)} model(s) ({size_mb:.2f} MB of the 20 MB limit)")

    # 1. Row by row, both paths of solution.py must reproduce the PyTorch model(s) on a real sequence.
    with torch.no_grad():
        outputs = [model(torch.from_numpy(features)[None])[0][0, :, :N_TARGETS].numpy() for model in models]
    expected = np.mean(outputs, axis=0)
    spec = importlib.util.spec_from_file_location("submission_solution", folder / "solution.py")
    solution = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(solution)
    environment = {**os.environ, "SOLUTION_ENGINE": "numpy"}
    compiled = None
    for path, limit in (("numpy", 1e-3), ("compiled", 5e-3)):
        os.environ["SOLUTION_ENGINE"] = path
        try:
            predictor = solution.PredictionModel()
        finally:
            del os.environ["SOLUTION_ENGINE"]
        if path == "compiled":
            if predictor.engine is None:
                log("no compiled engine on this machine (see the message above), so only the numpy path was checked")
                break
            compiled = predictor.engine.description
        worst = 0.0
        for step in range(SEQUENCE_LENGTH):
            output = predictor.predict(DataPoint(0, step, step >= WARMUP, features[step]))
            if (output is None) != (step < WARMUP):
                raise RuntimeError("solution.py broke the warm-up contract")
            if output is not None:
                worst = max(worst, float(np.abs(output - expected[step]).max()))
        log(f"solution.py ({path}{': ' + compiled if compiled else ''}) vs PyTorch on one 20,000-row sequence: "
            f"max |difference| = {worst:.2e}")
        if not worst < limit:
            raise RuntimeError(f"the {path} path of the exported solution does not match the PyTorch model")

    # 2. Timing, in fresh processes so the single-thread settings of solution.py apply.
    def microseconds(env):
        run = subprocess.run([sys.executable, str(folder / "solution.py"), "--benchmark", "20000"],
                             capture_output=True, text=True, check=True, env=env)
        return float(run.stdout.strip().splitlines()[-1])

    slow = microseconds(environment)
    fast = microseconds(None) if compiled else None
    baseline = time_baseline()
    for label, ours in (("compiled engine", fast), ("numpy fallback", slow)):
        if ours is None:
            continue
        ratio = f", {ours / baseline:.2f}x the time of baseline.onnx here ({baseline:.1f} us/row)" if baseline else ""
        log(f"inference, {label}: {ours:.1f} us/row -> {ours * TEST_ROWS / 60e6:.0f} min for the "
            f"{TEST_ROWS / 1e6:.1f}M-row test set on this machine{ratio}")
    log(f"The limit is {TIME_LIMIT_MINUTES} min on the scorer's single vCPU, whose speed is unknown. The compiled "
        "engine is used if the scorer can compile engine.c; otherwise the numpy time applies.")


# --------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------

def learning_rate(step, total, base, warmup, floor=0.02):
    """Linear warm-up, then cosine decay to `floor * base`."""
    if step < warmup:
        return base * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return base * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def save_checkpoint(path, model, optimizer, step, best, average=None):
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step,
                "best": best, "config": model.config, "average": average}, temporary)
    os.replace(temporary, path)


@contextlib.contextmanager
def swapped_weights(model, values):
    """Temporarily replace the model's parameters by `values` (the running average of its weights)."""
    backup = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p, value in zip(model.parameters(), values):
            p.copy_(value)
    try:
        yield
    finally:
        with torch.no_grad():
            for p, value in zip(model.parameters(), backup):
                p.copy_(value)


def train(args, model, optimizer, device, out, step, best, new_statistics, log, average=None):
    train_source = Source(args.train, has_mask=False)
    valid_source = Source(args.valid, has_mask=True)
    train_groups = subset(np.arange(train_source.n_sequences), args.train_seqs)
    if args.step_class >= 0:
        train_class, valid_class = step_classes(train_source, valid_source, args.workers, log)
        train_groups = train_groups[train_class[train_groups] == args.step_class]
    # Overfitting gauge: a few train.parquet sequences are kept out of training and scored
    # next to an equal number that are trained on. Same data source, so any gap is memorisation.
    probe_unseen = probe_seen = train_groups[:0]
    if args.train_holdout:
        picked = subset(train_groups, 2 * args.train_holdout)
        probe_unseen, probe_seen = picked[::2], picked[1::2]
        train_groups = np.setdiff1d(train_groups, probe_unseen)
    fit_groups, held_groups = split_validation(valid_source.n_sequences, args.folds, args.fold)
    if args.step_class >= 0:
        fit_groups = fit_groups[valid_class[fit_groups] == args.step_class]
        held_groups = held_groups[valid_class[held_groups] == args.step_class]
        log(f"step class {args.step_class} only (targets are multiples of {TARGET_STEPS[args.step_class]}): "
            f"{len(train_groups)} train, {len(fit_groups)} + {len(held_groups)} validation sequences")
    held_groups = subset(held_groups, args.valid_seqs)
    fit_source = valid_source
    if args.valid_teacher:
        # Self-training: the network fits a teacher's predictions on these sequences, never their real targets.
        fit_source = TeacherSource(valid_source, np.load(args.valid_teacher, mmap_mode="r"))
    items = [(train_source, g) for g in train_groups] + [(fit_source, g) for g in fit_groups] * args.valid_repeat

    if new_statistics:
        sample = [(train_source, g) for g in subset(train_groups, args.stats_seqs)]
        mean, std = feature_statistics(sample, args.workers)
        model.mean.copy_(torch.from_numpy(mean))
        model.std.copy_(torch.from_numpy(std))
        log(f"feature statistics from {len(sample)} training sequences")

    steps_per_epoch = len(items) * SEQUENCE_LENGTH // (args.batch * args.chunk)
    total_steps = max(1, round(args.epochs * steps_per_epoch))
    held_note = "held out" if args.fold >= 0 else "ALSO USED IN TRAINING, so not a held-out score"
    valid_role = ("a teacher's predictions as targets, and is_scored" if args.valid_teacher
                  else "targets and is_scored" if args.valid_targets else "is_scored labels only")
    log(f"training on {len(train_groups)} train sequences and {len(fit_groups)} validation sequences "
        f"(x{args.valid_repeat}, {valid_role}); scoring on {len(held_groups)} validation sequences ({held_note})")
    if len(probe_unseen):
        log(f"{len(probe_unseen)} train sequences are kept out of training to measure overfitting")
    log(f"{steps_per_epoch} steps per epoch, {total_steps} steps in total")

    rng = np.random.default_rng(args.seed + step)
    weights = np.ones(len(items))
    if args.regime_focus:
        # Features only: summaries of the training sequences against those of the validation
        # sequences that are not held out. No target and no held-out sequence is involved.
        log_ratio, auc = regime_log_ratio(regime_summaries(train_source, args.workers, log)[train_groups],
                                          regime_summaries(valid_source, args.workers, log)[fit_groups])
        weights[:len(train_groups)] = regime_weights(log_ratio, args.regime_focus, args.regime_limit)
        effective = weights[:len(train_groups)].sum() ** 2 / np.square(weights[:len(train_groups)]).sum()
        log(f"regime focus {args.regime_focus:g}: validation-vs-training classifier AUC {auc:.3f}; training sequences "
            f"are drawn with weights {weights[:len(train_groups)].min():.2f} to {weights[:len(train_groups)].max():.2f} "
            f"(as much variety as {effective:.0f} equally weighted sequences)")
    if args.class_balance:
        # A sequence's step class is known from its features, so the training mix can be matched to
        # the mix of the validation sequences that are not held out. No target is involved.
        train_class, valid_class = step_classes(train_source, valid_source, args.workers, log)
        wanted = np.bincount(valid_class[fit_groups], minlength=len(TARGET_STEPS)) / max(len(fit_groups), 1)
        own = np.maximum(train_class[train_groups], 0)
        present = np.bincount(own, minlength=len(TARGET_STEPS)) / len(train_groups)
        ratio = wanted / np.maximum(present, 1e-9)
        weights[:len(train_groups)] *= ratio[own]
        log("class balance: training sequences are drawn with weights "
            + ", ".join(f"{r:.2f} (step {s})" for r, s in zip(ratio, TARGET_STEPS))
            + f" to match the validation mix {np.round(wanted, 3).tolist()} (training mix {np.round(present, 3).tolist()})")
    if args.regime_focus or args.class_balance:
        order = sampled_forever(items, weights, rng)
    else:
        order = shuffled_forever(items, rng)
    stream = sequence_stream(order, args.workers)
    batcher = ChunkBatcher(stream, args.batch, args.chunk, rng)
    state = model.initial_state(args.batch, device)
    rows_per_step = args.batch * args.chunk
    norm = None                                       # running weight sum per target
    window = torch.zeros(6, N_TARGETS, dtype=torch.float64)
    mask_running, counted, started = 0.0, 0, time.perf_counter()
    if args.ema:            # running average of the weights; it smooths the checkpoint-to-checkpoint noise
        average = [v.to(device) for v in average] if average else [p.detach().clone() for p in model.parameters()]
    else:
        average = None

    model.train()
    try:
        while step < total_steps:
            data, need, fresh = batcher.next()
            data = torch.from_numpy(data).to(device, non_blocking=True)
            features = data[:, :N_FEATURES].transpose(1, 2).contiguous()      # [batch, chunk, 112]
            targets = data[:, N_FEATURES:MASK].transpose(1, 2)                # [batch, chunk, 2]
            if fresh.any():
                restarted = torch.from_numpy(fresh).to(device)
                for part in state:
                    part[restarted] = 0.0                                     # new sequence, new state

            for group in optimizer.param_groups:
                group["lr"] = learning_rate(step, total_steps, args.lr, args.warmup_steps)
            output, state = model(features, state)
            state = tuple(part.detach() for part in state)                    # truncate BPTT, keep the state
            error, total, mask_loss, y, weight = training_loss(
                output, targets, data[:, MASK], torch.from_numpy(need).to(device), args.unscored_weight,
                args.valid_targets or bool(args.valid_teacher))
            # Divide by a running weight sum, not this batch's: scored rows come in bursts and
            # a batch with few of them must not get its gradient blown up.
            norm = total.detach() if norm is None else 0.98 * norm + 0.02 * total.detach()
            loss = (error / norm.clamp_min(1e-8)).mean() + args.mask_weight * mask_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            step += 1
            if average is not None:
                with torch.no_grad():
                    for mean_value, p in zip(average, model.parameters()):
                        mean_value.lerp_(p, 1.0 - args.ema)

            window += weighted_moments(y, output[..., :N_TARGETS].detach(), weight).double().cpu()
            mask_running += mask_loss.item()
            counted += 1
            if step % args.log_every == 0 or step == total_steps:
                elapsed = time.perf_counter() - started
                remaining = (total_steps - step) * elapsed / counted
                w, _, _, syy, spp, syp = window
                window_loss = ((syy - 2 * syp + spp) / w.clamp_min(1e-12)).mean().item()
                log(f"step {step}/{total_steps} (epoch {step / steps_per_epoch:.2f})  loss {window_loss:.4f}  "
                    f"train WP {pearson_from_moments(window).mean().item():.4f}  mask loss {mask_running / counted:.3f}  "
                    f"lr {optimizer.param_groups[0]['lr']:.2e}  {counted * rows_per_step / elapsed / 1e3:.0f}k rows/s  "
                    f"training time left {remaining / 60:.0f} min")
                window.zero_()
                mask_running, counted, started = 0.0, 0, time.perf_counter()

            if step % args.eval_every == 0 or step == total_steps:
                began = time.perf_counter()
                scores = evaluate(model, valid_source, held_groups, device, args)
                gauge = ""
                if len(probe_unseen):       # train.parquet has no mask, so this is the all-rows metric
                    scores["train_seen"] = evaluate(model, train_source, probe_seen, device, args)["all"]["wp"]
                    scores["train_unseen"] = evaluate(model, train_source, probe_unseen, device, args)["all"]["wp"]
                    gauge = (f"; train sequences, all rows: {scores['train_seen']:.4f} trained on vs "
                             f"{scores['train_unseen']:.4f} kept out")
                wp = top = scores["scored"]["wp"]
                averaged_note = ""
                if average is not None:
                    with swapped_weights(model, average):
                        scores["averaged_weights"] = evaluate(model, valid_source, held_groups, device, args)["scored"]["wp"]
                    averaged_note = f"; with averaged weights {scores['averaged_weights']:.5f}"
                    top = max(wp, scores["averaged_weights"])
                improved = top > best
                best = max(best, top)
                save_checkpoint(out / "last.pt", model, optimizer, step, best, average)
                if improved:            # best.pt holds whichever of the two weight sets scored higher
                    if top > wp:
                        with swapped_weights(model, average):
                            save_checkpoint(out / "best.pt", model, optimizer, step, best)
                    else:
                        save_checkpoint(out / "best.pt", model, optimizer, step, best)
                with open(out / "metrics.jsonl", "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({"step": step, **scores}) + "\n")
                log(f"validation at step {step}: WP {wp:.5f} on scored rows (t0 {scores['scored']['t0']:.5f}, "
                    f"t1 {scores['scored']['t1']:.5f}), {scores['all']['wp']:.5f} on all rows, "
                    f"is_scored AUC {scores['mask_auc']:.3f}{averaged_note}{gauge}{'  <- best' if improved else ''}  "
                    f"[{time.perf_counter() - began:.0f} s]")
                started = time.perf_counter()
    except KeyboardInterrupt:
        log(f"interrupted at step {step}; saving last.pt")
        save_checkpoint(out / "last.pt", model, optimizer, step, best, average)
    finally:
        stream.close()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--train", default=str(ROOT / "datasets" / "train.parquet"))
    parser.add_argument("--valid", default=str(ROOT / "datasets" / "valid.parquet"))
    parser.add_argument("--out", default=None, help="run folder (default: runs/focus_<layers>x<hidden>_fold<fold>)")
    model = parser.add_argument_group("model (the baseline is --hidden 128 --layers 2)")
    model.add_argument("--hidden", type=int, default=192,
                       help="with 2 layers, inference takes about 0.75x (192), 1.0x (224), 1.45x (256) "
                            "and 2.1x (320) the time of baseline.onnx")
    model.add_argument("--layers", type=int, default=2)
    model.add_argument("--dropout", type=float, default=0.0, help="between GRU layers")
    model.add_argument("--weight-drop", type=float, default=0.0,
                       help="share of hidden-to-hidden weights zeroed per chunk during training")
    model.add_argument("--feature-drop", type=float, default=0.0,
                       help="share of input features hidden per sequence chunk during training")
    model.add_argument("--feature-clip", type=float, default=8.0, help="clamp for standardised features")
    model.add_argument("--conv", type=int, default=0, metavar="CHANNELS",
                       help="causal convolutions over the last rows, feeding the GRU next to the features (0 = none)")
    model.add_argument("--conv-kernel", type=int, default=4, help="taps per convolution; layer i has dilation kernel^i")
    model.add_argument("--conv-layers", type=int, default=2,
                       help="with kernel 4: 1 layer reads the last 4 rows, 2 layers 16, 3 layers 64")
    model.add_argument("--attention", type=int, default=0, metavar="SLOTS",
                       help="past top-layer states the head can read through attention (0 = none)")
    model.add_argument("--attention-stride", type=int, default=25, help="rows between stored states")
    model.add_argument("--attention-dim", type=int, default=64, help="width of queries, keys and values, all heads together")
    model.add_argument("--attention-heads", type=int, default=4)
    focus = parser.add_argument_group("scored-row focus")
    focus.add_argument("--folds", type=int, default=5, help="validation sequences are split into this many folds")
    focus.add_argument("--fold", type=int, default=0,
                       help="fold held out for scoring; -1 uses every validation sequence in training")
    focus.add_argument("--valid-repeat", type=int, default=1,
                       help="times each non-held-out validation sequence appears per epoch; 0 uses train.parquet only")
    focus.add_argument("--valid-targets", action="store_true",
                       help="also fit the targets of those validation sequences (default: they only teach is_scored)")
    focus.add_argument("--valid-teacher", default=None, metavar="FILE.npy",
                       help="self-training: fit these teacher predictions ([validation sequences, 2, 20000]) on the "
                            "validation sequences that are not held out, instead of leaving their targets unused")
    focus.add_argument("--unscored-weight", type=float, default=0.1,
                       help="loss weight of an unscored row relative to a scored one; 1 disables the focus")
    focus.add_argument("--mask-weight", type=float, default=0.2, help="weight of the is_scored loss")
    focus.add_argument("--regime-focus", type=float, default=0.0, metavar="STRENGTH",
                       help="draw training sequences in proportion to (how validation-like their features are)^STRENGTH; "
                            "0 = every sequence once per epoch")
    focus.add_argument("--step-class", type=int, default=-1, choices=range(-1, len(TARGET_STEPS)),
                       help="train and score only on sequences whose targets are multiples of TARGET_STEPS[N] "
                            "(0.1254, 0.2413, 0.4685, 0.6569); -1 = all sequences")
    focus.add_argument("--class-balance", action="store_true",
                       help="draw training sequences so that the mix of step classes matches the validation mix "
                            "(classes come from features; the two smallest steps are rarer in train.parquet)")
    focus.add_argument("--regime-limit", type=float, default=8.0,
                       help="largest and 1/smallest regime weight relative to the median sequence")
    optim = parser.add_argument_group("optimisation")
    optim.add_argument("--epochs", type=float, default=8.0)
    optim.add_argument("--batch", type=int, default=64, help="sequences streamed in parallel")
    optim.add_argument("--chunk", type=int, default=500, help="rows per truncated-BPTT step; must divide 20000")
    optim.add_argument("--lr", type=float, default=1e-3)
    optim.add_argument("--weight-decay", type=float, default=0.01, help="AdamW, weight matrices only")
    optim.add_argument("--warmup-steps", type=int, default=500)
    optim.add_argument("--grad-clip", type=float, default=1.0)
    optim.add_argument("--ema", type=float, default=0.0,
                       help="decay of a running average of the weights, e.g. 0.999 (0 = off); "
                            "validation then also scores the averaged weights")
    other = parser.add_argument_group("run")
    other.add_argument("--eval-every", type=int, default=2000, help="steps between validations/checkpoints")
    other.add_argument("--valid-seqs", type=int, default=0, help="held-out sequences to score (0 = the whole fold)")
    other.add_argument("--valid-batch", type=int, default=32)
    other.add_argument("--train-seqs", type=int, default=0, help="train.parquet sequences to use (0 = all)")
    other.add_argument("--train-holdout", type=int, default=200,
                       help="train.parquet sequences kept out of training to measure overfitting (0 = none)")
    other.add_argument("--stats-seqs", type=int, default=200, help="sequences for feature mean/std")
    other.add_argument("--workers", type=int, default=4, help="parquet decoding threads")
    other.add_argument("--log-every", type=int, default=100)
    other.add_argument("--seed", type=int, default=0)
    other.add_argument("--device", default="auto", help="auto, cuda or cpu")
    other.add_argument("--init", default=None, help="start from this checkpoint's weights with a fresh schedule")
    other.add_argument("--resume", default=None, help="checkpoint to continue from")
    other.add_argument("--export", default=None, nargs="+", metavar="CHECKPOINT",
                       help="only package: one checkpoint, or several whose predictions are averaged (needs --out)")
    args = parser.parse_args()
    if SEQUENCE_LENGTH % args.chunk:
        parser.error("--chunk must divide 20000 (e.g. 250, 400, 500, 800, 1000)")
    if args.valid_teacher and args.valid_targets:
        parser.error("use either --valid-teacher or --valid-targets")
    if sum(bool(x) for x in (args.init, args.resume, args.export)) > 1:
        parser.error("use only one of --init, --resume and --export")
    if not -1 <= args.fold < args.folds:
        parser.error("--fold must be -1 or between 0 and --folds - 1")
    if args.export and len(args.export) > 1 and not args.out:
        parser.error("--export with several checkpoints needs --out")
    if args.attention and (args.chunk % args.attention_stride or EVAL_CHUNK % args.attention_stride):
        parser.error(f"--attention-stride must divide --chunk and {EVAL_CHUNK}")
    if args.attention and args.attention_dim % args.attention_heads:
        parser.error("--attention-dim must be a multiple of --attention-heads")
    return args


def main():
    args = parse_args()
    # Weight drop hands the GRU a fresh copy of its recurrent weights on every step; cuDNN warns about that each time.
    warnings.filterwarnings("ignore", message="RNN module weights are not part of single contiguous chunk")
    torch.manual_seed(args.seed)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)

    source = (args.export[0] if args.export else None) or args.resume or args.init
    checkpoint = torch.load(source, map_location="cpu", weights_only=True) if source else None
    model = (GRUModel(**checkpoint["config"]) if checkpoint else
             GRUModel(args.hidden, args.layers, args.dropout, args.feature_clip, args.weight_drop, args.feature_drop,
                      args.conv, args.conv_kernel, args.conv_layers, args.attention, args.attention_stride,
                      args.attention_dim, args.attention_heads))
    if checkpoint:
        if args.resume and checkpoint["model"]["head.weight"].shape[0] == N_TARGETS:
            sys.exit(f"{source} predates the is_scored output and cannot be resumed; start from it with --init")
        load_weights(model, checkpoint["model"])
    config = model.config
    fold_name = f"fold{args.fold}" if args.fold >= 0 else "all"
    default_out = (Path(source).parent if args.export or args.resume
                   else ROOT / "runs" / f"focus_{config['layers']}x{config['hidden']}_{fold_name}")
    out = Path(args.out) if args.out else default_out
    if not (args.export or args.resume) and any((out / name).exists() for name in ("best.pt", "last.pt")):
        sys.exit(f"{out} already holds checkpoints: continue with --resume {out / 'last.pt'} or pick another --out")
    out.mkdir(parents=True, exist_ok=True)

    log_file = open(out / "train.log", "a", encoding="utf-8")

    def log(message):
        line = f"[{time.strftime('%H:%M:%S')}] {message}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    if args.export:
        models = [model]
        for path in args.export[1:]:
            extra = torch.load(path, map_location="cpu", weights_only=True)
            models.append(GRUModel(**extra["config"]))
            load_weights(models[-1], extra["model"])
        package_submission(models, out, args.valid, log)
        return

    parameters = sum(p.numel() for p in model.parameters())
    log(f"{model.describe()}: {parameters:,} parameters (baseline: 192,258) on {device}")
    if device.type == "cpu":
        log("no CUDA device in use: training on CPU works but is slow")
    model.to(device)
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    vectors = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW([{"params": matrices, "weight_decay": args.weight_decay},
                                   {"params": vectors, "weight_decay": 0.0}], lr=args.lr)
    step, best = 0, -1.0
    if args.resume:
        optimizer.load_state_dict(checkpoint["optimizer"])
        step, best = checkpoint["step"], checkpoint["best"]
        log(f"resumed {source} at step {step} (best validation WP {best:.5f})")
    elif args.init:
        log(f"initialised from {source} (step {checkpoint['step']})")

    train(args, model, optimizer, device, out, step, best, checkpoint is None, log,
          checkpoint.get("average") if args.resume else None)

    final = out / "best.pt" if (out / "best.pt").exists() else out / "last.pt"
    if final.exists():
        chosen = torch.load(final, map_location="cpu", weights_only=True)
        load_weights(model, chosen["model"])
        validated = f"validation WP {chosen['best']:.5f}" if chosen["best"] >= 0 else "not validated yet"
        log(f"packaging {final} (step {chosen['step']}, {validated})")
        package_submission([model], out, args.valid, log)


if __name__ == "__main__":
    main()
