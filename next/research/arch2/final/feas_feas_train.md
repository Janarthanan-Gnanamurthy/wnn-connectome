**FEAS_TRAIN: how fast each candidate architecture trains on the RTX 4060**

All numbers are MEASURED on random inputs with forward and backward passes only. There was no optimizer.step, nothing was saved, and each config ran for 6–45 s. Setup: PyTorch 2.6.0+cu124, fp16 autocast, batch 32 × 1000-row chunks, state carried and detached between chunks and reset every 20k rows, one `loss.item()` sync per chunk (as in trainloop). nvidia-smi showed the GPU idle before every run.

**Bottom line:** training speed will not limit the architecture choice. Every transformer, TCN and hybrid candidate trains at 2–12 min/epoch of model time on this GPU, the same range as GRU-128 (2.6) to GRU-192 (10.5). The real limit is CPU inference in the C engine. The exceptions are the Mamba-style blocks written in plain PyTorch, which are slow (details in table D).

**Main finding: the GRU-128 model itself is not what keeps the GPU half-idle**
- Bare GRU forward+backward cost per row jumps between hidden 128 and 160 (µs/row at B=32): 64: 0.161, 96: 0.170, 128: 0.201, **160: 1.080**, 176: 1.153, 192: 1.190, 256: 2.006. In fp32: 128 is 0.196, 192 is 1.696. GRU-192 at B=128 is 0.391.
  - HYPOTHESIS: hidden ≤ 128 uses cuDNN's fast persistent kernel; above that it falls back to a slower path.
  - At B=32, GRU-192 is latency-bound (nvidia-smi 46–61% busy). Doubling to B=64 makes it 1.5x faster per row; a bare GRU-192 at B=128 is 3x faster per row.
  - GRU-128 is close to saturated already: per-row time is 0.911 µs at B=16, 0.635 at B=32, 0.526 at B=64 and 0.491 at B=128.
- I replayed the real loop on random data, using `nextlib`'s model, features and `compute_loss` with deterministic mode, but no optimizer and no data loader. It takes 0.813 s per 32×20k batch: 0.031 s copying to GPU, 0.062 s computing features, 0.72 s for the chunks. With the multiscale input it is 0.892 s (features 0.129 s).
- Splitting the chunk time: the model with plain MSE costs 0.537 s, the real 4-term loss adds 0.17 s, and the five per-chunk syncs add 0.04 s.
- So the real ~0.6–1.4 s/batch is dominated by fixed costs, not the GRU: loss terms, syncs, features, fused AdamW, GradScaler, gradient clipping, weight EMA and the loader. That is roughly 0.3–0.5 s/batch on top of the model.
- This rule checks out against the logs: GRU-192 measures 1.65 s here + ~0.45 s ≈ the 2.11–2.22 s/batch in `m1_h192_s2.log`.

**Results.** Times are model forward+backward in seconds per 32×20,000-row batch, and model-only minutes per epoch (382 batches). For a real-loop estimate add ~0.3–0.5 s/batch, which is ~2–3 min/epoch, and about half that with 2000-row chunks. B=32 and T=1000 unless noted.

A. GRU references

| Model | s/batch | min/epoch | Peak memory | Notes |
|---|---|---|---|---|
| highway GRU-128, 2 layers | 0.407 | 2.59 | 0.48 GB | 2000-row chunks: 0.411. Deterministic mode: 0.392 |
| plain GRU-128, 2 layers | 0.281 | 1.79 | 0.38 GB | |
| highway GRU-192 | 1.653 | 10.53 | 0.67 GB | GPU 55% busy. Deterministic: 1.83. B=64: 1.099 |
| plain GRU-192 | 1.711 | 10.89 | 0.51 GB | GPU 46% busy. B=128: 0.600 |

B. Causal transformer, d=128, 4 heads, RoPE, MLP 4x, per-layer key/value cache of the last W rows carried across chunks

| Model | s/batch | min/epoch | Peak memory | Notes |
|---|---|---|---|---|
| 2 layers, local attention W=256 (T=1024) | 0.51 | 3.25 | 0.69 GB | 2048-row chunks: 0.57. B=64: 0.569. B=8: 1.10 |
| 4 layers, local W=256 (T=1024) | 0.912 | 5.81 | 1.08 GB | |
| 2 layers, local W=1024 (T=1024) | 0.894 | 5.69 | 0.63 GB | 2048-row chunks: 0.965 |
| 4 layers, local W=1024 (T=2048) | 1.842 | 11.73 | 2.16 GB | |
| 2 layers, banded mask W=256 (T=1000) | 0.68 | 4.33 | 0.60 GB | |
| 2 layers, banded mask W=1024 | 0.919 | 5.85 | 0.58 GB | |
| 4 layers, banded mask W=1024 | 1.741 | 11.09 | 0.98 GB | |
| 2 layers, plain causal within the chunk only | 0.456 | 2.90 | 0.50 GB | 2048-row chunks: 0.623 |
| 4 layers, plain causal within the chunk only | 0.824 | 5.25 | 0.83 GB | |

C. TCN: residual blocks of causal dilated conv → GELU → 1x1 conv, no norm, recomputing a prefix of RF−1 input rows. RF = receptive field in rows.

| Model | s/batch | min/epoch | Peak memory | Notes |
|---|---|---|---|---|
| 64 channels, kernel 2, 10 layers (RF 1024) | 0.389 | 2.47 | 0.64 GB | 2048-row chunks: 0.296. B=64: 0.421. B=8: 1.12 |
| 128 channels, kernel 2, 10 layers (RF 1024) | 0.809 | 5.15 | 0.95 GB | T=2048: 0.670. T=4000: 0.598. T=10000, B=16: 0.529 |
| 128 channels, kernel 3, 8 layers (RF 511) | 0.508 | 3.24 | 0.63 GB | |
| 128 channels, kernel 2, 8 layers (RF 256) | 0.416 | 2.65 | 0.55 GB | |
| 128 ch with a per-row LayerNorm in each block (safe for causality) | 1.561 | — | — | 64 ch: 0.776, or 0.606 with 2048-row chunks |

D. Parallel-scan recurrences, all in plain PyTorch with the scan in fp32

| Model | s/batch | min/epoch | Peak memory | Notes |
|---|---|---|---|---|
| minGRU (log-space scan), 2 layers, d=128, 2x expansion, plus MLP | 1.226 | 7.81 | 1.19 GB | B=64: 1.254, already saturated |
| minGRU, 3 layers | 1.793 | 11.42 | 1.65 GB | 2048-row chunks: 1.873, 3.28 GB |
| Mamba-2-style scan (`ssd_minimal`), 2 layers | 1.847 | 11.76 | 1.76 GB | 2048-row chunks: 1.873, 3.64 GB |
| same, 4 layers | 3.609 | 22.98 | 3.31 GB | |
| Mamba-1-style per-channel scan (state 16, Hillis-Steele), 2 layers | 35.2 | 224 | 3.0 GB | B=8. About 87x slower than GRU-128, unusable without the CUDA kernels |

`mamba_ssm` and `causal_conv1d` are not installed, and nothing was installed.

E. Hybrids

| Model | s/batch | min/epoch | Notes |
|---|---|---|---|
| TCN front-end (64 ch, kernel 2, 8 layers, RF 256) + 2 highway GRU-128 layers | 0.555 | 3.53 | B=64: 0.495 |
| same with a 128-channel TCN | 0.727 | 4.63 | |
| TCN-64 front-end + 2-layer local-attention transformer W=256 | 0.677 | 4.31 | |
| 2 GRU-128 layers + 1 local-attention layer W=256 (T=1024) | 0.597 | 3.80 | |
| same with W=1024 | 0.788 | 5.01 | |

All of these ran at 92–99% nvidia-smi utilisation except GRU-192. Growing the batch did not reduce per-row time, so these models are compute- or bandwidth-bound and B=32 is enough. GPU memory is at most 4.2 GB in every B=32 run, which fits easily in 8 GB.

**Engineering risks, with what I checked (fp32 comparison of chunked runs against one full-sequence pass)**
1. **TCN chunk boundaries.** Recomputing the RF−1 prefix rows gives exactly the full-sequence result (max difference 8.6e-7). The catch is cost: with RF 1024 and 1000-row chunks it roughly doubles the work (0.81 vs 0.53 s for the 128-channel TCN). Use chunks of 4k rows or more, or keep the receptive field around 256.
   - GroupNorm(1, C) normalises over time, so it leaks future rows and must not be used.
   - A per-row LayerNorm in the channels-first layout costs about 2x.
   - Prefer no norm (plus weight norm), or normalise only at the input and output. Unnormalised residual stacks risk fp16 activation overflow.
2. **Transformer caches.** Carrying each layer's last W keys and values matches the full-sequence result exactly (6.9e-7). Only the gradient is cut at chunk edges, as in TBPTT.
   - I hit a bug at sequence start: the zero-filled "previous block" must be masked out. Before the fix the output was off by up to 0.355; after it, 0.0.
   - Block-local attention needs the chunk length to be a multiple of W. With W > T use the banded mask.
   - Flash attention is not in this Windows build (`is_flash_attention_available()` returns False). The memory-efficient kernel with a boolean mask works.
3. **minGRU.** The log-space scan must run in fp32 and the hidden state must stay positive. Its relative error against an fp64 step-by-step recurrence grows with length: 9.0e-5 at 1000 rows, 5.1e-4 at 4096 rows. Chunked with carried state vs full differs by 9.3e-5. Keep chunks ≤ ~2k rows.
4. **Mamba-2-style scan.** Carrying the state across chunks is exact (7.7e-7), but in plain PyTorch it costs about 4.5x GRU-128. The real Mamba kernels are not available.
5. **`torch.compile` is broken in this venv.** The venv has triton 3.8.0, which doesn't match torch 2.6 (`ImportError: cannot import name 'AttrsDescriptor'`). MEMORY: fixing it needs triton-windows 3.2.x, which is a venv change I did not make. Without it there is no fusion for the TCN, minGRU or loss elementwise work.
6. **Faster models gain less than these tables suggest.** The fixed per-chunk costs (~0.3–0.5 s/batch) already roughly equal the GRU-128 model's own time. Longer chunks for the parallel models (2048–4096 rows) halve the optimizer steps and syncs, but that changes the training dynamics.

**Inference cost context (HYPOTHESIS: hand-counted multiply-adds per row, not measured)**

| Model | MACs per row | Relative to current |
|---|---|---|
| 2-layer highway GRU-128 (current) | ~0.31M | 1x |
| TCN 64 ch, kernel 2, 10 layers | ~0.15M | ~0.5x |
| TCN 128 ch, kernel 2, 10 layers | ~0.53M | ~1.7x |
| Transformer 2 layers, W=256 | ~0.57M | ~1.8x |
| Transformer 2 layers, W=1024 | ~0.96M | ~3x |

These should be compared against the ~50–60 µs/row budget, where one C GRU-128 takes about 12–15 µs/row.

Nothing was written under `D:\wnn_connectome_starterpack`, nothing was installed, and no GPU process of mine is still running.

Files are in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\`:
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\archs.py` — all model definitions
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\bench.py` — main benchmark
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\bench2.py` — GRU hidden-size sweep and real-loop replay
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\bench3.py` — loss and sync split
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\checks.py` — chunk-boundary checks
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\tc_test.py` — `torch.compile` test
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_train\results.jsonl` — raw results, 60 lines. The first `tr2_local256` entry predates the sequence-start mask fix; the corrected value is 0.51 s.