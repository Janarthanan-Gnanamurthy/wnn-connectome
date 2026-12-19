I measured per-row streaming cost in C for every candidate block family. At d ≤ 128 and windows ≤ 1024, every 1–2 layer design fits the 45-min budget on its own and alongside a GRU-128, as long as fp16 weights are used once the working set passes about 1.5 MB. Only three configurations miss: 2-layer d128 attention with W=1024 and an fp32 KV cache, attention with W=4096, and Informer as published. Inference speed is no longer the binding constraint; the binding constraints are the L2 working set and long attention windows.

**Setup (MEASURED).** gcc 16.2 (MSYS2), `-O3 -march=native -ffp-contract=off` (same flags as engine2). One thread, pinned to P-core LP2 at high priority, random fp32/fp16 weights, random inputs. Each model is the full stack: the current 336-dim stem (LN, Linear) → blocks → LN → 128→64→2 head, with state carried across rows. Matrix kernels are engine2's tile matvec. Each config was timed two ways:
- **Pure-C:** a 4000-row loop inside C, after 2100 warm-up rows.
- **Harness:** the real scorer loop (`DataPoint` + `predict` + np.copyto + one ctypes step + output copy), interleaved with the vanilla ONNX baseline.

The ratio is harness ÷ baseline, the median of 3 full-speed reps; the baseline ran at 56.1–59.7 µs/row. In reps 4–5 the whole laptop slowed about 2.3× (baseline 120–144 µs), but ratios moved only about ±5%. Platform minutes = 9.4 + 24 × ratio. The 45-min budget means ratio ≤ 1.48; 40 min means ratio ≤ 1.27.

**Calibration caveat (MEASURED + HYPOTHESIS).** This harness measures engine2 itself (random 2×128 weights) at ratio 0.370 for fp32 and 0.341 for fp16, not the brief's 0.31. If the 16m51s platform run used engine2, the slope implied by my method is about 20–22 min per unit, not 24. So the minutes below are conservative, by about 1.5 min near 0.37 and up to about 6 min near the 45-min edge.

### Fixed costs and rules of thumb (MEASURED)
- **Overhead per row:**
  - The harness with a null C step costs 3.9–4.1 µs/row (0.072 units): 2.5 µs is `DataPoint` plus scorer checks, 0.45 the ctypes call, 0.46 np.copyto, 0.33 the output copy.
  - Stem + head alone: 2.0 µs pure-C, ratio 0.111 (12.1 min).
- **Pure-C loops understate the cost of big models.** Harness minus pure-C is 4.3–4.6 µs while weights plus state stay under about 1.3 MB. It rises to 6–17 µs at 1.5–2.6 MB, because Python code between rows evicts L2. Example: d128 attention, W1024, 1 layer, fp32 weights and KV: pure-C 24.8 µs, harness 39.4 µs. Use the harness numbers.
- **Cost is set by bytes read per row, not MACs.**
  - In L2: about 9–14 µs per MB of weights plus KV cache read each row.
  - Past the 2 MB P-core L2: about 25 µs/MB. Example: gated TCN c128 RF256 with fp32 weights is 3.37 MB and takes 85.2 µs.
  - Exponentials matter: Mamba-1's 4096 exp per layer make two layers cost 18.8 µs, against 13.3 µs for Mamba-2 (scalar decay per head) at similar weight size.
- **fp16 weights:** 15–20% slower when the fp32 working set fits in L2 (F16C conversion), but 1.4–2.4× faster when fp32 would spill. Examples: gated TCN c128 85→36 µs; 2-layer d128 attention W256 39→27 µs. For any model paired with a GRU, fp16 always won.
- **FTZ/DAZ is mandatory for attention.** ALiBi and softmax tails produce subnormals. Without it, d128 W1024 1-layer attention costs 52 µs instead of 27, and the GRU + W1024 attention hybrid 84 instead of 64. The engine should save and restore MXCSR around each step. GRU, LRU and Mamba were unaffected.
- **Memory footprint:**
  - KV cache per layer = 2·W·d·(4 or 2) bytes: d128 W256 = 0.27 MB fp32; W1024 = 1.07 MB fp32 / 0.54 MB fp16; W4096 = 4.3 / 2.2 MB. MQA (one shared K/V head) divides this by 4.
  - TCN ring buffers ≈ (k−1)(2^L)·C·4 bytes: c64 RF1024 = 0.27 MB; c128 RF1024 = 0.53 MB.
  - Recurrent state is tiny: Mamba-1 N16 = 16 KB per layer; GRU and LRU about 1 KB.

### Results: best precision, alone, and in one call with a GRU128×2 (MEASURED; the "+ GRU" column is the better of fp32/fp16 pairs)

| Config | pure-C µs | ratio | min alone | min + GRU128×2 |
|---|---|---|---|---|
| (a) engine2 GRU128×2 fp32 / fp16 | 14.7 / 14.9 | 0.370 / 0.341 | 18.3 / 17.6 | – |
| (a) my GRU128×2 (same kernel, vector LN) fp32 | 11.8 | 0.288 | 16.3 | – |
| (b) attention d64 W1024 1 layer | 11.5 | 0.290 | 16.4 | 22.3 |
| (b) attention d64 W1024 2 layers (fp16 KV) | 23.4 | 0.495 | 21.3 | 27.3 |
| (b) attention d128 W256 1 layer, FFN 4d | 12.4 | 0.298 | 16.6 | 23.4 (fp16) |
| (b) attention d128 W256 2 layers, FFN 4d, fp16 weights | 27.4 | 0.579 | 23.3 | 31.8 |
| (b) attention d128 W1024 1 layer, fp16 KV | 23.1 | 0.499 | 21.4 | 28.8 |
| (b) attention d128 W1024 2 layers, fp32 KV / fp16 KV (fp16 weights) | 87.7 / 50.6 | 1.738 / 1.019 | **51.1 (does not fit)** / 33.9 | 59.9 / **43.3 (tight)** |
| (b) attention d128 W1024 2 layers, MQA, fp16 KV | 45.2 | 0.880 | 30.5 | 37.2 |
| (b) attention d128 W4096 1 layer, fp16 KV | 76.3 | 1.633 | **48.6 (does not fit)** | 58.0 |
| (c) TCN plain c64 k2, RF 64 / 256 / 1024 | 3.3 / 4.0 / 4.7 | 0.135 / 0.147 / 0.160 | 12.6–13.2 | 18.2–19.3 |
| (c) TCN gated c64 k2, RF 64 / 256 / 1024 | 6.9 / 8.7 / 10.6 | 0.200 / 0.236 / 0.267 | 14.2–15.8 | 20.7–22.5 |
| (c) TCN plain c128 k2 RF1024 | 15.1 | 0.361 | 18.1 | 24.6 |
| (c) TCN gated c128, RF256 / RF1024, fp16 weights | 36.0 / 44.3 | 0.736 / 0.923 | 27.1 / 31.6 | 36.1 / 42.6 |
| (d) LRU d128 N128, 2 layers | 9.1 | 0.243 | 15.2 | 22.7 |
| (d) Mamba-1 d128 e2 N16, 1 / 2 layers | 10.4 / 18.8 | 0.262 / 0.421 | 15.7 / 19.5 | – / 26.5 |
| (d) Mamba-2 d128 e2 hd64, N16 / N64, 2 layers | 13.3 / 15.9 | 0.311 / 0.366 | 16.9 / 18.2 | 22.8 / 24.7 |
| (d) minGRU H128 ×2 / H256 ×2 | 4.5 / 9.0 | 0.157 / 0.237 | 13.2 / 15.1 | 19.9 / 21.8 |
| (e) plain TCN c64 RF256 → GRU128×2 | 14.2 | 0.337 | 17.5 | (included) |
| (e) gated TCN c64 RF256 → GRU128×2, fp16 | 23.3 | 0.498 | 21.4 | (included) |
| (e) GRU128×2 → attention W128, no FFN | 15.9 | 0.393 | 18.8 | (included) |
| (e) GRU128×2 → attention W1024, no FFN, fp16 KV, fp16 weights | 30.6 | 0.619 | 24.3 | (included) |

The full 60-config table (fp32 and fp16, pairs, MB, MACs, min–max ratio over all reps) is in `summary_table.md`.

**What fits.** Every configuration fits in 45 min alone and with a GRU128×2, except:
- 2-layer d128 W1024 attention with an fp32 KV cache;
- attention with W=4096;
- tight (40–45 min) with the GRU: 2-layer d128 W1024 attention with fp16 KV (43.3 min), gated TCN c128 RF1024 (42.6), gated TCN c128 k3 (44.4).

**TCN as a speed-up:** at inference, only 64 channels is cheaper than the GRU: 1.5–2.5× cheaper, and RF 1024 costs only 20% more than RF 256. Plain c128 costs about the same as the GRU, and gated c128 costs 2–3× more. Any TCN gain would come from parallel training, which I did not measure (HYPOTHESIS).

### Noisy hyperthread sibling (MEASURED; each run bracketed by engine2-fp32 runs, `bench_sibling2.log`)
- The sibling streaming 1 MB or 8 MB slows the reference GRU from 12.7 to 36 / 73 µs (2.9× / 5.8×). A sibling doing pure arithmetic only slows it 1.18×.
- Relative to that reference, bigger models get relatively cheaper under contention. Example: d128 W1024 1-layer attention, fp16 KV: 1.96× the reference when idle, 1.44–1.66× under streaming. fp16 builds are the most robust (engine2 fp16: 1.17× idle → 0.82×).
- The 16m51s platform run matched the quiet-laptop projection, so there is no sign of such contention there (HYPOTHESIS). I would still keep the projection at or below about 40 min because of the 60-min hard limit.

### Design implications
- **Informer is infeasible as published.**
  - SOURCE (https://arxiv.org/abs/2012.07436): the abstract states O(L log L) time and memory and a generative decoder that predicts "at one forward operation".
  - MEMORY: ProbSparse picks the top-u queries.
  - HYPOTHESIS: with one new query per row, ProbSparse saves nothing in streaming. Re-encoding a 1024-row window every row (2 layers, d128) is about 0.4 G MAC per row, roughly 8 ms per row at an optimistic 50 G MAC/s, or about 88 h for the test set. The streaming-compatible version is the causal sliding-window attention with a KV cache measured above.
- **Fast WaveNet caching:** SOURCE (https://arxiv.org/abs/1611.09482): "complexity O(2^L)" naive vs "O(L) time" with caching; my ring-buffer TCN is that scheme.
- **Event-gated slow path** (HYPOTHESIS; arithmetic on measured costs): run an expensive block and append to its KV cache only on rows where i0's quotes change (10–17% of rows).
  - The 2-layer d128 W1024 attention block (about 49 µs over the stem) would average about 5–8 µs per row.
  - Its W-slot cache would then cover 6–10× more rows of history.
  - This only holds if its weights stay in L2 between event rows. It would be an add-on to the per-row GRU, not a replacement: jy447's event-time-only designs lost 0.008–0.027.

All files are in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_infer\`:
- `blocks.c` — C step functions for all blocks (attention + KV ring with fp16 option + ALiBi, plain/gated TCN, LRU, Mamba-1/2, minGRU, GRU, projection, pairs, FTZ/DAZ)
- `fi_lib.py`, `fi_configs.py`
- `bench_main.py` → `bench_main.json`, `bench_main.csv`, `bench_main_table.txt`, `summary_table.md`
- `bench_sibling2.py` → `bench_sibling2.log`
- `ftz_test.py`, `overhead.py`, `sanity.py`

Nothing was trained, saved or submitted, and nothing under `D:\wnn_connectome_starterpack` was changed.