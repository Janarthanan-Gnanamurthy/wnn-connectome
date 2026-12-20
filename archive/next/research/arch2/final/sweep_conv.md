# Conv/TCN research ("conv"): convolutions will not close the +0.018 gap as the deployed model, but they are the right tool for the look-ahead teacher and the losses built around it

**Bottom line**
- **Replacing the GRU with a TCN is a low-prior bet.**
  - jy447 tested TCN, WaveNet, Inception and deformable-conv students: "−0.006 to +0.0002 as a student; the one place convolution helped is the teacher's future-window reader" (SOURCE, jy447 notes §7.3).
  - Our GRU uses only about 300 rows of context (MEASURED, reports3/arch.md). So a TCN with a receptive field of 512–1024 rows sees everything the GRU uses, and there is no memory gap for a TCN to fill.
- **Streaming conv layers cost the same as GRU layers on the platform.** With per-layer ring buffers ("fast WaveNet" caching), each row costs the sum over layers of k·C_in·C_out matrix-vector products, independent of the receptive field. That is the same kind of work as a GRU step, so convs buy no inference speed per unit of capacity. The C engine can run them, but the budget gains nothing.
- **A TCN plus small GRU will not train 3–5x faster here** (HYPOTHESIS built on MEASURED numbers).
  - The plain GRU 2×128 already runs at 0.52–0.63 s per 32-sequence batch, about 3.4 min/epoch.
  - The data loader's floor is about 0.3–0.6 s per batch.
  - Our slow runs are slow because of the highway/stream extras and width: multiscale highway 2×128 at 0.98–1.19 s/batch, highway H192 at 2.11–2.15 s/batch. Recurrence itself is not the problem.
  - The 2–3x speed lever is **segment-parallel truncated backprop for the GRU itself** (design G), plus fusing the non-recurrent ops. Convs are not that lever.
- **Where convs do pay off:**
  1. A bounded-look-ahead reader that trains together with the student in one run (design DM, "dual-mode").
  2. A fully convolutional teacher so that 5-fold cross-fitting is cheap (design F′).
  3. Two cheap probes: short depthwise "Canon-style" conv inserts (design A) and a parallel TCN branch (design C).

## 1. Evidence

**Measured this session** (no GPU work; I am not a feasibility agent, so all speed figures below are estimates or come from logs):
- **Single-thread parquet read** (`SeqReader.read`):
  - Cold random reads: median 12.2 ms per sequence, but 0.87 s per 32 sequences because of I/O stalls.
  - Warm reads: 9.8 ms median, 0.31 s per 32.
  - An earlier random batch: 50–71 ms per sequence.
  - The `fastrun.py` docstring gives about 1.75 s/batch for the stock loader and about 0.6 s/batch with 6 threads (SOURCE: local file).
- **Run logs** (382 batches per epoch, batch 32):

| Run | s/batch | min/epoch |
|---|---|---|
| m3 plain 2×128 raw, uncontended | 0.52–0.63 | about 3.4 |
| m3 under contention | 1.0–2.3 | — |
| m2 multiscale highway 2×128 | 0.98–1.19 | about 6.7 |
| m1 highway H192 | 2.11–2.15 | about 13.6 |

**Literature (SOURCE unless marked):**
- **TCN** (Bai, Kolter, Koltun 2018, https://arxiv.org/abs/1803.01271):
  - Each layer adds (k−1)·d rows of history.
  - "TCNs need to take in the raw sequence up to the effective history length."
  - A TCN "may perform poorly for not having a sufficiently large receptive field."
  - The GRU beat the TCN on the adding problem (5.3e-5 vs 5.8e-5).
- **Fast WaveNet** (https://arxiv.org/abs/1611.09482, https://arxiv.org/abs/1704.06001; search snippets): caching per-layer states turns generation cost from O(2^L) into O(L), with up to 21x speedup for WaveNet.
- **Streaming conv caches** in speech recognition and keyword spotting:
  - Rybakov et al. 2020 (https://arxiv.org/abs/2005.06720) converts non-streaming models into streaming ones with state buffers.
  - The cache-aware Conformer (https://arxiv.org/html/2312.17279v3) gives identical outputs offline and streaming. It notes that 1×1 convolutions need no context.
- **DeepLOB** (https://ar5iv.arxiv.org/html/1808.03668):
  - Its first conv is 1×2 with stride 1×2, which "summarises information between price and volume {p(i),v(i)} at each order book level". The stride exists so that {v(i),p(i+1)} do not share parameters.
  - It continues with a 1×10 conv, Inception (1×1→3×1/5×1 plus max-pool), and an LSTM with 64 units; about 60k parameters.
  - The filter counts of 32 and 4×1 temporal convs come from the code (MEMORY).
- **LOBCAST** (https://arxiv.org/html/2308.01915v2), F1 on reproduced FI-2010 → LOB-2021/LOB-2022 data:
  - DeepLOB 71.4 → 59.5 / 59.5 (it claimed 78.9).
  - TransLOB 59.4 → 57.7 / 50.4 (it claimed 87.3).
  - BiN-CTABL, with 11k parameters, was the most robust.
  - "All models exhibit a significant performance drop when exposed to new data."
- **TransLOB** (https://arxiv.org/abs/2003.00130): dilated causal convs with k=2 and d=1,2,4,8,16, followed by a Transformer, over 100 events.
- **HLOB** (https://arxiv.org/abs/2405.18938): a homological-conv / information-filtering-network structure over book levels. A secondary summary says its gains are largest at short horizons and for large-tick stocks (not verified).
- **FastBiNLOB** (https://arxiv.org/abs/2606.25986, June 2026; abstract only): a "dense, axis-separable LOB mixer" on FI-2010, which is not our setting.
- **CLDNN** (Sainath et al. 2015, conv front end + LSTM + DNN): 4–6% relative WER over LSTM (search snippet). This is the classic precedent for a conv front end feeding a recurrent network.
- **Canon layers** (https://arxiv.org/abs/2512.17351, NeurIPS 2025): short causal mixing of neighbouring tokens lifts weak sequence models. Mamba and Griffin also put a width-4 causal conv before the recurrence (MEMORY).
- **Competitions** (no conv/TCN winner found):
  - Jane Street 2024–25: the 2nd place reproduction is "same-timestamp asset attention with causal temporal GRUs" plus online updates (https://github.com/cweill/jane-street-causal-forecasting). The 8th place base model is a "time-series GRU" (Kaggle writeup snippet). I could not find the 1st-place writeup.
  - Prior Wunder RNN challenge: a GRU 2-layer ensemble, cross-validated 0.3922 against leaderboard #1 0.3920 (https://huggingface.co/msrishav/wunder-rnn-gru-ensemble). The 5th-place Predictorium entry used RNN ensembles (LinkedIn snippet).
  - Optiver 2023: no writeup found.
- **Crypto LOB TCN** (https://arxiv.org/abs/2010.01241): the TCN was chosen for training speed, with no recurrent baseline reported.
- **ParaRNN** (https://arxiv.org/abs/2510.21450): Newton-based parallel training of nonlinear RNNs, "up to 665x" (search snippet). It needs a modified cell; for our scale this is MEMORY/HYPOTHESIS only.

**Data-specific reasoning (HYPOTHESIS):**
- DeepLOB, HLOB and axial convs encode a book-adjacency prior. Our columns are index ≠ depth, quantile-encoded, with bid and ask interleaved. With 212M rows, a dense Linear(336→128) already contains any spatial conv, so parameter sharing buys nothing.
- jy447 found column, channel, VSN, SE and Mixer fronts ≈ 0 (Hire-MLP +0.0005 in the package).
- Spatial LOB convs are rejected.

## 2. Streaming cost (arithmetic in `macs.py`)

**How the cost is calculated:**
- A gated layer computes y_t = tanh(W_a·[x_t, x_{t−d}, …]) ⊙ σ(W_b·[…]), followed by a 1×1 output layer.
- Cost per row is k·C·2C + C·C_out. Each layer keeps a ring buffer of (k−1)·d·C floats.
- Units are scaled by MACs from the current model (313k MACs ≈ 0.32 units in fp16 C). Check: H192 comes out at 0.68 units, close to the arch report's 0.65–0.72.

| Design | MACs/row | Units (≈) | Receptive field (rows) | Ring buffer (floats) |
|---|---|---|---|---|
| Current highway 2×128 | 313k | 0.32 | – | 0 |
| A1: current + 3 depthwise k=4 inserts | 315k | 0.32 | – | 1,152 |
| A2: A1 + learned dilated FIR front (d=1…64) | 388k | 0.40 | 65 | 8,320 |
| B: TCN 64×6 (k=2, d=1…32) + GRU-128 | 226k | 0.23 | 64 + GRU | 4,032 |
| C: current + parallel TCN 64×8 (d=1…128) branch | 489k | 0.50 | 256 + GRU | 16,320 |
| D: pure TCN 64×18 (2 stacks d=1…256) | 468k | 0.48 | 1023 | 65,408 |
| D′: TCN 96, k=3, ×8 (d=1…128) | 628k | 0.64 | 511 | 48,960 |
| E: strided s=4, GRU 2×256 + per-row conv | 309k avg | 0.32 | – | 384 |
| F: future reader (training only) | 125k | 0 at inference | 26 ahead | – |

All of these fit the 1.3–1.4 unit budget. Inference speed does not separate the designs; expected accuracy does.

## 3. Training speed

**Where the time goes (HYPOTHESIS from MEASURED logs):**
- Plain 2×128 at about 0.53 s/batch is already near the loader floor of about 0.3–0.6 s/batch.
- The highway/stream recipe adds about 0.4–0.6 s/batch.
- H192 adds about 1.6 s/batch on top of plain.

**Estimates per design (not benchmarked):**
- **Pure TCN (D):** about 1.4M MACs per row for forward plus backward, which is about 1.8 TFLOP and about 35 GB of activation traffic per batch. That is 0.3–0.5 s/batch, about 2–3.5 min/epoch. It is loader-bound: 2–3x faster than highway H128, but no faster than the plain GRU.
- **Hybrid B:** about 0.4–0.7 s/batch, 2.5–4.5 min/epoch, which is 1.5–2.5x faster than highway H128.
- **Fully parallel future-reader teacher:** about 2–4 min/epoch, against 7–10 min for a GRU-trunk teacher.
- **Segment-parallel GRU (design G):** 2–3x faster for H192 and wider. Its gain is capped by the loader unless an uint8/fp16 shard cache is built. Fp16 is risky: price columns have 18–20 closely spaced codes, so check that distinct values survive. D: has 94 GB free.
- **Fusing non-recurrent ops** (`torch.compile`; Triton on Windows is a risk): perhaps 1.3–2x on the highway recipe.

## 4. Ranked candidates

**1. DM: dual-mode student plus conv look-ahead teacher in one run** (architecture and loss together)
- **Design:**
  - Trunk: the current highway 2×128 (or H192).
  - Student head on h_t.
  - Teacher branch: rows t+1..t+25 as [x, dx] (224) → Linear 64 → 5 gated residual convs (k=2, d=1,2,4,8,10, anti-causal, receptive field 26) → zero-initialised Linear 64→128 added to stop-grad(h_t) → separate teacher head.
  - Loss = trainy(S, y) + trainy(T, y) + λ·Σ|clip y|·(S − sg(T))², with λ ramped 0→0.5 over epoch 1.
  - Variant (a) lets the teacher's gradient reach the trunk.
- **Cost:** about +15–25% training time; 0 inference units (the branch is dropped).
- **Why convs here:** a hard limit on how far ahead the teacher sees. The K=25 conv teacher is the one place convs won for jy447, and a teacher that sees more makes a worse student.
- **Expected:** 0 to +0.005 on H (low confidence, HYPOTHESIS).
- **Risks:** the teacher is undertrained early; a co-evolving teacher may give noisier labels than a converged one. This complements plan E4.2, it does not replace it.
- **Pilot:** a 2-epoch pair against control, same seed.
  - Sanity check: the teacher head must reach ≥ 0.76 WP on H.
  - GO if the student gains ≥ +0.002 both with and without 1652.

**2. F′: fully convolutional teacher for cheap cross-fitting and K sweeps**
- **Design:** causal TCN C=128, k=3, d=1…128 (8 gated layers, receptive field 511, which covers the measured 300-row memory) plus reader F. About 1.2M MACs/row, training only.
- **Speed:** about 2–4 min/epoch against 7–10, so 5 folds × K ∈ {25, 50} becomes affordable.
- **Risk:** a weaker causal half gives biased labels. The tower-property argument only holds approximately because the receptive field is finite.
- **Pilot:** 2 epochs on train only. Its H WP must be within 0.01 of the GRU-trunk LA25 teacher from E4.2. Otherwise drop it.

**3. G: segment-parallel truncated backprop** (not a conv design, but the answer to "how do we speed up training")
- **Design:** split each 20k sequence into 4 streams of 5k rows, each with 512 rows of burn-in (no loss). Run B=128 streams with chunk 250.
- This keeps rows per optimiser step and steps per epoch identical to now, with 4x fewer sequential GRU steps.
- **Speed:** about 2–3x for H192 (HYPOTHESIS). Score should be neutral by construction.
- **Risk:** the gradient is truncated at 250 rows instead of 1000 (memory is ≈ 300 rows), plus the burn-in mismatch.
- **Pilot:**
  1. Feasibility agent, random data: s/batch for S=1 vs S=4 with H128 and H192, plus a torch.profiler split of GRU vs non-GRU time.
  2. A 1–2 epoch H128 pair: accept if |ΔH| ≤ 0.001 and speed ≥ 2x.

**4. A: Canon-style short convs**
- **A1:** depthwise causal k=4 conv (with a residual) after input_proj and after each GRU block. Adds about 1.5k MACs; 0.32 units.
- **A2:** additionally replace the fixed [dx, x−EMA] features with learned depthwise taps on the raw 112 inputs at d=1,2,4…64 → Linear 896→128. 0.40 units.
- **Expected:** 0 to +0.0015.
  - Against: dx is already a fixed filter; jy447's fronts gave ≈ 0 to +0.0005; arch's lag probes were ≤ 0.
- **Pilot:** a 2-epoch pair of A1. GO if ≥ +0.0015 without 1652.

**5. C: GRU trunk with a parallel TCN branch (receptive field 256) concatenated into the head**
- 0.50 units; +15–25% training time.
- **Expected:** single model 0 to +0.0015; as a structurally different member, a blend gain of +0.001 to +0.002. It resembles jy447's fusion member, which gave +0.00167 public.
- **Pilot:** a 3-epoch run. Keep if the single model gains ≥ +0.001, or if its prediction correlation with the current model is ≤ 0.985 and the blend gains ≥ +0.0015.

**6. B / D: TCN-first or pure TCN**
- B (0.23 units) and D (0.48 units).
- **Expected:** B −0.004 to +0.001 (jy447: 2 GRU layers beat 1 by +0.003); D −0.006 to 0 (SOURCE).
- **Use:** only as a fast proxy or diversity member.
- **Pilot:** a 3-epoch D run. Use D as a screening proxy only if it ranks 2 known label/loss variants the same way the GRU does.

**7. E: strided multi-rate GRU** (GRU every 4 rows, per-row conv path to the head)
- Trains up to about 4x fewer GRU steps.
- **Risk:** it lags quote-change rows, like the event-time designs that lost −0.008 to −0.027. Do not pursue.

**Rejected:** DeepLOB, TransLOB, HLOB and axial spatial convs (wrong locality prior; LOBCAST shows weak generalisation); an Inception/TCN student as a lever; QRNN/SRU conv-recurrence (jy447: linear recurrences lose).

## Files

- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\conv\macs.py` computes MACs, receptive fields and ring-buffer sizes.
- `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\conv\readtime.py` and `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\conv\readtime2.py` time parquet reads.

Nothing under `D:\wnn_connectome_starterpack` was modified, and nothing was trained.

Sources:
- [TCN, Bai et al. 2018](https://arxiv.org/abs/1803.01271)
- [Fast WaveNet](https://arxiv.org/abs/1611.09482)
- [Fast generation for convolutional autoregressive models](https://arxiv.org/abs/1704.06001)
- [DeepLOB](https://ar5iv.arxiv.org/html/1808.03668)
- [LOBCAST](https://arxiv.org/html/2308.01915v2)
- [TransLOB](https://arxiv.org/abs/2003.00130)
- [HLOB](https://arxiv.org/abs/2405.18938)
- [Briola et al., microstructural guide](https://arxiv.org/abs/2403.09267)
- [FastBiNLOB](https://arxiv.org/abs/2606.25986)
- [Crypto LOB TCN](https://arxiv.org/abs/2010.01241)
- [Jane Street 2nd place reproduction](https://github.com/cweill/jane-street-causal-forecasting)
- [Jane Street 8th place writeup](https://www.kaggle.com/c/jane-street-real-time-market-data-forecasting/writeups/evgeniia-grigoreva-private-lb-8th-solution)
- [Wunder RNN GRU ensemble](https://huggingface.co/msrishav/wunder-rnn-gru-ensemble)
- [Streaming keyword spotting](https://arxiv.org/abs/2005.06720)
- [Stateful Conformer cache](https://arxiv.org/html/2312.17279v3)
- [CLDNN](https://research.google/pubs/convolutional-long-short-term-memory-fully-connected-deep-neural-networks/)
- [ParaRNN](https://arxiv.org/abs/2510.21450)
- [Canon layers](https://arxiv.org/abs/2512.17351)
- [jy447 notes](https://jy447.github.io/2026/10/24/alfa-connectome-notes/)