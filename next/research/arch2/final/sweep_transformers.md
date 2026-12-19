Transformer-family models will not get us the next +0.01. The evidence points to a tie at best. The one attention experiment worth GPU time is a GRU with a small local-attention block added, run as a warm-started paired pilot of about 40 GPU-minutes. Every other design in the family should get no GPU time, and a TCN will not speed anything up.

**Why jy447's Transformer only tied, and why most designs will too**
1. **The inputs, not the model, set the limit.**
   - jy447 (SOURCE, https://jy447.github.io/2026/10/24/alfa-connectome-notes/): "A model run backwards over the sequence scores 0.99". The error is "runs of same-direction errors", the error of one 50-row stretch "correlates 0.72 with the previous stretch's", and nothing visible predicts the next stretch (|r| ≤ 0.03).
   - Coarse-class direction AUC is 0.799–0.800 in every model (MEASURED, arch.md). That matches the published queue-imbalance ceiling for large-tick stocks, "0.752–0.805" (Gould & Bonart, arXiv 1512.03492, as quoted in external.md).
2. **The useful context is short, and the GRU already covers it.**
   - MEASURED (arch.md): window WP is 0.6894 at 300 rows of context and 0.6896 with full history.
   - SOURCE (jy447): the model "uses about the last 500 rows, and wiping older memory costs nothing".
   - Attention's strengths are long context, exact recall and parallel training. None of them is our bottleneck.
3. **The task needs nonlinear state tracking.**
   - SOURCE: Merrill et al. (https://arxiv.org/abs/2404.08819) put Transformers and SSMs in TC0, unable to do permutation composition.
   - SOURCE: Grazzi et al. (https://arxiv.org/abs/2411.12537): "Both Transformers and LRNNs struggle to perform state-tracking", while nonlinear RNNs handle parity.
   - SOURCE (jy447): linear recurrences "cannot switch regimes"; they lost −0.007 (minGRU) to −0.052 (linear Transformer).
   - HYPOTHESIS: the latent states here (1- vs 2-tick spread, whether F has settled, which episode we are in) behave like a hidden-Markov filter. A recursive nonlinear update fits that naturally; attention has to re-derive the state from the window every row.
4. **The CPU budget forces tiny Transformers.**
   - SOURCE (jy447): the 2×64 Transformer student "ties the GRU as a student at 2.5× the inference cost".
   - HYPOTHESIS: with a KV cache, a 2×64, W=512 model costs about 255k MACs/row (my estimate), so their 2.5× probably came from window length or implementation, not from attention itself.
5. **Low signal, and train and valid come from different market regimes (separation AUC 0.993).** Published order-book results favour recurrence:
   - Bilokon & Qiu (SOURCE, https://arxiv.org/abs/2309.11400): LSTMs "show better and more robust performance on difference sequence prediction"; the Transformer "only has the limited advantage in absolute price sequence prediction".
   - LOBCAST (SOURCE, https://arxiv.org/html/2308.01915v2), F1 scores:

     | Model | FI-2010 claimed | FI-2010 reproduced | LOB-2021 | LOB-2022 |
     |---|---|---|---|---|
     | TransLOB | 87.3 | 59.4 | 57.7 | 50.4 |
     | DeepLOB (CNN+LSTM) | 78.9 | 71.4 | 59.5 | 59.5 |

     "all models exhibit a significant performance drop when exposed to new data".
   - TLOB (SOURCE, https://arxiv.org/html/2502.15757v3): +3.7 F1 on FI-2010, which is classification on an easy benchmark.
6. **Closest public competition analogue (Jane Street 2024, also row-by-row with carried state).** Top solutions are GRUs.
   - 8th place, per a search snippet of the Kaggle write-up (the page is rendered by JavaScript, so I could not read it): "MLPs, time-series transformers, and cross-symbol attention did not help".
   - The Patrick Yam solution (the reproduction repo, https://github.com/cweill/jane-street-causal-forecasting, calls it 2nd place) uses causal GRUs over time, with attention only across assets at the same timestamp. We have no cross-section to attend over, and jy447's cross-attention to i1 was about 0.
   - I found no published Optiver Trading at the Close 1st-place architecture.

**Why the forecasting Transformers don't fit**
- **Informer** (SOURCE, https://arxiv.org/abs/2012.07436): ProbSparse attention and distilling cut cost for long inputs, and the generative decoder forecasts a long horizon "at one forward operation".
  - With one query per row and a KV cache there is nothing for ProbSparse to select.
  - Distilling (stride-2 pooling) breaks per-row incremental updates.
  - Once made streaming, it is just a causal Transformer.
- **Long-horizon forecasting Transformers in general:** a one-layer linear model "outperforms existing sophisticated Transformer-based LTSF models in all cases" across nine datasets (SOURCE, https://arxiv.org/abs/2205.13504).
- **Autoformer, FEDformer, TimesNet** (MEMORY): built around periodicity and Fourier decomposition. Our data is event-driven with no row-scale periods, and the trend/seasonal split is already our x−EMA features.
- **PatchTST** (SOURCE, https://arxiv.org/abs/2211.14730):
  - Channel independence would throw away the bid/ask/volume interactions that carry the signal (zeroing i0's volume block costs −0.039, per jy447).
  - Patches either go stale between patch boundaries or must be recomputed every row.
- **iTransformer** (SOURCE, https://arxiv.org/abs/2310.06625): recomputing 112 variate tokens every row costs about 14.9M MACs, roughly 48× our model. jy447's iTransformer teacher did not help.
- **TFT** (SOURCE, https://arxiv.org/abs/1912.09363): "recurrent layers for local processing and interpretable self-attention layers" is essentially our GRU plus attention over its states. jy447 got about 0 from variable selection and ±0.0015 from attention over GRU states.
- **Transformer-XL** (SOURCE, https://arxiv.org/abs/1901.02860): its segment recurrence is simply how to train any windowed model in our truncated-backprop loop, by carrying detached KV caches. It is not a separate candidate.
- **Compressive and Memorizing Transformers** (MEMORY): they solve long-range recall, which our measurements say carries no information here. Cumulative-mean and slow-EMA probes gave −0.0036 to +0.0008.
- **Linear attention, RetNet, RWKV, Mamba, Hawk/Griffin:** O(d²) per step, about the same cost as a GRU. jy447 found all of them worse.
  - Griffin's recurrence (RG-LRU) is linear and diagonal in h, and its gates do not depend on h_{t−1} (SOURCE, https://arxiv.org/html/2402.19427).
  - Variants with negative eigenvalues restore parity, but could at best match a GRU we already run cheaply.

**TCN for speed: no.**
- In streaming mode a dilated TCN with ring buffers costs about Σ k·C² per row per layer (SOURCE: Fast WaveNet caching gives O(L) per step, https://arxiv.org/abs/1611.09482). Covering 300–500 rows needs about 9 layers: 210k MACs at 64 channels, 453k at 96.
- jy447's TCN students scored −0.006 to +0.0002 (SOURCE).
- Speed is no longer the constraint: a C GRU-128 member is 0.31 units against a 1.3–1.4 unit budget. Training is not the bottleneck either, at 6–10 min per epoch.
- Convolution belongs only in the look-ahead teacher's future reader, which was jy447's best teacher.

**Candidates, ranked.** MAC counts are per row, computed analytically; the current model is 313k MACs. "Units" assume the same efficiency per MAC as the measured 0.31-unit GRU. Expected gains are HYPOTHESIS.

| Rank | Design | Sizes | MACs/row (×current, units) | Expected H gain | Main risks |
|---|---|---|---|---|---|
| 1 | GRU + local attention hybrid ("GRU-LA") | Highway GRU 128 → pre-LN local attention block (4 query heads × 32, one shared KV head × 32, window 64 rows + 16 event slots + 1 sink, zero-initialised output) → Highway GRU 128 → head | 375k (1.20×, about 0.37 u); 396k with W=128 and 32 events | +0.000 to +0.002 (median about +0.0005; P(≥ +0.002) about 15%) | Covered below |
| 2 | "GRU-former": Transformer block layout with a GRU in place of attention | 3 × [pre-LN → GRU 128 → residual; pre-LN → gated MLP 128→256→128 → residual], LayerNorm or DyT | 641k (2.05×, about 0.63 u); 445k with 2 blocks | +0.000 to +0.002 | Not attention; depth instability; about 1.5× training time |
| 3 | Pure sliding-window Transformer member | 4 layers, d 96, 4 heads × 24, one shared KV head, window 128 + sink, ALiBi, gated MLP 256, trained with KV caches carried across chunks | 525k (1.67×, about 0.52 u) | Alone −0.005 to 0; in a blend +0 to +0.001 | jy447: "the Transformer adds no diversity" |
| 4 | Attention look-ahead teacher (training only) | Bidirectional attention over rows t−64..t+25 | 0 at inference | Only if the conv teacher's student fails | jy447: most accurate teacher (0.8396 vs 0.8354) but a worse student |

Notes on rank 1:
- **How the 16 event slots work:** keys and values are appended only on i0 quote-change rows or rows with the a6 change marker. Row age gets an ALiBi distance bias; event age gets a learned bias per head.
- **Why it might help:** jy447 reports F "is settled within about 8–16 quote changes" (SOURCE). Exact recall of the last 16 quote events (price ladder and trades) could sharpen the discrete coarse shapes (u, d, n) that a 128-wide GRU has to compress. It also keeps the nonlinear recurrence that theory and jy447 say is essential, as in Griffin's 2:1 pattern but with a GRU instead of RG-LRU.
- **Evidence against:**
  - MEASURED (arch.md probe B): h at the last change −0.0009 to +0.0002; h from 32 rows earlier −0.0011 to 0; fixed-weight averages of h, which are what attention reduces to without content-based weights, ≤ +0.0013.
  - SOURCE (jy447): attention over GRU states "within ±0.0015".
  - Only content-based retrieval between the GRU blocks is untested.
- **Risks:**
  - Mismatch between training and streaming inference unless the caches are carried through truncated backprop exactly as at inference.
  - jy447 found that any normalisation across time inside a chunk leaks the future (a "fake 0.741"); the mask must be strictly j ≤ t.
  - Event detection in C must match the Python exactly.
- **C port (if it passes):** about 80 lines; the KV cache is 16 KB, small enough to stay in L1 cache.

Notes on rank 2: jy447's 4-layer residual GRU stack with DyT gave +0.0007 but ran at "126 µs per row, too slow to submit" in their numba kernels (SOURCE). Our C engine should make it affordable at roughly 25–30 µs (HYPOTHESIS). The residual-plus-gated-MLP block layout is the transferable part of Hawk, Griffin and xLSTM.

**Training attention on 20k-row sequences in 8 GB: feasible.**
- Keep the current loop (20 chunks × 1000 rows). Carry each layer's last W keys and values plus the event cache as detached state, the same way the GRU hidden state is carried. Queries attend to the cache plus the chunk under a band mask (row t sees rows t−W..t, events by rank) and a sink slot (StreamingLLM: keeping the initial-token states alongside the recent window "will largely recover the performance of window attention", https://arxiv.org/abs/2309.17453). This reproduces streaming inference exactly.
- MEASURED (venv torch 2.6.0+cu124): the FlashAttention SDPA kernel fails with "No available kernel"; the memory-efficient SDPA kernel works, so masked attention runs on it. Triton 3.8.0 is installed but FlexAttention is untested.
- Even if the score matrix were materialised, batch 32 × 4 heads × 1000 × 1081 in fp16 is about 277 MB per layer.
- Throughput: about 3× the forward MACs per row, so epochs should land near the GRU's (HYPOTHESIS). No big training-speed gain.

**Cheapest decisive pilot: about 40 GPU-minutes plus about 150 lines of PyTorch, no C work.** It decides rank 1 and, by extension, rank 3.
1. **Build.** Add the local attention block between ckbest's two GRU blocks, with its output projection zero-initialised so the model starts exactly as ckbest. New code goes only in `D:\wnn_connectome_starterpack\next\research\arch2\transformers\`.
2. **Two paired arms, both warm-started from ckbest's EMA weights.**
   - Arm T: attention on.
   - Arm C: the same code with attention gated off.
   - Same seed, same data order, 1 epoch, cosine LR 1e-4 for the trunk and 1e-3 for the new parameters, EMA 0.999.
   - Pairing removes the roughly 0.002 seed noise of comparing two fresh runs.
3. **Score.** H weighted Pearson T − C with a paired bootstrap, with and without sequence 1652, plus coarse WP.
4. **Go** only if the gain is ≥ +0.002, ≥ +0.0015 without 1652, and coarse WP rises. Then do a from-scratch 5-epoch run and the C port.
5. **Kill otherwise.** Drop all Transformer-family students, ranks 1 and 3 included.
6. **Optional 20-minute pre-check:** freeze the trunk and train only an attention readout over the last 64 top-layer states plus 16 event slots, then the head, on R, against a head-only control. If that gives under +0.001, the end-to-end pilot is unlikely to pass.

For this data, attention earns its place only as the look-ahead teacher's future reader on the label side, and jy447 found convolution better there. The label and loss levers in plan.md R1 remain where the measured gains are.

The MAC calculator is at `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\transformers\macs.py`. Nothing was trained or saved, and nothing under `D:\wnn_connectome_starterpack` was changed.

Other sources: Emformer (SOURCE, https://arxiv.org/abs/2010.10759) shows streaming Transformers can beat LSTMs, "relative WER reduction" of about 9% and 16% at the same latency, but in high-signal speech rather than low-signal markets. TransLOB abstract: https://arxiv.org/abs/2003.00130. Griffin abstract: https://arxiv.org/abs/2402.19427.