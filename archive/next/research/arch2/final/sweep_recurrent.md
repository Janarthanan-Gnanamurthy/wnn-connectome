# recurrent: modern recurrent and state-space architectures for the streaming per-row task

## Bottom line
- **No modern recurrent or state-space family is likely to beat the 2-layer GRU on accuracy here.** jy447 tested 13 linear-recurrence and state-space models on this exact task, and every one lost. Theory explains why: these models have no nonlinearity on the previous state, so they cannot track a switching state. Our own memory probes show the GRU uses only about 300 rows of context and finds nothing useful further back.
- **Training speed is not a reason to switch.** The "175×" parallel-scan speedups are measured against plain-PyTorch GRU loops, not cuDNN. Our H128 GRU already trains in about 3.5–4 minutes per epoch (MEASURED, see Q2).
- **The one recurrent idea jy447 did not try is a deep-transition GRU:** two nonlinear GRU updates per row on the state-to-state path. It puts depth exactly where jy447 says the task rewards it. It can be piloted with stock cuDNN by feeding each row in twice. Prior is low: +0.000 to +0.002 (HYPOTHESIS).
- Everything else ranks below that, or is rejected with evidence.

## 1. What jy447 actually tried
SOURCE: https://jy447.github.io/2026/10/24/alfa-connectome-notes/, section 7.3, read from the local copy `research2\external\jy447_notes.txt`.
- **Linear recurrence and state-space models:** "Mamba, LRU, minGRU, RWKV, RetNet, mLSTM, linear Transformer, Griffin, QRNN, SRU, Gated DeltaNet, TTT, Titans". Result: "all worse, from −0.007 (minGRU) to −0.052 (linear Transformer); the update has no nonlinearity on the previous state, so it cannot switch regimes".
- **Nonlinear gated recurrence:** "GRU, LSTM, plain RNN, IndRNN, sLSTM, CfC". Result: "GRU and LSTM best; plain RNN −0.003, IndRNN −0.014, CfC −0.019".
- **Event-time designs:** "event-clock GRU, hybrid row and event GRU, MOTR slots". Result: "−0.008 to −0.027".
- **Stacks:** "2 to 4 layers, residual, LayerNorm, DyT…". 1→2 layers gave +0.003; a 4-layer DyT stack gave +0.0007 at 126 µs/row. Deep-transition or feedback recurrence is **not** on the list.
- **Memory:** "the model uses about the last 500 rows, and wiping older memory costs nothing".
- **Caveat (HYPOTHESIS):** the post does not say which recipe each network type ran in. The smoke recipe is "a one-layer GRU of width 128 on 2,500 sequences, 1 to 3 minutes", and "of five positive smoke signals… one survived". Linear RNNs need depth: minGRU selective copying goes from 37.0 at 1 layer to 99.5 at 3 layers (SOURCE). So jy447's linear models may have been under-configured. The direction of the result is still credible, because −0.007 to −0.052 is far beyond smoke noise.

## 2. Answers to the four questions
**Q1. Long memory: no measurable benefit available.**
- **MEASURED (arch report, probe A):** restarting ckbest k rows before each window gives WP 0.6894 at k=300 and 0.6896 with full history.
- **MEASURED (probe B):** slow-clock EMA of h adds −0.0012 to +0.0008; the cumulative mean of h adds −0.0036 to −0.0002.
- **SOURCE (jy447):** the per-sequence level oracle is worth +0.029, but "nothing visible in advance predicts" the next stretch's error (|r| ≤ 0.03).
- The GRU already carries its hidden state through all 20k rows; only the gradient is truncated at 1000 rows. State-space strengths (S5: "87.4% on the long range arena… 98.5% on the most difficult Path-X") solve a problem this data does not pose.
- The only untested angle is a gradient that spans the full sequence, which candidate 3 tests cheaply.

**Q2. Training speed: parallel scans buy little here.**
- **MEASURED (logs):**
  - `m3_rawplain128_s12`, batch 32: 0.55–0.63 s/batch × 382 batches ≈ 3.5–4.0 min/epoch.
  - `m1_h192_s2` (H192 highway): 2.14–2.22 s/batch ≈ 14 min/epoch. That is 3.7× slower for 2.25× the MACs, so check for a cuDNN/AMP slow path.
- **MEASURED (README):** H128 forward time per batch is 0.11–0.30 s at B16 and 0.15–0.34 s at B32. Throughput is latency-bound, so a larger batch is almost free.
- **SOURCE (minGRU):** "175× faster for length 512" with the baselines "all written in plain Pytorch", while noting "PyTorch's built-in RNNs are highly optimized". It also uses about 88% more memory.
- **HYPOTHESIS (arithmetic):** a fully parallel 0.45M-MAC model needs about 6.6e14 FLOP per epoch, roughly 1 minute of compute. Unfused elementwise traffic plus parquet reads at 0.01–0.05 s/sequence put it at 2–4 min or more per epoch, which is no real gain over 3.7 min.
- If more throughput is needed: batch 64–128 with LR scaled by √, or two jobs at once on the GPU (each about 3–3.5 GB RSS).
- **MEASURED (tooling):** the venv has torch 2.6.0+cu124 and cuDNN 90100. `mamba_ssm`, `causal_conv1d`, `fla` and `accelerated_scan` are not installed. `torch._higher_order_ops.associative_scan` fails to import with "cannot import name 'AttrsDescriptor' from 'triton.compiler.compiler'". Triton kernels are therefore unavailable as installed, and any state-space model would need pure-PyTorch scans:
  - Heinsen's log-space prefix sums for positive decays.
  - Chunked scans for negative or complex eigenvalues, which slows those variants further. SOURCE (Grazzi): the [−1,1] change is "not directly compatible with the log-space cumulative-product trick".

**Q3. Per-row C cost.** HYPOTHESIS: µs/row scales linearly with MACs from the current 313.5k MACs at about 13.5 µs. All candidates fit L2 in fp16 (under 1 MB). Script: `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\recurrent\macs.py`.

| Design (d=128) | MACs/row | × current | ≈ µs/row | Units |
|---|---|---|---|---|
| Current highway 2×128 | 313k | 1.00 | 13.5 | 0.31 |
| Deep transition, tied (row duplication) | 576k | 1.84 | 25 | 0.57 |
| Deep transition, untied state-only micro-cell | 412k | 1.31 | 18 | 0.41 |
| Gated-feedback GRU 2×128 | 363k | 1.16 | 16 | 0.36 |
| Current + slow RG-LRU branch (d 64) | 351k | 1.12 | 15 | 0.35 |
| Mamba, 2 blocks (expansion 2, state 16) | 299k + 8,192 exp | 0.95 | 13 + 3–5 for the exps | about 0.4 |
| minGRU, 4 layers with MLP | 445k | 1.42 | 19 | 0.44 |
| Hawk (RG-LRU), 4 blocks | 934k | 2.98 | 40 | 0.92 |
| LRU, 4 blocks (complex, state 256) | 844k | 2.69 | 36 | 0.83 |
| RWKV-7-like, 2 blocks | 592k | 1.89 | 26 | 0.59 |
| sLSTM, 2 blocks | 346k | 1.10 | 15 | 0.34 |
| Dual-rate: GRU256 on event rows + GRU64 on every row | 210k average (951k worst row) | 0.67 | 9 | 0.21 |

Mamba-2 has a scalar A per head, which removes the exp cost (SOURCE: Mamba-2 is "2-8X faster" than Mamba).

**Q4. Evidence against the GRU on financial data.**
- **On this task (SOURCE, jy447):** every linear recurrence and state-space model was negative; CfC −0.019, IndRNN −0.014.
- **Literature:** I found no published state-space-versus-GRU benchmark on tick-level or order-book mid-price prediction.
  - MambaStock is daily data with weak baselines.
  - A 15-year daily futures benchmark (arXiv 2603.01820) found "generic Transformers and SSMs underperformed a simple AR(1) benchmark". A Variable Selection Network with LSTM had the best Sharpe ratio, and xLSTM was most robust to transaction costs.
  - LOBS5 (S5) models order-book message generation, not prediction.
- **Theory:**
  - Merrill et al. (ICML 2024): state-space models sit in TC0 and cannot do state tracking.
  - Grazzi et al. (ICLR 2025): eigenvalues restricted to [0,1] cannot solve parity, while LSTM and sLSTM "can effectively track the state of any finite state machine". Their fix gave mixed results: "Mamba's perplexity consistently degraded".
  - ParaRNN: ParaGRU solves parity 100% against 51% for Mamba2, but it is diagonal. Its closest tested analogue on this task, IndRNN, scored −0.014.

## 3. Ranked candidates

**1. Deep-transition GRU (2 nonlinear micro-steps per row)**
- **Design:** for each row, u = proj(x). Run the unchanged highway blocks on u, then again on u + e, where e is a learned 128-d micro-step embedding (Graves-ACT-style flag, MEMORY). The head reads only the second micro-step.
- **Size:** 0.58M MACs, about 25 µs/row (0.57 units). It fits alone or alongside one more GRU-128 member.
- **Training:**
  - cuDNN runs as-is on a 2T-step sequence: rows become 2000 steps per 1000-row chunk, about 2× time, so roughly 7–8 min/epoch at H128.
  - Untied or feedback variants need a custom cell loop. HYPOTHESIS: about 3 h/epoch in eager mode, 45–60 min with CUDA graphs, so try them only if the tied version wins.
- **Why it might work:**
  - SOURCE (jy447): what helps is "short nonlinear state-switching memory… a second nonlinear stage". Stacks add depth bottom-up only; this adds it on the h_{t−1}→h_t path.
  - SOURCE (Recurrent Highway Networks): transition depth 1→10 at equal parameters took Penn Treebank perplexity from 90.6 to 65.4 (language modelling, not finance).
  - SOURCE (Gated Feedback RNN): top-down recurrence outperforms plain stacks.
- **Expected:** +0.000 to +0.002 on H, about 15–20% chance of at least +0.002 (HYPOTHESIS).
- **Risks:**
  - Our stack already has a second stage, and the 4-layer stack gave only +0.0007.
  - The decay per row doubles.
  - A 2000-step truncated-backprop path may need a lower LR.
  - Its 1.84× cost competes with an ensemble member worth about +0.001 to +0.002.
- **Code sketch** (new subclass in `research\arch2\recurrent\`, nothing existing edited):
  ```
  u  = self.input_proj(self.in_norm(feats))                    # (B,T,H)
  u2 = torch.stack([u, u + self.step_emb], 2).flatten(1, 2)    # (B,2T,H)
  # existing blocks unchanged, hidden carried
  z  = self.out_norm(u2[:, 1::2])                              # heads and aux on the 2nd micro-step
  ```
  The engine needs about 25 lines: run the block loop twice per row and add one H-vector slot.
- **Cheapest decisive pilot:** a 2-epoch paired run (same seed, data order and recipe as control, B32), about 1 GPU-h. Go if ΔH ≥ max(+0.002, 1.5 × seed gap) both with and without sequence 1652; otherwise kill the whole deep-transition and feedback line.

**2. Training-throughput fixes instead of parallel scans (not an architecture change)**
- **Pilot:** a feasibility agent runs a ≤60 s random-data benchmark of fwd+bwd for the highway 2×128 at B 32/64/128/256 and T=1000. It should also probe H192 with AMP versus fp32 to explain the 3.7× gap.
- **Then:** a 2-epoch pair, B32 at lr 4e-4 versus B128 at 8e-4. Adopt B128 if ΔH ≥ −0.001.
- **Expected gain:** 0 accuracy, 1.5–3× faster wall-clock (HYPOTHESIS).

**3. Slow-memory branch with a gradient over the full sequence**
- **Design:** an RG-LRU over a 64-d projection of x. It is input-only, so it can be scanned over all 20k rows at once. Decays are initialised in [0.999, 0.99995], and the output feeds the head.
- **Cost:** +38k MACs, about +1.5 µs/row; +5–10% training time. Gradients from each chunk are accumulated into the branch, which is backpropagated once per batch.
- **Expected:** 0 to +0.001 (HYPOTHESIS, low, given probe B).
- **Training-free pilot first:** append PCA-32 of the full-past cumulative mean and EMAs (α 1e-3, 3e-4, 1e-4) of [x, |dx|, event flags] to the [1, h, zd] ridge readout (arch probe-B protocol, cross-fitted). Train only if the gain is at least +0.001 with and without sequence 1652. About 30–45 min of inference and CPU time.

**4. Fair re-test of a deep linear or state-tracking recurrence as an ensemble member**
- **Design:** Hawk-style 4 blocks (Conv4 + RG-LRU + MLP), or RWKV-7 / Gated DeltaNet with eigenvalues in [−1,1].
- **Cost:** 0.6–0.93M MACs (0.6–0.9 units).
- **Expected:** single model −0.003 to 0; blend ≤ +0.001 (HYPOTHESIS).
- **Risks:** pure-PyTorch scans only, and negative eigenvalues break the log-space trick.
- **Pilot:** only if 1–3 fail and budget remains. A 2-epoch run; kill if the single model is more than 0.003 below control or its prediction correlation with the base exceeds 0.985.

**5. Recurrent future reader for the look-ahead teacher (training only)**
- **Design:** a reversed cuDNN GRU over rows t+1..t+K instead of the dilated convolution.
- **Why it ranks last:** SOURCE (jy447): the conv reader works, and a more accurate teacher gave a worse student ("the student's score falls as the teacher sees more"). Only worth it if the teacher track wants a variant.

## 4. Rejected
| Family | Evidence |
|---|---|
| Mamba / Mamba-2, S4 / S4D / S5, LRU, minGRU / minLSTM, mLSTM, RWKV, Griffin / Hawk, RetNet as the core | jy447 −0.007 to −0.052 (SOURCE); TC0 / parity limits (SOURCE); memory is not the bottleneck (MEASURED) |
| ParaRNN ParaGRU, IndRNN-like diagonal nonlinear cells | Diagonal recurrence, no mixing between hidden units ("feature mixing is taken care by subsequent MLP layers", SOURCE). IndRNN −0.014 on this task. Code is `apple/ml-pararnn` (CUDA; Windows support unknown). |
| DEER / ELK parallel dense GRU | Dense Jacobians cost O(H³) (SOURCE). "For chaotic dynamics, standard sequential evaluation may ultimately be faster" (SOURCE). cuDNN is already fast. |
| Liquid / CfC networks | −0.019 (SOURCE, jy447) |
| sLSTM / xLSTM | At best ties the GRU (jy447: GRU and LSTM best); no cuDNN kernel |
| Clockwork RNN, Phased LSTM, EGRU, dual-clock and event-time designs | jy447 −0.008 to −0.027 (SOURCE); event-time EMA of h −0.0024 to +0.0013 and snapshots ≤ +0.0002 (MEASURED). Phased LSTM is built for asynchronous sensor streams, which this row-synchronous data with explicit event flags is not. |
| Dual-rate event-gated GRU for speed | Cheap (0.67×), but it falls in the event-time family above, and freed budget only buys ensemble members worth about +0.001 |
| Transformer / Informer | Outside my brief. Informer targets long-horizon multi-step forecasting. jy447's Transformer student "ties… at 2.5× the inference cost" (SOURCE). |

## Sources
- https://jy447.github.io/2026/10/24/alfa-connectome-notes/ (via the local copy above)
- https://arxiv.org/html/2410.01201v3 (minGRU)
- https://arxiv.org/html/2510.21450v1 (ParaRNN)
- https://gittrend.io/repo/apple/ml-pararnn
- https://arxiv.org/html/2402.19427 (Griffin)
- https://arxiv.org/abs/2312.00752 (Mamba)
- https://arxiv.org/abs/2405.21060 (Mamba-2)
- https://arxiv.org/abs/2208.04933 (S5)
- https://arxiv.org/abs/2303.06349 (LRU)
- https://arxiv.org/abs/2405.04517 (xLSTM)
- https://arxiv.org/abs/2503.14456 (RWKV-7)
- https://arxiv.org/pdf/2404.08819 (Merrill)
- https://arxiv.org/html/2411.12537v5 (Grazzi)
- https://arxiv.org/pdf/2407.19115 (ELK)
- https://arxiv.org/abs/2106.13898 (CfC)
- https://arxiv.org/abs/1610.09513 (Phased LSTM)
- https://arxiv.org/abs/2206.06178 (EGRU)
- https://arxiv.org/pdf/1607.03474 (Recurrent Highway Networks)
- https://arxiv.org/abs/1502.02367 (Gated Feedback RNN)
- https://arxiv.org/abs/2311.06281 (Heinsen scan)
- https://arxiv.org/abs/2603.01820 (financial deep-learning benchmark)
- https://arxiv.org/html/2402.18959v1 (MambaStock)
- https://arxiv.org/abs/2309.00638v1 and https://arxiv.org/pdf/2502.09172 (LOBS5, LOB-Bench)

Nothing was trained or benchmarked, and nothing under `D:\wnn_connectome_starterpack` was modified.