# design_attention: GRU-LA-E, with in-place dual-mode look-ahead distillation

**Verdict.** This is the strongest attention design I can defend, and it is still unlikely to win. I give the attention block itself about a 10% chance of clearing +0.0015 on the clean test bed. The real upside is in the training objective: the attention mask can be switched to read 25 rows ahead, so the same network acts as its own look-ahead teacher. Most of that gain would also come from a convolutional future reader. My own probes, run today, found no information in attention-style retrieval. The pilot below costs about 1.3–1.7 GPU-h on top of the planned T0 control and decides the question.

## 0. New measurements

All are MEASURED on the frozen ckbest model over H (256 sequences, 482,543 scored rows). Each probe fits a cross-fitted ridge on [1, h, zd] plus one block, with a paired sequence bootstrap. The base refit scores 0.6608 at λ=1e-3 and 0.6695 at λ=1; the trained head scores 0.6740.

| Probe family | What it tests | ΔWP | Coarse Δ |
|---|---|---|---|
| Long-range analog retrieval (24 blocks). Keys: cosine on h, x, zd or p. Weighting: softmax β 10/30 or top-32. Values: the model's own belief drift or level K = 25/100 rows after each matching past row j ≤ t−K | Attention's main structural advantage, content-addressed memory beyond the GRU's ~300 rows | −0.0010 to +0.0005. Best: p-key β30 K100, +0.00047 [−0.00069, +0.00193] | −0.0016 to +0.0025 |
| Same values, content-free controls (uniform, recency) | — | −0.0016 to −0.0001 | — |
| Delayed true labels (upper bound, may leak): y_j for rows with at least 32 i0 quote changes since j | Whether the content-keyed part of in-context correction carries anything | Content-keyed: +0.0011 to +0.0016, CIs span 0. Content-free: uniform +0.0011; recency +0.0020 [+0.0001, +0.0038]. Matching on content adds nothing. | — |
| Last 64 rows or last 16 event rows, values h (128) or x (112), cosine β10 vs uniform | What a GRU plus local-attention block reads | λ=1: −0.0006 to −0.0030; negative at every λ tried | −0.0008 to −0.0056 |

**Caveat:** these probes use fixed similarities and a linear readout. A learned query/key pair feeding a nonlinear GRU2 is untested, and that is exactly what arm A of the pilot tests.

## 1. Architecture (exact sizes)

The model has 375,378 parameters, of which 41,708 are attention; the deployed model drops the auxiliary heads.

- **Stem (unchanged):** stream features (336) → LayerNorm → Linear 336→128.
- **Block 1:** HighwayGRUBlock(128), unchanged.
- **LocalEventAttention**, pre-LN with a residual connection:
  - Multi-query attention: 4 query heads × 32, one shared K/V head × 32, no FFN.
  - Each row t attends to 81 slots:
    - **Local:** the last 64 rows including t, with an ALiBi distance penalty per head (slopes 1/4, 1/16, 1/64, 1/256).
    - **Events:** the last 16 event rows at or before t, at any age. An event row has an i0 quote change (any of the 22 i0 price columns differs bit-exactly from the previous row) or the a6 marker (a6 < −5.19). Each slot gets a learned bias per (head, rank) minus softplus(s_h)·log1p(age).
    - **Sink:** one learned slot.
  - W_o (128→128) starts at zero, so the model starts as exactly the GRU. Base parameter names match nextlib, and with the same seed the base weights are bit-identical to the GRU control (verified). Warm-starting from T0 or ckbest works with strict=False.
- **Block 2:** HighwayGRUBlock(128).
- **Head:** LayerNorm → head_direct 128→64 GELU→2, plus the head_p and head_delta auxiliary heads (training only).
- **Teacher mode (training only):**
  - The local band extends to rows t+1..t+25, with teacher-only future-offset biases (4×25) and a teacher query embedding (128).
  - The teacher path has its own carried Block-2 state; the head is shared.
- **Cost:** about 375k multiply-accumulates per row, 1.20× the current model.

Reference implementation: `D:\wnn_connectome_starterpack\next\research\arch2\design_attention\gru_la.py`. Its self-test on random data on the CPU (forward passes only, no training) shows:
- Chunked training mode matches the row-by-row streaming reference to 1.4e-14 (fp64), including a 400-row stretch with no events.
- Perturbing future rows changes no past output (0.0).
- Teacher mode sees exactly 25 rows ahead.

## 2. Inputs

The current stream features [x, dx, x − EMA0.1(x)], plus the event flag computed from raw x. No new inputs: decoded and hand-made features measured ≤ +0.001.

## 3. Loss

- **Arm A (architecture only):** the current trainy loss.
  - L = wMSE(w = |clip y| + 0.1) + 0.15·(1 − per-chunk weighted Pearson) + 0.05·BCE_jump + 0.05·Huber_delta.
- **Arm B (dual-mode):** L = L_trainy(p_S; ỹ) + L_trainy(p_T; y).
  - ỹ = α·clip(y) + (1−α)·sg(clip p_T).
  - α ramps from 1 to 0.5 over epoch 1, then stays at 0.5.
  - Weights always use the hard |clip y|, never |p_T|. Auxiliary heads use the hard y.
- **Why a mask switch:** SOURCE, Dual-mode ASR (https://ar5iv.labs.arxiv.org/html/2010.06030), shared weights with "softmax … on the left context only in streaming mode", test-other WER:
  - single-mode streaming: 10.0
  - dual-mode without in-place distillation: 10.2
  - dual-mode with in-place distillation: 8.5
  - distillation from a separately trained teacher: 9.9
- **On this task:** SOURCE (jy447): K=25 look-ahead teachers give the best GRU student, and the "student's score falls as the teacher sees more".

## 4. Training recipe

- Current loop: 20 chunks × 1,000 rows, batch 32, AdamW 4e-4 cosine, weight EMA 0.999, 5 epochs, seed 42.
- Carried and detached per chunk: h1, h2, the last 63 rows of K/V, the last 16 event K/V with their absolute row positions, and, in teacher mode, a separate h2T.
- Teacher mode runs Block 1 over 1,000 + 25 rows but carries h1 from row 999. Rows past 19,999 are masked.
- Attention uses gathers rather than the SDPA kernel. At these sizes it is about 260 MB of fp16 activations per chunk.
- **Pilot data:** train only, `--no-include-valid`, identical to the plan's T0 so the arms pair with it. **Production:** whatever route E2 picks (currently train + 1,617 valid).
- **GPU time:**
  - MEASURED (feas_train), model-only forward+backward: GRU×2 + local attention (W=256) 0.597 s/batch vs 0.407 for the highway GRU-128.
  - Estimate (HYPOTHESIS) for arm A: about 8–9.5 min/epoch → 0.55–0.7 h train-only, 0.7–0.85 h with valid.
  - Arm B: about +35% → 0.75–0.95 h.

## 5. Streaming inference in C

- Reuse the step_attn kernels in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\feas_infer\blocks.c`: about 100 lines on top of engine2.
- State: a 64-row ring plus 16 event slots, 64 floats each, about 20 KB. Weights: 0.72 MB in fp16.
- FTZ/DAZ must be set and the MXCSR register saved and restored around each step. MEASURED: without it, attention runs about 2× slower.
- Event detection must match Python bit-exactly; check parity over 20k rows.
- **Cost (MEASURED analog):** the heavier configuration "GRU128×2 → attention W128, 4 heads, no FFN" runs at 15.9 µs/row pure-C, harness ratio 0.393 fp32 / 0.405 fp16, which projects to **18.8 min alone**.
- **Estimates (HYPOTHESIS):** my 81-slot multi-query version should be no slower. Paired with one engine2 GRU-128 fp16 member it is about 0.66 units, about 25 min; with an H192 member, about 33 min. Both fit the 45-min budget.

## 6. Why it might beat the GRU on this data, and why it probably won't

**For:**
- The 16 event slots recall the last 16 quote events at any age. The GRU's memory is about 300 rows (MEASURED), and WP in the fine classes falls from 0.70 to below 0.45 beyond 256 rows after a change (plots).
- The U_j countdown needs a count of same-direction quote moves, which an event cache exposes exactly.
- Hybrids of local attention and recurrence work in language: Griffin and Block-Recurrent Transformer abstracts (SOURCE), and Griffin beats Hawk (MEMORY).
- For the big-episode coarse failure, the teacher mode supplies what the inputs cannot:
  - MEASURED: the mean of the model's next 100 predictions lifts coarse WP from 0.428 to 0.463 (+0.0098 overall after rescaling, non-causal).
  - About 31–32% of coarse prediction variance is re-guessing within segments where the target is constant. Soft labels from a teacher that sees 25 rows ahead are smoother inside those segments (HYPOTHESIS).

**Against:**
- My three probe families: no information from content retrieval, local windows or event slots (section 0).
- Arch probe B: h at the last change scores −0.0009 to +0.0002.
- jy447: attention over GRU states stays within ±0.0015; the Transformer student only ties; the attention teacher's student is worse; "wiping older memory costs nothing".
- Coarse direction AUC is 0.80 in every model. That limit is informational, and an architecture cannot create information.
- Quiet stretches carry only 4–15% of each class's weight, so even a fix there adds at most about +0.001 globally (HYPOTHESIS).

## 7. Expected gain on H (HYPOTHESIS)

| Variant | Central | Range | Chance of ≥ +0.0015 |
|---|---|---|---|
| Arm A, attention architecture alone | +0.0003 | [−0.001, +0.0015] | about 10% |
| Arm B, architecture + dual-mode | +0.001 | [−0.0005, +0.003] | 25–30% |

Most of arm B's gain would come from the distillation, which a plain GRU with a conv reader could also get. Leaderboard transfer is about 0.3–1.0× the H gain.

## 8. Cheapest decisive pilot (about 1.3–1.7 GPU-h, plus T0 if it is not yet run)

- **Control:** T0 (plan E2: train-only, seed 42, batch 32, 5 epochs) and T0′ for seed noise σ_seed.
- **Arm A:** GRU-LA-E, causal only, with the same flags. Init is bit-identical to T0 and W_o starts at zero.
- **Arm B:** arm A plus the dual-mode loss.
- **Scoring:** `cmp_full.py` against T0 on all 1,873 valid sequences (paired SE about 0.0006), reported overall, without sequence 1652, without the top 5 sequences, and for the coarse class.
- **Sanity check for B:** teacher-mode WP on all valid must be at least 0.72. Otherwise there is a bug, so stop B.

**Stop rules:**
1. **Keep the attention architecture** only if A − T0 ≥ max(+0.0015, 1.5·σ_seed), stays positive without 1652 and without the top 5, and coarse WP does not fall. Then do the C port and production.
2. **Keep dual-mode** if B − A ≥ +0.0015 under the same conditions.
   - If A failed but B passed, move the attention into a teacher-only future reader over a plain GRU student (about 0.7 h). That deploys at zero extra inference cost.
3. **Kill all attention work**, including the Transformer students and members, if A − T0 ≤ +0.0005 and B − T0 ≤ +0.001.

## 9. Main risks

1. **Train/stream mismatch.** The cache-carry is verified exact. The remaining risks are the event flag in C and fp16 key/value storage, so run a parity test over 20k rows.
2. **Future leakage.** There is no normalisation across time, the mask is strictly j ≤ t, and a perturbation test is included. Teacher mode is meant to see the future and is only used in training.
3. **Dual-mode pull.** Shared weights may learn to rely on future slots, so student mode loses that attention mass. The teacher query embedding and future-offset biases are there to absorb this.
4. **Regime shift.** Content keys may overfit train-regime patterns; per LOBCAST, TransLOB generalised worst. Scoring on valid, which comes from a different regime, tests exactly this.
5. **Noise and opportunity cost.** The effects sit near σ_seed, and the 1.5 GPU-h competes with E2 and E4. Arm B partly duplicates the E4 look-ahead teacher; if only one runs, E4's separate LA25 teacher has the stronger evidence.

Nothing was trained or saved. The only GPU work was inference with the frozen ckbest, and the only new files are in the design_attention folders listed below.

Files are in `D:\wnn_connectome_starterpack\next\research\arch2\design_attention\`:
- `gru_la.py`: model, streaming reference, self-test.
- `probes\analog_probe.py`, `probes\analog_probe2.py`, `probes\analog_probe2_lam.py`: the three probe scripts.
- `probes\analog_probe_256.log`, `probes\analog_probe2_256.log`, `probes\analog_probe2_lam_256.log` and the matching `.json` files: probe results.

Working copies are in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\design_attention\`.