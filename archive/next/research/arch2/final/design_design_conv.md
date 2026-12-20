**design_conv: CoLA-TCN, a GRU student co-trained in one run with a convolutional look-ahead teacher, plus an optional causal TCN-skip ensemble member**

**Verdict.** A TCN or conv model as the deployed predictor is unlikely to win here. I put P(a pure TCN ties or beats the GRU) at about 10% (HYPOTHESIS). The evidence:
- **Accuracy:** jy447's TCN/WaveNet/Inception students scored "−0.006 to +0.0002" (SOURCE, https://jy447.github.io/2026/10/24/alfa-connectome-notes/).
- **Context:** the GRU uses about 300 rows of context: 0.6894 at 300 rows vs 0.6896 with full history (MEASURED, arch.md). A TCN has no context advantage to offer.
- **Speed, inference:** plain TCN c64 RF256 runs at ratio 0.147 vs 0.341–0.370 for engine2's GRU-128×2. That saves about 5 platform minutes per member, at a likely accuracy cost (MEASURED, feas_infer).
- **Speed, training:** model forward+backward per batch is 0.407 s for the highway GRU-128, 0.389 s for TCN-64 RF1024 and 0.416 s for TCN-128 RF256. Fixed costs of 0.3–0.5 s/batch dominate (MEASURED, feas_train).

The strongest honest conv design keeps the nonlinear GRU as the deployed core. It puts convolution where it has positive evidence on this task, the teacher's bounded future-window reader, and runs that reader in-place inside the student's own training run.

## 1. Architecture

**(A) Deployed student: the unchanged highway GRU 2×128.**
- Same as the current `ResConnectomeAuxiliaryGRU`: 336 → LN → Linear 128 → 2 highway GRU blocks → LN gives z_t → head 128→64 GELU→2, plus jump/delta aux heads.
- The state_dict keys are identical, so engine2 and the existing export work as-is.

**(A′) Co-teacher, training only, dropped at export.** About 155k parameters and about 154k MACs/row.
- m_t = head_T( sg(z_t) + Up(R_t) ), where R_t is a function of rows t+1..t+25 only.
- **Reader:** [x, dx, valid] (225 dims) → 1×1 conv to 64 channels → 5 gated residual convs (WaveNet tanh×sigmoid with res/skip, k=2, anti-causal, dilations 1,2,4,8,9, so 1+Σd = 25 rows exactly) → GELU(sum of skips) → Up: Linear 64→128, zero-initialised.
- **Teacher head:** 128→64 GELU→2.
- **Stop-gradient on z_t:** the trunk is trained only by the student loss. This answers the skeptic's "future branch shapes the trunk" objection, so the experiment is a pure label change.
- **Why conv here:** it gives a hard horizon bound for every row in parallel. A reverse GRU would need a restart per row.
  - jy447: "the 25-row convolution teacher gives the best GRU student". Their Transformer teacher was more accurate (0.8396 vs 0.8354) but made a worse student. "The student's score falls as the teacher sees more" (SOURCE).

**(B) Stage 2, deployed variant "GRU+TCN-skip" (a diversity member).** About 220k parameters and 222k MACs/row on top of the GRU.
- Causal branch on the LN'd 336 features: Linear 336→64 → 8 gated residual causal convs (k=2, d=1..128, receptive field 256) → GELU(sum of skips) → LN(64), giving s_t.
- The head becomes concat[z_t, s_t] (192) → 64 GELU → 2.
- This is a learned multi-lag "embedding skip" into the head, the structural idea behind jy447's fusion member.

**Sketch and self-test (MEASURED, CPU, random tensors, no optimiser, nothing saved).** `D:\wnn_connectome_starterpack\next\research\arch2\design_conv\cola_tcn.py`. It passes:
- the teacher at row t responds to rows t+1 and t+25, and not to row t or t+26;
- the student's output is bit-identical with and without the teacher;
- the branch computed in chunks (zero-padded chunk 0, 255-row prefix afterwards) equals the full-sequence result to under 1e-5;
- the branch receptive field is exactly 256;
- the soft loss with ỹ = y reproduces `nextlib.compute_loss` to under 1e-6.
- At initialisation, the teacher's response at the window edge is only 7.3e-7, so its effective look-ahead starts shorter than 25 rows.

## 2. Inputs

- **Student:** unchanged [x, dx, x−EMA0.1] (336).
- **Reader:** [x, dx] of the future rows plus a validity channel; rows past 19,999 are zero with valid=0. It deliberately sees future a6 floors (target-change markers) and quote moves. It is privileged and training-only.
- **TCN branch:** the same 336 inputs as the student.

## 3. Loss (per chunk, per target j)

- **Student target:** ỹ = α·clip(y) + (1−α)·clip(sg(m)).
  - α ramps linearly from 1 to 0.5 over epoch 1, then stays at 0.5.
  - Weights stay on the hard label: w = (|clip y| + 0.1)·s.
- **L_S** = ½Σ_j Σw(p−ỹ)²/Σw + 0.15·(1 − WPearson(p, ỹ; weights |clip y|·s)) + 0.05·BCE_jump(y) + 0.05·Huber_delta(y).
  - This is the "simplest correct loss" from skeptic_labels C: unbiased for a teacher trained with the trainy loss.
  - Never weight by |m|, which costs about −0.001 to −0.0015.
- **L_T** = trainy level term + 0.15·corr term on hard y, no aux heads. Its gradients reach only the reader and head_T.
- **Total:** L = L_S + L_T, one backward pass. The parameter sets are disjoint because of the stop-gradient.
- **Tower property:** the teacher sees h_t plus the future, a superset of what the student sees. So E[m | past] ≈ E[y | past]: same optimum as the current loss, with lower label variance.

## 4. Training recipe

- **Kept as now:** TBPTT 20×1000 with the GRU hidden state carried and detached; batch 32; AMP; EMA 0.999 on the student; 5 epochs, cosine with 5% warmup.
- **Learning rates:** AdamW 4e-4 for the student and 1e-3 for the teacher, with separate gradient-clip groups.
- **No reader state:** it slices the in-GPU full sequence for rows c0+1..c1+24.
- **Pairing:** the teacher has no random ops and is built after the student, so init, dropout masks and data order match the control run exactly.
- **Data:**
  - Pilot: train only, scored on all 1,873 valid sequences.
  - Production: train + R as now, or E2's route. For valid rows, an optional 2-fold reader pair (A labels B's sequences and vice versa) keeps valid labels out-of-sample. Epoch-1 labels are prequential anyway, because the teacher labels each batch before updating on it.
- **GPU time (HYPOTHESIS):**
  - Basis: H128 real epochs take 6.2–7.6 min (MEASURED, logs). Reader forward+backward is estimated at about 0.15–0.2 s/batch from feas_train's TCN-64 timings, plus about 0.08 s for the teacher terms. That is +25–35%.
  - Pilot arm, train-only, 5 epochs: 7.0–8.3 min/epoch, about 0.6–0.7 GPU-h.
  - Production H192, 7 epochs: about 1.8–2.05 GPU-h (+15%).
  - TCN-skip arm: about +15%, from feas_train's hybrid 0.555 vs 0.407 s; about 0.55–0.65 GPU-h.
  - Compared with the separate-teacher route (plan E4.2: teacher, label files, cross-fit teachers, student), this saves about 1–2 GPU-h per production member and needs no 0.85 GB label memmap.

## 5. Streaming inference in C

| Package | Cost (harness) | Platform minutes | C work |
|---|---|---|---|
| Co-taught student alone | 14.7 / 14.9 µs pure-C, ratio 0.370 / 0.341 (MEASURED) | 17.6–18.3 projected; platform-verified 16m51s | None (engine2) |
| GRU+TCN-skip alone | ≈ 24–26.5 µs, ratio ≈ 0.42–0.47 | ≈ 19.5–20.7 | Port `step_tcn` from feas_infer `blocks.c` into an engine3 copy (~60 lines: per-sequence ring reset, LN, concat head); 20k-row parity < 1e-4 |
| GRU+TCN-skip + one GRU-128 | ≈ 0.70–0.77 u | ≈ 26–28 | as above |
| GRU+TCN-skip + two GRU-128 | ≈ 1.0–1.1 u | ≈ 33.5–36 | as above |

- **Basis for the TCN-skip figures (MEASURED components):**
  - GRU128×2 harness: 16.3–18.4 µs.
  - Gated c64 L8 branch: about +7–8 µs (13.3 / 14.6 µs vs 6.3 / 6.6 µs for stem plus head only).
  - The serial hybrid measured 0.498 (fp16), 21.4 min.
- **Memory:** ring state about 67 KB; branch weights 0.90 / 0.46 MB (fp32 / fp16).
- **Precision:** use fp16 weights. FTZ is not needed (feas_infer: only attention needed it).
- Every configuration above is within the ≤45-min budget.

## 6. Why it should beat the current GRU on this data

**Coarse class.** The look-ahead reader cannot add causal information. U-vs-u AUC is 0.559, momentum probes give 0.42–0.54, and coarse direction AUC is 0.796–0.805 in all 9 models including the baseline (MEASURED). So the student will still not recognise big episodes. What it attacks is label variance, which is concentrated exactly there (all MEASURED):
- In-sample optimism is coarse +0.0048 / +0.0082 / +0.0155 vs all-class +0.0032 / +0.0051 / +0.0093.
- 31–32% of coarse prediction variance is within-segment re-guessing.
- 76% of coarse weight sits 17–512 rows after a change.
- 44% of coarse weight has a target change within the next 25 rows.
- A K=25 proxy teacher reaches 0.536 coarse WP vs 0.427.
- The mean of the model's own next 100 predictions lifts coarse 0.428 → 0.463.

Soft labels that are smoother within segments should cut the noise-driven re-guessing the GRU learns (HYPOTHESIS). Global Δ ≈ 0.29 × coarse Δ (MEASURED sensitivity).

**Quiet stretches.** Where nothing happens in the next 25 rows, m is close to the teacher's causal estimate. That gives near-noise-free self-distillation exactly where losses pile up.

**Why in-place.** Dual-mode ASR, Table 4: in-place distillation gives 8.5 WER on test-other, vs 9.9 with a separately trained full-context teacher and 10.2 for joint training without distillation (SOURCE, https://ar5iv.labs.arxiv.org/html/2010.06030, fetched). Caveat: part of that gain is emission timing, which has no analogue in our regression task.

**TCN-skip branch.** Its only case is structural diversity: jy447 says ensembling "works only when the members differ in structure". There is no evidence it fixes coarse or quiet stretches.

## 7. Expected gain on H (or the clean all-valid test bed)

| Component | Expected Δ | Confidence |
|---|---|---|
| Co-teacher | +0.001 central, range [−0.0005, +0.003]; P(≥ +0.002) ≈ 25%, P(≥ +0.004) ≈ 5% | Low–medium |
| TCN-skip member | Single model −0.002 to +0.001; as a replacement for a GRU-seed member, net 0 to +0.001 | Low |
| Combined | ≈ +0.0013 central, range [−0.0005, +0.004]; LB transfer 0.3–1× | Low–medium |

- The co-teacher is a substitute for E4.2's separate teacher, not an addition to it.

## 8. Cheapest decisive pilot (≤ about 2.9 GPU-h)

**Dev:** about 3–4 h for `train_cola.py`: train_member plus `cola_chunk_loss`, optimizer param groups, and export that drops the teacher.

**Runs** (seed 42, train only, 5 epochs, same data order; scored on all 1,873 valid sequences with `research\synth\cmp_full.py`):

| Run | What | GPU-h |
|---|---|---|
| T0 | Plan E2 control; needed anyway | 0.6 |
| T0′ | Plan E2 seed-noise twin; needed anyway | 0.6 |
| A1 | T0 + co-teacher | 0.7 |
| B1 | GRU+TCN-skip, hard labels | 0.6 |
| Scoring | — | 0.3 |

**Teacher bug check:** teacher all-valid WP ≥ 0.74 (the linear K=25 proxy gets 0.718; jy447's teacher 0.81).

**Early kill:** at epoch 2, if A1 − T0 ≤ −0.003 on H.

**Co-teacher decision (A1 vs T0):**
- **GO:** Δ ≥ max(+0.0015, 1.5·|T0−T0′|), positive without 1652 and without the top 5, and coarse Δ > 0. Then train every production member with the co-teacher.
- **Ambiguous** (+0.0005 to +0.0015): one seed-43 pair against T0′ (0.7 h). GO if the pooled Δ ≥ +0.001.
- **STOP:** Δ ≤ +0.0005 kills in-place co-teaching. The label track then falls back to E4.2.

**TCN-skip decision (B1):**
- Keep only if the single-model Δ ≥ −0.002 and WP(T0+B1) − WP(T0+T0′) ≥ +0.0008, and ≥ 0 without 1652.
- Otherwise kill all deployed-conv work (TCN members, conv fronts) permanently.

## 9. Main risks

- **Information ceiling:** the label-side effect may sit inside seed noise. Measured noise cost is only 0.0015–0.005 WP.
- **Teacher quality:**
  - Weak early teacher: handled by the α ramp, with self-distillation as the fallback.
  - The stop-gradient teacher may be weaker than jy447's jointly trained causal half (accuracy did not predict student quality there).
  - Effective look-ahead starts under 25 rows (MEASURED: edge sensitivity 7e-7 at init).
- **In-sample labels from epoch 2 on:** the memorised share is about 0.4% (labels.md). The 2-fold readers fix it for valid rows.
- **Leak bugs:**
  - The student must never see R. This is unit-tested.
  - No normalisation across time anywhere (jy447's "fake 0.741").
  - TCN padding at sequence start must match the zero-initialised C ring buffers.
  - fp16 overflow in the un-normalised residual stack.
- **Weak analogy:** the dual-mode ASR gain was partly emission latency, which has no analogue here.
- **Budget displacement:** the TCN-skip member uses about 0.1 u more than a GRU member, and its blend gain may not beat another GRU seed.
- **Overlap:** if E4.2 runs anyway, the two are substitutes. Run A1 instead of E4.2's pilot, since it is one job and needs no label plumbing.

Nothing was trained, benchmarked on GPU, saved or submitted. The only new file under `D:\wnn_connectome_starterpack` is `D:\wnn_connectome_starterpack\next\research\arch2\design_conv\cola_tcn.py`.