# Judge panel verdict: attention, conv and objective designs

All three designs rely on the same lever: an in-place look-ahead teacher during training, with no change to the deployed model. On the evidence, the cleanest version of that lever is worth piloting. No deployed-architecture change (attention block, TCN member) earns GPU time. Nothing here is likely to close the 0.018 gap to the leader. The realistic total is about +0.001 to +0.002 on H, or +0.0005 to +0.001 on the LB (HYPOTHESIS).

Panel: ML = ML researcher, Q = LOB quant, E = engineer for the 60-min CPU budget. Scores are 1–10; on the risk row, 10 means lowest risk.

## Checks run by the judges

**1. The objective design's main noise-budget result is a measuring artefact.**
- In `n1_noise_budget.py`, noise is measured against the causal readout g. The soft-label residual is e_s = α(y−m) + (m−g).
- A teacher with no information (m = g) therefore scores exactly 1/α² = 4×, which is the reported ceiling.
- MEASURED from `n1_noise_budget.out`, all rows, α=0.5, whole-sequence block: the multiplier falls as the teacher sees more. K10 3.85, K25 3.64, K50 3.35, K100 2.93.
- So the metric rewards shrinking the label toward g, not information.
- In an in-place teacher, the teacher's view of the past is the student's own trunk. On rows where the reader adds nothing, ỹ − p ≈ α(y − p). That is a smaller gradient, not a denoised label.
- The "×3.5 effective sample size" claim is therefore refuted.

**2. The objective design overstates the "+0.0125 public from labels" evidence.**
- SOURCE, jy447 local copy `research2\external\jy447_notes.txt`: "mask fine-tuning +0.007, distillation +0.003, look-ahead teachers +0.0012, pure teacher labels +0.0005, cross-fitted fine-tuning labels +0.0006, all public".
- The part specific to look-ahead is **+0.0012 public**, spread over uploads that each changed other things too (la50 +0.00132 "and its second and third students"; "25-row teacher for the GRU" +0.00059 shared with a second fusion seed).
- The bigger label lever is distillation from independently trained causal teachers: +0.00236 public (jy447), +0.0025 (dozken). In-place co-teaching does not deliver this, because its causal half is the student itself.

**3. The n2 table holds up, and it is the best support for a future reader.**
- MEASURED: quiet coarse rows have causal direction AUC 0.645 and WP 0.222.
- The K25 proxy teacher reaches 0.716 / 0.321. Big-episode first segment goes 0.757 → 0.846.
- So rows t+1..t+25 do carry signal on the rows where the model fails.

**4. The conv sketch's leak tests pass.** MEASURED: I re-ran `cola_tcn._selftest()` on CPU with random data and nothing saved. It printed SELFTEST OK.
- Teacher response by future-row offset: 0 → 0, 1 → 3.2e-2, 25 → 7.3e-7, 26 → 0.
- The student output is bit-identical with and without the teacher.
- At initialisation the reader barely sees the far end of its window.

**5. GPU cost of the conv reader is somewhat underestimated.**
- MEASURED (feas_train): the benchmarked TCN-64 is **plain**, not gated, at 0.389 s/batch for 10 layers. Five gated layers do about the same work.
- HYPOTHESIS: the reader adds about +0.25–0.35 s/batch, not 0.15–0.2. That gives about 8.3–10 min/epoch and roughly 0.7–0.85 GPU-h per pilot arm.
- The highway GRU-128 is 0.407 s/batch model-only (2.59 min) against 6.2–7.6 min real epochs. The fixed overhead is about 0.6–0.8 s/batch, not "0.3–0.5".

**6. The attention design's own probes argue against it.** MEASURED, `analog_probe2_lam_256.log`, λ=1.0:

| Probe | ΔWP | 95% CI |
|---|---|---|
| ev16_h_by_h | −0.00295 | [−0.00596, −0.00028] |
| loc64_x_by_x | −0.00197 | [−0.00328, −0.00061] |
| ev16_x_by_h | −0.00213 | [−0.00375, −0.00042] |

- Content-keyed retrieval: the best is +0.00004 and every CI includes 0.
- SOURCE: jy447's "Attention over GRU states: sliding window, MQA, GQA, NSA…" came out "within ±0.0015". That list covers this block almost exactly.
- The 16 event slots resemble MOTR slots and the event-time family, which lost −0.008 to −0.027.

**7. Inference numbers check out against feas_infer.** MEASURED:
- engine2 fp16 ratio 0.341, 17.6 min projected (platform 16m51s).
- GRU128×2 → attention W128 with no FFN: ratio 0.405 fp16, 18.8 min.
- Gated TCN c64 L8 plus GRU in series: ratio 0.498, 21.4 min.
- Everything proposed fits the 45-min budget. Inference speed does not separate the designs.

## Scores

**DESIGN_ATTENTION (GRU-LA-E plus dual-mode).** Panel overall 3/10.

| Criterion | ML | Q | E | Panel |
|---|---|---|---|---|
| Expected gain | 2 | 2 | 2 | **2** |
| Feasibility (19 days) | 5 | – | 4 | **5** |
| Inference fit | – | – | 7 | **7** |
| Risk | 3 | 3 | 3 | **3** |

- **Refutation, architecture arm A:**
  - Its own learned-free probes are negative at every λ.
  - jy447's ±0.0015 already covers sliding-window MQA.
  - Coarse direction AUC is 0.80 in all 9 models, so the limit is information, not memory.
  - The "U_j countdown needs an event count" argument fails: a GRU counts easily. The failure is direction at episode onset (first segment AUC 0.757).
- **Refutation, dual-mode arm B:**
  - It is the weakest form of the shared lever. The future reader is attention, and jy447's attention teacher "is the most accurate model built … and its student is worse".
  - All weights are shared with no stop-gradient, which brings the "dual-mode pull" risk.
  - Its teacher sanity gate of ≥0.72 is too loose: the linear K25 proxy already scores 0.718.
- **Engineering:**
  - The gather-based training path is not benchmarked; the 0.597 s/batch figure is for a different SDPA block with an FFN.
  - Arm B adds a second Block-2 and attention pass, about +0.35–0.4 s/batch.
  - Deployment needs the C port, MXCSR FTZ/DAZ handling and bit-exact event-flag parity.

**DESIGN_CONV, co-teacher A′ (scored separately from the TCN-skip member).** Panel overall 6.5/10.

| Criterion | ML | Q | E | Panel |
|---|---|---|---|---|
| Expected gain | 5 | 4 | 5 | **4.5** |
| Feasibility | 8 | – | 8 | **8** |
| Inference fit | – | – | 10 | **10** |
| Risk | 7 | 6 | 8 | **7** |

- **Strengths:**
  - The stop-gradient makes this a pure label change, so attribution is clean.
  - Weights stay on the hard labels.
  - K=25 with a gated conv reader matches jy447's best GRU-student teacher.
  - It is dropped at export, so it needs no C work.
  - The self-test is verified.
- **Weakness:** the causal half is the student's own state, so the only new signal is the future innovation. jy447 puts that at about +0.0012 public, about +0.0036 on the gate (they find public ≈ gate/3). The design's "tower property" also assumes the co-evolving, in-sample teacher is calibrated.
- Panel central estimate: **+0.0005 to +0.001 on H.**

**DESIGN_CONV, TCN-skip member.** Panel overall 2.5/10.

| Criterion | ML | Q | E | Panel |
|---|---|---|---|---|
| Expected gain | 2 | 2 | – | **2** |
| Feasibility | 6 | – | 6 | **6** |
| Inference fit | – | – | 7 | **7** |
| Risk | 5 | – | 5 | **5** |

- Its only argument is diversity for an ensemble, which the user explicitly deprioritised.
- Single-model range is −0.002 to +0.001. jy447's conv/TCN students scored −0.006 to +0.0002.

**DESIGN_OBJECTIVE (DM-PL, bundled).** Panel overall 5/10.

| Criterion | ML | Q | E | Panel |
|---|---|---|---|---|
| Expected gain | 4 | 4 | 4 | **4** |
| Feasibility | 6 | – | 6 | **6** |
| Inference fit | – | – | 9 | **9** |
| Risk | 5 | 5 | 5 | **5** |

- **Its "+0.003 central" is too high.** The noise-budget justification is refuted (check 1) and the jy447 figure is overstated (check 2).
- **The γ=0.5 trunk gradient** is the one genuinely different element. It is untested, and in this design the trunk gradient comes through a teacher that sees the future, so feedback risk is real.
- **The stage B soft-label fine-tune** is the separate train-only-plus-fine-tune vs joint-training decision (plan E2), not architecture. Our hard fine-tune after joint training lost −0.008.
- **Per-class heads:** +0.0007 on our readout; jy447's specialists decayed to −0.0002..+0.0001 public. Bundling them blurs attribution.
- **Its strengths:** the n2 table, the two-seed protocol, and the epoch-2 teacher gate (teacher ≥ control + 0.08).

## What to pilot first: the hybrid "CoLA-DM"

**Base:** DESIGN_CONV's co-teacher A′ unchanged.
- Stop-gradient on z_t.
- Gated anti-causal conv reader, dilations 1/2/4/8/9 (K=25).
- ỹ = α·clip(y) + (1−α)·clip(sg(m)), with α ramping 1 → 0.5 over epoch 1.
- Weights |clip y| + 0.1 on the hard labels; auxiliary heads on the hard labels.

**Arms.** All are train-only, H128, 5 epochs, with the same data order. Score with `cmp_full.py` on all 1,873 valid sequences.

| Arm | What it is | Seeds |
|---|---|---|
| T0 / T0′ | Controls (plan E2), needed anyway | 42 / 43 |
| A1 | Co-teacher with stop-gradient | 42 and 43, borrowing DESIGN_OBJECTIVE's two-seed rule |
| A2 | A1 with γ=0.5 trunk gradient (one flag); DESIGN_OBJECTIVE's distinctive element | 42 |
| A0 | Reader-off control: Up forced to 0, so pure self-distillation, i.e. a smaller effective LR | Run only if A1 or A2 passes. If A0 ≈ A1, the gain comes from the LR or regularisation, not future information, so get it more cheaply by retuning LR or EMA. |

- **Epoch-2 kill:** teacher all-valid WP below control + 0.08 means a bug; student Δ below −0.002 means stop.
- **GO:** mean Δ ≥ max(+0.0015, 1.5·σ_seed), both seeds positive, still positive without sequence 1652 and without the top 5, and coarse Δ > 0.
- **STOP:** Δ ≤ +0.0005.
- **Cost (HYPOTHESIS):** about 0.75–0.85 GPU-h per arm. A1×2 + A2 is about 2.4 h, plus T0/T0′ at about 1.3 h. Two jobs can share the GPU, since peak allocation is about 0.5–0.7 GB each, but host RAM caps it at two.

**Second pilot, only if A1 passes.** Fold the larger measured lever into the same loss:
- ỹ = α·y + (1−α)·[½·m_LA + ½·m̄_causal], where m̄_causal is the averaged, precomputed predictions of models we already have cached (ckbest, m1, m2, m3, MDN).
- This is plan E4.1 causal-ensemble distillation run inside one student. It costs nothing at inference and is a loss change, not an ensemble.
- SOURCE: jy447 distillation +0.00236 public; dozken +0.0025.

**Engineering note for production:** highway H192 at batch 32 is latency-bound. MEASURED: 1.65–1.83 s/batch at 50–55% GPU utilisation, against 1.10 s at batch 64. Use batch 64 or larger if a co-taught member is trained at H192.

## Drop

- **The attention block (arm A):** no GPU time and no C port. At most, run the 20-minute frozen-trunk learned-readout check if the GPU is otherwise idle.
- **Attention as the future reader / shared-weight dual mode (arm B):** the conv reader with stop-gradient does the same job with better evidence.
- **The TCN-skip member and every deployed TCN, Transformer, Informer or SSM student:** the evidence (jy447 and our own measurements) is at best a tie. Speed is no longer the constraint either: one C GRU took 16m51s on the platform.
- **Per-class heads:** keep out of the pilot. Add later as a cheap E5 item (+0.0007 at most).
- **Stage B soft-label fine-tune:** stays with the E2 decision; adopt only if a train-only base plus fine-tune beats joint training.
- **The n1 "effective sample size" argument:** drop it as a rationale.

Nothing was trained, saved or submitted, and nothing under `D:\wnn_connectome_starterpack` was modified. The only process I ran was the CPU self-test of `D:\wnn_connectome_starterpack\next\research\arch2\design_conv\cola_tcn.py` (run with `-B`). I created an empty scratch folder, `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\judge\`.