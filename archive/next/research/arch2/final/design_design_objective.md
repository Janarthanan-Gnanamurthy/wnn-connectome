**Design: dual-mode privileged-label training of the existing highway GRU-128 (DM-PL)**

The deployed backbone stays as it is. The change is to what the model is trained toward: soft labels from a look-ahead teacher that shares the trunk and trains in the same run, a scored-row fine-tune on valid using cross-fitted labels, and per-tick-class output layers.

**This angle will not win on its own.** My honest central estimate is +0.002 to +0.003 on H, which is about +0.001 on the LB once the 1/3 transfer for label changes is applied. P(LB ≥ 0.675) is below 3%. It is still worth running: it costs nothing at inference, about 3 GPU-hours, works with any backbone, and is the only lever aimed squarely at the measured failure.

### New measurements behind it (MEASURED, CPU only, ckbest out-of-sample on the 256 H sequences)
Scripts and outputs are in `D:\wnn_connectome_starterpack\next\research\arch2\design_objective\` (`n1_noise_budget.py/.out/.json`, `n2_coarse_teacher.py/.out/.json`).

**n1: the label noise a student trains on is mostly replicated over long stretches.**
- Setup: all rows from 99 on, weights |y|+0.1. Noise is measured against a causal readout. "Long-run variance" (LRV) is the variance of weighted residual sums over blocks of L rows.
- LRV grows from 1.74 at L=1 to 752 at L=19,901 for t0. That is a factor of 432 overall, 620 for the coarse class and 332 for the other classes.
  - So a sequence holds roughly 46 independent noise draws, and a coarse sequence about 32, not 20,000.
- Quiet rows (no target change in the next 25 rows) carry 40% of the training weight, 61% of the per-row noise and 68–71% of the long-run noise. For the coarse class they carry 78% and 80%.
- A proxy K=25 look-ahead teacher, used as the label ỹ = α·y + (1−α)·m_K, cuts the long-run label-noise variance by:
  - 2.8× (L=1) to 3.6× (whole sequence) at α=0.5. The ceiling is 1/α² = 4.
  - 6× to 15× at α=0.2.
- 78% of the noise it removes sits on quiet rows (87% for coarse). The proxy is a weak, linear teacher. A stronger teacher keeps more of the noise, but at α=0.5 the reduction is bounded near 3–4× either way.

**n2: the coarse failure is a quiet-row failure** (scored rows of the coarse 0.657 class):

| Rows | Share | Causal direction AUC | Causal WP | Proxy K=25 teacher |
|---|---|---|---|---|
| Quiet, all | 56% of coarse weight (about 27% of the global metric) | 0.645 | 0.222 | 0.716 / 0.321 |
| Near a change | 44% of coarse weight | 0.963 | 0.709 | — |
| Big episodes, quiet | 62% of big-episode weight | 0.662 | 0.261 | 0.729 / 0.369 |
| Big episodes, first segment | 52% of big-episode weight | 0.757 | — | 0.846 |

- Big episodes are 64% of coarse weight.
- So the soft labels change most exactly where the model fails and where hard-label noise is most replicated.

### (1) Architecture
**Deployed student:** unchanged from ckbest, so engine2 runs it as is.
- Input [x, dx, x−EMA0.1] (336) → LN → Linear 336→128 → 2 highway GRU-128 blocks (pre-LN, GRU, gate Linear 256→128) → LN → head 128→64 GELU → 2.
- The final Linear 64→2 becomes 4 class-specific copies, 4×130 parameters.
- About 0.31M parameters. The jump and delta heads are kept for training only.

**Teacher branch (training only, about 60k parameters, shares the trunk):**
- FutureReader FR_t:
  - Input: [x, dx, a valid flag] (225 columns) for rows t+1..t+26 → Linear 225→64.
  - Then 5 gated residual anti-causal convolutions: kernel 2, dilations 1/2/4/8/10, tanh⊙σ, a 1×1 output, receptive field 26.
  - Then Linear 64→128, initialised to zero.
- Teacher output: q_t = headT_cls(LN(GS_γ(h_t) + FR_t)).
  - headT is a copy of the student head structure, initialised from it.
  - GS_γ passes h_t forward unchanged and scales the teacher's gradient into the trunk by γ=0.5.

### (2) Inputs
Unchanged. Only FR reads future rows, slicing X[:, c0+1 : c1+26] from the whole sequence, which is already on the GPU, with zero padding and the valid flag past row 19,999.

### (3) Objective
Let yc = clip(y, ±2). The row multiplier is s_t = 0 for t<99 and 1 otherwise; in stage B it is 1 on scored rows and 0.1 on unscored rows. Weights are w = (|yc|+0.1)·s and w_c = |yc|·s.

- **Student:**
  - Target: ỹ = α_e·yc + (1−α_e)·clip(sg(q), ±2).
  - Loss: L_S = ½Σ_j Σ w_j(p_j − ỹ_j)²/Σ w_j + 0.15·(1 − WP(p, ỹ; w_c)).
  - The weights always come from the hard y. Weighting by |teacher| costs −0.001 to −0.0015 (SOURCE: skeptic_labels).
- **Teacher:** L_T = the current trainy loss on q against hard y.
- **Total:** L = L_S + 1.0·L_T + 0.05·BCE_jump + 0.05·Huber_delta. The two auxiliary terms stay on the student and on hard y.
- **α schedule:** α_e = 1 for the first 30% of epoch 1, ramps linearly to 0.5 by the end of epoch 1, then stays at 0.5.
- **Unbiasedness:** the teacher is fitted with the same weights, so E[w·m|x]/E[w|x] = E[w·y|x]/E[w|x]. The student's optimum is still the metric optimum; only the variance falls.
- **Excluded, with reasons:**
  - Direct or global Pearson losses: they have the same optimum as weighted MSE.
  - Distributional heads: MDN 0.6726 vs 0.6740.
  - Future-horizon auxiliary heads: kept out of the pilot for attribution.
  - Propensity weighting: no effect, CI includes 0.

### (4) Training recipe
- **Stage A (pretraining):**
  - Data: train only, 10,607 sequences. Valid stays clean for stage B and evaluation.
  - TBPTT with 20×1000-row chunks, hidden state carried and detached.
  - AdamW 4e-4, cosine schedule, 5 epochs, batch 32, fp16, weight EMA 0.999.
  - Time: about 9–10 min/epoch (HYPOTHESIS: 6.2–7.6 measured plus FR ≈ 0.2 s/batch plus the teacher loss ≈ 0.17 s/batch), so about 0.8 GPU-h per seed.
- **Stage B (jy447's recipe, which gave +0.0071 public on their never-valid base):**
  - Fine-tune all parameters: 6 epochs, batch 32, lr 1e-4 to 2e-4, weight decay 1e-4, clip 1.0, scored rows 1 / unscored 0.1.
  - Target: 0.2·y + 0.8·m_xfit. m_xfit comes from 5 chain folds, where the teacher fine-tuned on 4 folds labels the fifth.
  - Evaluation uses the nested K-fold gate (gate.py, run_kfold.py).
- **Production total:** about 3.2 GPU-h (2 seeds of stage A 1.8 h, cross-fit 0.6 h, gate 0.5 h, final fine-tunes 0.25 h).
- **If E2(b) says joint train+valid wins:** run stage A on train+R and skip stage B. In-place labels need no cross-fitting there, matching jy447's in-sample pretraining labels.

### (5) Inference
- Engine2's GRU path is unchanged.
- Add a warm-up class detector at row 98 (the existing clf_mu/clf_sd/clf_W) and pick one of 4 final 64→2 weight sets. About 40–60 lines of C, under 0.1 µs/row.
- One fp16 member: ratio 0.341, **17.6 min** (MEASURED, feas_infer harness).
- Two members (two seeds, or stream + raw_std): about 0.68 units, **24–26 min** (HYPOTHESIS). That leaves about 0.6 units for another architect's block within 45 min.

### (6) Why it should beat the current GRU on this data
- **Effective sample size.** The GRU learns weak quiet-row direction signals from about 32–46 independent noise draws per sequence. Soft labels raise that about 3.5× for slowly varying directions, concentrated on coarse quiet rows and big-episode rows (n1, n2).
- **Teacher gradient into the trunk (γ).** This is the only route here that can change which features the trunk learns, rather than only reducing variance. Every model sits at the same coarse direction AUC of 0.796–0.805.
- **External evidence (SOURCE):**
  - jy447 got about +0.0125 public from labels, and their students beat their teacher ensembles.
  - Dual-mode ASR: in-place distillation reached WER 8.5, against 9.9 with a separate teacher and 10.2 with none.
- **Against:**
  - In-sample optimism is only +0.003 ± 0.006.
  - Independently trained 2-member blends give +0.0013 on H (epoch5+m1 vs m1). That puts optimisation variance at about +0.0026 (HYPOTHESIS).
  - Coarse AUC is flat across every model.
  - jy447 sees public gains of about 1/3 of gate gains for label changes.

### (7) Expected gain
| Component | Expected on H |
|---|---|
| Stage A vs hard-label twin | +0.0005 to +0.004 (central +0.0015) |
| Stage B vs current joint training | −0.002 to +0.004 (central +0.001) |
| Per-class heads | +0.0005 to +0.001 |
| **Total vs production** | **+0.000 to +0.008, central about +0.003** |

On the LB that is about +0.001 to +0.003. Confidence is low to medium. P(≥ +0.008 on H) is about 10%.

### (8) Pilot (≤3 GPU-h)
- **P0 (no GPU):**
  - With α=1 and λ_T=0 the loss must reproduce trainy to 1e-6.
  - The gradient of the student output at row t with respect to x at rows after t must be exactly 0.
  - The FR chunk-edge and sequence-end padding must be checked.
- **P1 (core test):**
  - Dual-mode H128, train only, seeds 42 and 43, 5 epochs (≈1.8 h).
  - Controls are T0/T0′ (plan E2) with the same seeds and data order.
  - If the controls don't exist, run both arms at 3 epochs instead (≈1.8 h total).
  - Score paired on all 1,873 valid sequences with cmp_full.py (all valid, without 1652, without the top 5, per class), plus n2 on the new caches.
- **Epoch-2 kill:**
  - Teacher WP must be ≥ control + 0.08, otherwise it is a bug.
  - Student Δ below −0.002 means stop.
- **GO:**
  - Mean Δ ≥ max(+0.0015, 1.5·σ_seed).
  - Both seeds positive.
  - Still positive without 1652 and without the top 5.
  - Coarse Δ > 0.
- **STOP:** mean Δ ≤ +0.0005 kills the in-place variant. Fall back to the separate teacher in plan E4.2; if that also fails, kill the label track.
- **Pre-registered mechanism check:** if the gain comes only from near-change rows and coarse quiet-row AUC stays below 0.65, expect no more than +0.002 at scale.
- **P2 (0.5 h, the skeptic's test G):** fine-tune on R with hard labels vs cross-fitted soft labels, both from the same base, scored on H. Adopt the soft-label stage B only if soft − hard ≥ +0.003 at matched epochs.

### (9) Main risks
1. **Self-distillation feedback.** The shared-trunk teacher's errors are correlated with the student's. Mitigations: α ≥ 0.5, the hard-y teacher loss, and an EMA-weight teacher as fallback (+0.2 s/batch).
2. **Future leakage into the student path.** No normalisation or other operation over time may touch the student path (jy447's "fake 0.741"). P0 asserts this.
3. **Proxy-based noise figures.** The noise multipliers come from a weak linear teacher.
4. **Transfer.** Label gains reach the public LB at about 1/3 (jy447).
5. **Train-only pilot vs production.** The pilot runs train-only while production includes valid.
6. **Class detector errors.** About 0.4% of sequences (1652-type) are misclassified and would get the wrong per-class head. Fall back to the shared head when the detector is unsure.
7. **Evaluation noise.** σ_seed is about 0.0005–0.0015, so two seeds are needed.

Nothing was trained, saved or submitted. The only new files are the four scripts and their outputs in the folder above.