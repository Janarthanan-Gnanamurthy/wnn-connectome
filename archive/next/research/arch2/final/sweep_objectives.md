# Objectives research: loss functions and training objectives for the global weighted-Pearson metric (agent: objectives)

No training, submissions or weight saves were done. I ran three CPU diagnostics on cached valid predictions and targets (D1 to D3 below) and fetched about 20 web sources.

**Bottom line**
- **The current loss already aims at the right target.** The |y|-weighted MSE optimum is exactly the global weighted-Pearson optimum (derivation in section 0). That stays true under any row weighting that depends only on causal inputs.
- **A loss change can only pay through four routes:**
  - (a) changing which conditional distribution is learned. This needs information outside x, and the only such information is `is_scored` on valid.
  - (b) cutting label variance (distillation or soft labels).
  - (c) inductive bias or optimisation (auxiliary or distributional heads).
  - (d) moving ensemble diversity into one model at zero inference cost (distillation).
- **Several popular objectives do none of these:** correlation losses, robust losses, propensity, position or class reweighting, and self-supervised pretraining. In the population limit they are about 0. That matches every measurement so far.
- **Realistic total from objectives: +0.002 to +0.005 on H.** That is consistent with plan.md. No objective closes the +0.018 gap.
- **The coarse-class collapse is not a loss bug (HYPOTHESIS, derived).** When big episodes can only be detected weakly, the metric-optimal output is the collapsed value. Only new information or less noisy labels can move it.
- **One new proposal:** an *in-place dual-mode* look-ahead distillation, where the teacher and student share one GRU trunk and train in a single run. Evidence: dual-mode ASR, where in-place distillation beat a separate teacher. Everything else refines or confirms plan.md items E2, E4 and E5.

## 0. What a loss can and cannot change (derived)
- Let w = |clip(y)| and g(x) = E[w·y | x] / E[w | x].
- For any f(x), Cov_w(f, y) = Cov_ν(f, g), where ν is the x-distribution reweighted by E[w|x].
- So ρ_w(f, y) = ρ_ν(f, g) · sd(g)/sd(y), which is at most sd(g)/sd(y), with equality when f = a·g + b.
- **Weighted MSE.** With weights (w + c)·s(x), the minimiser is E[(w+c)·y | x] / E[w+c | x] for any s(x). It does not depend on s.

Consequences:
1. A global Pearson loss and weighted MSE have the same optimum for any model with a linear head. They differ only in finite-sample weighting of chunks.
2. Row multipliers that depend only on causal x reallocate capacity but leave the optimum unchanged. That covers propensity π(x), rows since change, tick class and position.
   - SOURCE: Byrd & Lipton (ICML 2019) find importance-weighting effects fade over training for deep nets, restored partly by L2 or batch norm.
3. Weights that depend on y, or on information outside x, do move the optimum, to E[y | x, scored].
   - The true `is_scored` qualifies. SOURCE (jy447): the mask reaches AUC 0.88 with future rows and 0.94 with the whole history, so it is not a causal rule.
4. Soft labels from a teacher fitted with the same weights leave the optimum unchanged and only cut variance.
   - SOURCE: Menon et al. (ICML 2021) give the bias–variance trade-off. Teacher error that correlates with the student's inputs passes straight through as bias.

## 1. Direct (global, weighted) Pearson optimisation
- **Mechanism:** same optimum as weighted MSE (section 0). The current 0.15 per-chunk term pools 32 sequences. MEASURED earlier: per-chunk 0.498 against global 0.506.
- **When correlation losses beat MSE in practice:** when the metric is computed per group, or the target scale drifts by group. Examples: Numerai per era, Ubiquant per time_id, dozken's old per-sequence metric. There the per-group level is free.
- **Neither condition holds here.** The metric is pooled, and 18–20% of the variance is between-sequence level. SOURCE (dozken): per-sequence recentring drops 0.6823 to 0.5756.
- **Evidence:**
  - Numerai forum (anecdotal): Pearson + MSE gave "better validation" than MSE alone; correlation-only and rank losses were no better or "a complete disaster".
  - Ubiquant 1st place (search snippet): LightGBM + TabNet with RMSE/MSE loss on a Pearson metric.
  - Atmaja & Akagi: a CCC loss beat MSE for a CCC metric. CCC penalises scale and location, unlike Pearson.
  - dozken: GlobalPearsonLoss with running statistics scored 0.6864 against 0.6823 for the older-loss model. This is confounded with the reset period, and every global-loss run peaked at epoch 3.
- **Expected:** 0 to +0.001. **Cost:** about 0.7 GPU-h and 1–2 h of dev. **Pilot:** none worth running alone. At most, use it as one diverse teacher in rank 2. **Rank 6.**

## 2. Distributional heads (categorical over (k0, k1), ordinal, CRPS or quantile)
- **Output form matters:** the head must output the plug-in Σ|k|·k·p / Σ|k|·p × unit. The plain mean costs −0.011 (MEASURED earlier).
- **Evidence:**
  - Imani & White: the histogram loss helps through better-behaved optimisation, "not modelling extra information".
  - Stop-Regressing (Farebrother et al. 2024): the gains come mainly in RL, from noisy and non-stationary targets. Our labels are dense and stationary.
  - jy447: classification heads tie, and the discrete pair head is negative.
  - Ours: MDN scores 0.6726 against 0.6740 on H. The categorical probe gave +0.0004 ± 0.01.
- **D3 (MEASURED):** MDN's prediction correlation with the weighted-MSE models is 0.983–0.989, with equal-blend gains of +0.0011 to +0.0024 on H.
  - That is roughly seed-level diversity, which the brief puts at 0.985–0.992. Objective diversity is not clearly more diverse than seeds.
  - Same-run checkpoint pairs: 0.992–0.996.
- **CRPS or quantile losses** target the same conditional distribution. There is no reason they would beat cross-entropy on a 5–16 state grid.
- **Expected as a single model:** −0.002 to +0.001. Useful only as a teacher in rank 2. **Rank 7.**

## 3. Auxiliary, multi-horizon and self-supervised objectives
**For** (SOURCE):
- Trinh et al. (ICML 2018): auxiliary predict or reconstruct losses help RNNs under truncated backprop.
- Label Horizon Paradox (arXiv 2602.03395): training on proxy horizons beats the exact horizon. CSI500 LSTM IC ×10 went from 0.845 to 0.969 with naive horizon averaging, and to 1.029 with learned weights.

**Against** (this data):
- jy447: next-row prediction, MAE, CPC, MCR² (+0.0001) and representation distillation were all null, and DINO was −0.0175. The model uses about the last 500 rows, so long memory is not the bottleneck.
- Our own auxiliary heads never beat the baseline loss: jump/delta, 5-way state, hindsight y(t−25), `is_scored` and sequence mean.

**D2 (MEASURED):** no position decay in our models.
- All-valid WP by row band is 0.682 / 0.696 / 0.675 / 0.703 / 0.690 (ckbest), and weighted slopes are 0.98–1.03 in every band.
- dozken's state degradation and their state-reset or TBPTT fixes do not apply. **KILL.**

**Spread/parity auxiliary head: KILL.**
- The coarse parity tracker decays to 0.50 accuracy even from an oracle start, because s flips on only 97.95% of a6 events.
- jy447 (SOURCE): the spread is "unreadable at the scored rows".

**The only form not yet tried:** training-only heads for future targets y(t+25) and y(t+100), plus the sign of the next change of (y0 − y1), each at λ = 0.1 with |y(t+k)| + 0.1 weights.
- Expected 0 to +0.0015, central +0.0003. **Cost:** one 0.6 GPU-h arm, 1–2 h of dev. **Rank 5.**

**Self-supervised pretraining (TS2Vec, CPC, masked): KILL.**
- Labels are dense on 212M rows. SOURCE (search snippet, arXiv 2403.09809): masked pretraining gained +1.25% F1 at a label ratio of 1.0 against +5.53% at 0.01.
- The only unlabelled data that would matter (the test regime) is not available offline.

## 4. Distillation, privileged information and noise-robust losses
**Causal-ensemble distillation** (SOURCE):
- dozken distil160: 0.6888 against 0.6864 for the best single model, **+0.0025, P(>0) 0.980**. It also beat its own 2-model teacher (+0.0010, P 0.77).
- jy447: distilled students from 6 teachers gave **+0.00236 public**. Their pretraining labels are 100% teacher labels.
- This is plan item E4.1. **Rank 2, central +0.001** [+0.0003, +0.0025].
- Refinement: let one teacher use a different objective (an MDN or categorical head). It costs nothing extra and, per D3, gives at least seed-level diversity.

**Look-ahead teacher** (SOURCE):
- jy447: la50 +0.00132, 25-row teacher +0.00059, cross-fitted labels +0.0007; "the student's score falls as the teacher sees more".
- Cho & Hariharan (ICCV 2019): the most accurate teacher is often not the best; early-stopped teachers make better students.
- Privileged KD for online action detection, where the teacher sees future frames:
  - baseline 85.40 / 61.65 → plain distillation 85.98 / 62.72;
  - with a curriculum of teachers T1→T4 plus auxiliary nodes: 86.44 / 64.45;
  - teacher 87.94 / 66.91.

**NEW, rank 3: in-place dual-mode look-ahead distillation, one run.**
- **ASR evidence** (SOURCE: Dual-mode ASR, Yu et al.): streaming test-other WER 10.2 → **8.5** with in-place distillation, against **9.9** with a separate full-context teacher. The teacher output is stop-gradient and needs no extra forward pass.
- **Spec:**
  - Shared 2×128 highway trunk producing h_t.
  - Student: the existing head on h_t.
  - Teacher: h_t plus a zero-initialised FutureReader (jy447 design: [x, dx] of rows t+1..t+25 → 64 → five gated dilated convolutions, dilations 1/2/4/8/10 → 128), then its own head.
  - Loss = L_trainy(teacher; y) + L_trainy(student; ỹ), where ỹ = α·clip(y) + (1 − α)·sg(p_teacher).
  - α ramps from 1 to 0.5 over epoch 1. Weights stay |clip(y)| + 0.1 on the hard y. Never weight by |teacher|.
- **Cost:** about 1.3× an H128 run, roughly 0.8 GPU-h for the pilot plus 4 h of dev. Inference is unchanged.
- **Risks:**
  - The teacher's labels are in-sample. Earlier measured in-sample optimism was +0.003 ± 0.006.
  - The trunk might offload work to the future branch.
- **Extra mechanism (HYPOTHESIS):** the teacher's gradient pushes h_t to encode the current state needed to interpret the next 25 rows.
- **Expected:** 0 to +0.003, central +0.001.

**Noise-robust losses: KILL.**
- The metric up-weights the tails, so down-weighting them biases the fit away from g.
- MEASURED earlier: capped weights −0.001 to −0.003, y² weights −0.003 to −0.005.
- Denoising the labels with soft labels is the consistent alternative.

## 5. Per-regime heads and mixture-of-experts by tick class
- **Evidence:**
  - jy447: per-unit specialists +0.00067 public at first, later −0.0002 to +0.0001; MoE heads tie.
  - MarkBrezina: FiLM regime conditioning −0.0031.
  - Ours: per-class readout +0.0007 after the skeptic's adjustment.
- Hard-routed full experts cost nothing at inference, since one runs per sequence. But each sees a quarter of the data, and coarse direction AUC is stuck at 0.796–0.805 in all 9 cached models.
- **Expected:** heads +0.0007 (plan item E5); full experts 0 ± 0.002. **Rank 4.**

## 6. Weighting rows to match the hidden test mask
- **D1 (MEASURED, 150 valid sequences per class, half-split lookup tables):** target-derived state (joint tick state, rows since or until the change) predicts `is_scored` at AUC **0.64 / 0.64 / 0.70 / 0.72** for classes 0.125 / 0.241 / 0.469 / 0.657.
  - That is below the causal propensity's 0.81.
  - So weighting train rows by a target-based propensity offers nothing beyond the causal one. The causal one is pure covariate weighting, which leaves the optimum unchanged. Measured +0.0002 (CI includes 0). **KILL.**
- **The only lever is the true mask on valid** (plan item E2):
  - jy447: +0.00715 public, about 3/4 of it from scored rows, on a base that never saw valid.
  - dozken: 0.569 → 0.605 (valid-only).
  - Against: our hard fine-tune lost −0.008.
- **Rank 1 on evidence, central +0.001** [−0.003, +0.003]. Decide with the train-only test bed.

## Ranking (gains on H, honest base)

| # | Lever | Central [range] | Conf. | GPU-h | Inference |
|---|---|---|---|---|---|
| 1 | Valid scored-row fine-tune on a train-only base (E2) | +0.001 [−0.003, +0.003] | low–med | ~4 (shared bases) | 0 |
| 2 | Causal-ensemble distillation, one teacher with a different objective (E4.1) | +0.001 [+0.0003, +0.0025] | low–med | ~1.5 | 0 |
| 3 | Look-ahead distillation, **in-place dual-mode** (new) or separate (E4.2) | +0.001 [0, +0.003] | low | 0.8 pilot | 0 |
| 4 | Per-class heads (E5) | +0.0007 [0, +0.0015] | low–med | 0 | ~0, needs C change |
| 5 | Future-target auxiliary heads | +0.0003 [0, +0.0015] | low | 0.6 | 0 |
| 6 | Global running-statistics Pearson | +0.0003 [0, +0.001] | low | 0.7 | 0 |
| 7 | Categorical/HL-Gauss head (teacher only) | single −0.002 to +0.001 | low | 0.6 | 0 |

**Killed:** propensity weighting of train rows, robust losses, self-supervised pretraining, state reset or longer TBPTT (D2), spread/parity auxiliary heads, class-mix or worst-group reweighting.

**Decisive pilot set:** run everything in the plan's train-only test bed, scored on all 1,873 valid sequences (paired SE about 0.0006). Each arm is H128, 5 epochs, seed 42, compared against T0.
- A1: in-place dual-mode K = 25.
- A2: future-target auxiliary heads.
- A3: categorical-head teacher for #2.
- **GO** if Δ ≥ max(+0.0015, 1.5·σ_seed), Δ stays positive without sequence 1652 and the top 5, and the coarse class carries it. **STOP** if Δ ≤ +0.0005.
- New arms total about 2.2 GPU-h.

## Sources
- jy447: https://jy447.github.io/2026/10/24/alfa-connectome-notes/
- dozken: https://github.com/dozken/wunder (challenge-3 loss source and distil160 notes, local copies in research2\external\dl\dozken\)
- Label Horizon Paradox: https://arxiv.org/abs/2602.03395
- Stop Regressing: https://arxiv.org/abs/2403.03950
- Imani & White, histogram loss: https://arxiv.org/abs/1806.04613 and https://arxiv.org/html/2402.13425v2
- Trinh et al.: https://proceedings.mlr.press/v80/trinh18a.html
- Privileged KD for online action detection: https://arxiv.org/abs/2011.09158
- Dual-mode ASR: https://arxiv.org/abs/2010.06030
- Cho & Hariharan: https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html
- Menon et al.: https://proceedings.mlr.press/v139/menon21a.html
- Byrd & Lipton: https://proceedings.mlr.press/v97/byrd19a.html
- Self-supervised pretraining vs label ratio: https://arxiv.org/abs/2403.09809
- Numerai forum: https://forum.numer.ai/t/differentiable-spearman-in-pytorch-optimize-for-corr-directly/2287
- Atmaja & Akagi: https://arxiv.org/abs/2003.10724
- Ubiquant 1st place: https://www.kaggle.com/competitions/ubiquant-market-prediction/writeups/k-i-y-1st-place-solution-our-betting-strategy (search snippet only; the page would not render)

No Jane Street 2024 or Optiver winning write-up could be retrieved; Kaggle discussion pages render with JavaScript.

## Files
Scripts and outputs are in `D:\wnn_connectome_starterpack\next\research\arch2\objectives\`:
- `d1_mask_vs_target.py` / `.out`
- `d2_position.py` / `.out`
- `d3_lossdiv.py` / `.out` — its `resid_corr` column is dominated by y and should be ignored.

Working copies are in `C:\Users\janag\AppData\Local\Temp\claude\D--wnn-connectome-starterpack\abbd8ddf-1f65-4586-8cb7-d3f67a784e02\scratchpad\research3\objectives\`.