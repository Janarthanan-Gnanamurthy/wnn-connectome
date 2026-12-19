# Flat holds and extreme levels: literature review (2026-11-04)

Web research only. Nothing was trained, and no GPU or other file was touched.

**Bottom line.**
- Every idea below works through lever (b) of the brief: it lowers the variance of the training signal, or it adds an inductive bias, while keeping the |y|-weighted posterior mean p* as the optimum.
- None of them will make the output tick-flat. Flat holds and extreme levels appear only where the model's information really stops changing.
- Realistic gain per idea is +0 to +0.003.
- The two best candidates (C1, C2) are label and weight constructions. You can probe them on CPU from saved arrays (`next/labels/*causal_mean.npy`, `*LA*_la.npy`, `validC_moments.npy`, `next/cache/{ckbest,y,mask}.npy`), then test them in the short valid fine-tune (about 4 min for a 2x128 arm, per plan_20261103) before any pretraining run.

## Ranked candidates

| # | Candidate | Mechanism (one line) | Why it helps long holds and extremes | Evidence | Overlap with dead list | Cost (trainer / C) | Risk | Cheap first test |
|---|---|---|---|---|---|---|---|---|
| C1 | **Hold-restricted TD(λ) labels** ("martingale distillation") | Label = λ-return over later causal predictions of the *same hold*, with the current soft label at the hold's end | In a hold, later causal predictions estimate the same y with more evidence (wiggle corr +0.35). It penalises predictable revisions, not all movement, so it is TV done right. It uses no post-change information | Sutton 1988; Maystre & Russo, NeurIPS 2022 (TD-style targets beat direct regression on sample efficiency) | None. It differs from the LA teacher (raw future rows), CoLA and the learnability penalty | S: offline label from saved causal means; online variant is one reverse scan. C: none | Med: bootstrap bias, but λ→1 recovers today's label | CPU: WP and learnability of G^λ against LA by hold-age bucket; martingale-violation regression |
| C2 | **Rao-Blackwellised weights** (distil E\|y\|, not \|teacher\|) | Teacher head predicts m = E[\|y\| \| past, future]; student loss uses weights m with the teacher's \|y\|-weighted label | \|y\| is constant over a hold, so one random draw weights a whole 300-row hold. With m, effective sample size counts rows, not holds. Weight noise is highest in the coarse class | Menon et al., ICML 2021 (a Bayes teacher reduces objective variance). The consistency proof is my own derivation (below); I found no paper using exactly this | Partial: "never weight by \|teacher\|". The twist: m is a dedicated E\|y\| head, which stays consistent; \|E y\| does not | S–M: one teacher head, a third label channel, a loss change. C: none | Low–med | CPU: hold-clustered ESS and gradient-noise proxy under \|y\| vs m̂ (m̂ from LightGBM on saved labels and moments) |
| C3 | **Change-truncated, hold-age-adaptive look-ahead horizon** | K_t = min(K_max, rows to the next change). K_max = 50–100 when hold age ≥ 100 | Removes jump size and timing information (unlearnable) and keeps more same-level evidence deep in holds, where the residual is | Indirect: Label Horizon Paradox (2026); Ortiz-Jimenez et al., ICML 2023 (a too-predictive privileged signal hurts) | Partial: fixed-K sweeps and the unfinished curriculum. The twist is a per-row, event-defined horizon | S if assembled from saved K labels; M for a true truncated teacher (~34 min). C: none | Med: truncation may remove the useful "jump reveals old level" part | CPU: same information vs learnability plane as C1 for the assembled label |
| C4 | **Future-feature hallucination** (hint KD on the teacher's FutureReader) | Aux head regresses the stop-gradient future-window embedding z_t from the student's h_t (L2, λ≈0.1) | Gives a 64–128-dim per-row target that keeps moving inside long holds, where the scalar label is flat | FGIT, AAAI 2021: hidden-state KD +0.6–1.3 BLEU (Zh-En); CUSIDE, Interspeech 2022: simulated future CER 7.15→6.14; TRN, ICCV 2019 | Partial: jy447's "representation distillation" and next-row/CPC losses were null. The twist: the target is the task-trained *future* encoder | M: frozen teacher runs online, ~1.3x training time. C: none | Med–high | Frozen probe: ridge h_t→z_t on ~100 H sequences, R² of the head-relevant projection |
| C5 | **Event-clocked COPY/UPDATE side GRU** (HM-RNN with given boundaries) | Small GRU steps only on change or quote-event rows and copies its state otherwise; feeds the main GRU and head | F settles within ~8–16 quote changes, which is a few event steps but hundreds of rows. Gives an exact hold of the level belief and short gradient paths | HM-LSTM, ICLR 2017 (PTB 1.24 vs 1.29 bpc); Skip RNN; Phased LSTM; Kolm et al. 2023 (horizon ≈ 2 price changes) | Partial: lattice and sticky-HMM heads sat on the row-clocked state; hold-anchored ridge inputs were null | M: gather, packed cuDNN, scatter and forward-fill. C: `if(flag) step()` makes inference faster | High: all mixers tie | CPU: LightGBM on the student residual with last-8-event features, age ≥ 100 rows |
| C6 | **Teacher-trajectory multi-horizon aux heads** | Training-only heads for LA label(t+25), LA label(t+100) and causal label(t+100) | Makes the state encode where the level goes when the hold ends (mean reversion). Lower variance than raw y(t+k) heads | TRN; Trinh et al., ICML 2018; Kolm et al. 2023 (multi-horizon) | Partial: event, hazard and jump heads hurt; jy447 next-row was null | S. C: none | Med | Frozen ridge h_t→future labels; check headroom at age ≥ 100 |
| C7 | **Recurrent DropConnect (AWD weight-drop) in the valid fine-tune** | Drop W_hh entries once per batch (works with cuDNN), p 0.1–0.3 | The fine-tune is small and in-regime. It regularises exactly the recurrent dynamics that set hold persistence | AWD-LSTM, ICLR 2018; Zoneout, ICLR 2017 | None listed | S. C: none | Low–med | Direct: two fine-tune arms (~4 min each) |

## Details

**C1: hold-restricted TD(λ) labels.**
- **Label.** Let q be a causal prediction: the saved causal-teacher mean (offline), or the student's own stop-gradient output (online). Let Z be today's soft label. Scanning backwards:
  - G_t = Z_t if the target changes at t+1;
  - otherwise G_t = (1−λ)·q_{t+1} + λ·G_{t+1}.
- **Consistency.** Inside a hold y_{t+n} = y_t, and the "still in the hold" indicator is known causally at t+n. If q is a |y|-weighted posterior, the tower property gives E[|y_t|·q_{t+n}·1{hold} | past_t] = E[|y_t|·y_t·1{hold} | past_t]. This is the same argument that makes the LA teacher consistent, so with |y| weights the fixed point is still p*.
- **What it adds.** G uses only *same-level* future evidence, discounted geometrically. λ=0.97 has a half-life of 23 rows; λ=0.99 has 69. It never sees the post-change rows, where the LA teacher's unlearnable jump information lives.
- **Why it fits flat holds.** The condition it enforces, that revisions are unpredictable, is the forecast-efficiency (martingale) condition of Nordhaus 1987. Unlike TV or freezing (both dead), it allows evidence-driven movement.
- **Literature.**
  - Sutton (1988) argues that TD prediction is more accurate than outcome-supervised learning on multi-step problems.
  - Maystre & Russo (NeurIPS 2022) fit survival models to their own next-state predictions. They report better sample efficiency than direct regression of the observed outcome, with the caveat that the state must be Markov. A GRU state is approximately Markov.
- **Probe (CPU).**
  - Build G^λ from `validC_causal_mean.npy` (change flags from y), λ ∈ {0.8, 0.9, 0.97, 0.99}, Z = the LA label. Per hold-age bucket, compare WP(G, y) and learnability corr_w(G, ckbest) against the LA label.
  - Martingale test: regress p_{t+25} − p_t (same hold) on [p_t, age, p_t − p_{t−25}], out of fold. R² > 0 means the student violates it today.
  - **Go** if G recovers at least half of LA's WP gain at age ≥ 100 rows with higher learnability. Then run a fine-tune arm with label 0.5·G + 0.5·current.
  - [Sutton](https://link.springer.com/article/10.1007/BF00115009), [Maystre & Russo](https://proceedings.neurips.cc/paper_files/paper/2022/hash/455e1e30edf721bd7fa334fffabdcad8-Abstract-Conference.html)

**C2: Rao-Blackwellised weights.**
- **Setup.** Train a teacher head m_t ≈ E[|clip y| | x_{≤t+K}] with plain MSE. Then minimise Σ m_t·(p_t − T_t)², where T is the teacher's |y|-weighted label. Apply the correlation term with m weights too.
- **Why it is consistent.** Both T and m are functions of what the teacher sees. So E[m·T | past] = E[|y|·y | past] and E[m | past] = E[|y| | past], and the optimum is still p*.
- **Why |teacher| failed.** |E y| ≠ E|y|. A row that is ±k with equal odds gets zero weight. That explains the earlier "never weight by |teacher|" result without ruling this out.
- **What it fixes.** Zero-target rows get their expected weight, a consistent replacement for the +0.1 floor. A long hold stops being one 0-or-large draw (jy447: 50-row error stretches correlate 0.72 with the previous one, so today the effective sample size counts holds). The mix w = 0.5·|y| + 0.5·m is also consistent.
- **Literature.** Menon et al. (2021) show that a Bayes teacher lowers the variance of the empirical risk, and that an imperfect one trades bias for variance. I found no paper that Rao-Blackwellises *weights*, so treat this as a derivation.
- **Probe (CPU).**
  - Fit m̂ with LightGBM on [LA label, causal mean, `validC_moments.npy`, tick class, hold age], cross-fitted over valid folds.
  - Per class, compare the hold-clustered ESS (Σ_h W_h)²/Σ_h W_h² and the noise proxy Σ w²(p−L)²/(Σw)² under |y| against m̂.
  - **Skip** if the ESS gain is under 1.3x.
  - [Menon et al.](https://proceedings.mlr.press/v139/menon21a.html)

**C3: change-truncated, hold-age-adaptive horizon.**
- **Where the teacher's edge comes from.** The LA teacher's information over the student comes from two places:
  - same-level evidence;
  - the next jump, which reveals the old level because E[jump | k] ≈ −0.9(k+2).
- **Hypothesis.** The second source is what the student cannot absorb ("the student falls as the teacher sees more"). Ortiz-Jimenez et al. (2023) find that when privileged information is too predictive, privileged-information methods do worse than no-PI baselines. The Label Horizon Paradox argues that the best proxy horizon varies with the signal/noise balance.
- **Build it.**
  - Offline: for each row take the largest saved K ≤ rows to the next change (floor 5). Use K = 50–100 when hold age ≥ 100 and the remaining hold is at least K. Regenerate missing K labels by teacher inference if needed.
  - Properly: mask FutureReader inputs past the next change.
- **Probe.** Use the same information/learnability plane as C1.
  - [Ortiz-Jimenez et al.](https://proceedings.mlr.press/v202/ortiz-jimenez23a.html), [Label Horizon Paradox](https://arxiv.org/abs/2602.03395)

**C4: future-feature hallucination.**
- **Evidence.**
  - FGIT distils full-sentence encoder states into a causal wait-k encoder with an L2 hint at weight 0.1. On Zh-En, k=9 went from 39.22 to 40.25 BLEU and k=5 from 37.31 to 38.63, compared with the same model without the teacher.
  - CUSIDE predicts future frames with an L1 loss and feeds them back. CER went 7.15 → 6.14 with 400 ms of history, but only 5.94 → 5.83 with 800 ms. The gain shrinks as history grows, and our GRU has long history.
  - TRN's future-anticipation decoder improved online action detection (I did not verify the exact ablation numbers).
- **The twist versus jy447's null "representation distillation".** The hint target is z_t = FutureReader(x_{t+1..t+K}) itself, the part of the future the teacher learned to read. Optionally, pass ẑ_t through the frozen teacher head.
- **Probe.** Dump h_t and z_t for about 100 H sequences and fit a ridge regression. If the head-relevant projection w_T·z is already decodable with R² at or above the student's own R² against the LA label, skip.
  - [FGIT](https://arxiv.org/abs/2012.12465), [CUSIDE](https://arxiv.org/abs/2203.16758), [TRN](https://openaccess.thecvf.com/content_ICCV_2019/html/Xu_Temporal_Recurrent_Networks_for_Online_Action_Detection_ICCV_2019_paper.html)

**C5: event-clocked COPY/UPDATE branch.**
- **Design.** HM-RNN's COPY keeps the upper-layer state between boundaries without loss, unlike leaky GRU gates (PTB 1.24 vs 1.29 bpc for a layer-norm LSTM). Our boundaries are given (change flags or quote codes), so no detector is needed.
- **Related work.** Skip RNN and Phased LSTM report equal or better accuracy with conditional updates. Kolm et al.'s effective LOB horizon of about two price changes says event time is the natural clock.
- **Why it ranks low.** jy447's delta-memory and state-attention blocks and our hold-anchored inputs were all null.
- **Probe (CPU).** If last-8-event features cannot explain the student residual at age ≥ 100 rows (< +0.001), skip.
  - [HM-RNN](https://arxiv.org/abs/1609.01704), [Skip RNN](https://arxiv.org/abs/1708.06834), [Phased LSTM](https://arxiv.org/abs/1610.09513), [Kolm et al.](https://ideas.repec.org/a/bla/mathfi/v33y2023i4p1044-1081.html)

**C6: teacher-trajectory aux heads.**
- **Idea.** Predicting *teacher* labels at t+25 and t+100 is a lower-variance version of the future-y heads proposed in the October round. Raw-y, jump and hazard heads hurt; this is the one auxiliary form not yet tried.
- **Support.** TRN's anticipation and Trinh et al. (auxiliary losses help RNNs under truncated BPTT).
- **Expected gain.** +0.0003 central (the October estimate).
  - [Trinh et al.](https://proceedings.mlr.press/v80/trinh18a.html)

**C7: recurrent DropConnect.**
- **Idea.** AWD-LSTM's weight-dropped recurrent matrices regularise the hidden-to-hidden dynamics and stay compatible with black-box cuDNN kernels. Zoneout, which randomly preserves hidden units and so is literally a stochastic "hold", needs a non-cuDNN loop and is therefore too slow here.
- **Inference.** Scale W_hh by (1−p), or use the rescaled training form.
- **Why it is first among the cheap tests.** The fine-tune is the stage with little, in-regime data, so it is where regularisation could matter. Each arm costs about one fine-tune (about 4 min at 2x128).
  - [AWD-LSTM](https://arxiv.org/abs/1708.02182), [Zoneout](https://arxiv.org/abs/1606.01305)

## Competition intel (public, as of 2026-11-04)

- **No top-team write-ups yet.** The rules bar sharing code or strategy before 15 Nov. The XArhaanshX and NIKITA repos are placeholders or gone.
- **jy447 (rank 66 of 5,334, 0.664539 public).**
  - Look-ahead labels were "the one family that consistently paid"; the 100-row teacher scored −0.0003. The scored-row valid fine-tune gave +0.0071.
  - Null or negative: bid/ask mirroring (as data, as TTA, corrected), MLP heads, delta memory, state attention, a Transformer student.
  - Errors run in long stretches: correcting each sequence's level with the true targets would be worth +0.029, yet nothing visible predicts these runs (correlation ≤ 0.03). Train and valid are different regimes (AUC 0.993).
- **MarkBrezina.** Hard holding and fixed smoothers hurt. A *learned update gate* is untested, which C1 and C5 partly cover.
- **dozken (0.6221 public).** GRU 2x192 with a sequence-level Pearson loss.
- **Earlier Wunder challenges** (RNN Challenge 2025, Predictorium). Only community GRU or LSTM ensembles are public; there are no winner write-ups.

[jy447](https://jy447.github.io/2026/10/24/alfa-connectome-notes/), [MarkBrezina](https://github.com/MarkBrezina/WunderConnectome), [dozken](https://github.com/dozken/wunder), [XArhaanshX](https://github.com/XArhaanshX/WunderFund-Quant-Dev-Challenge)

## Training-data levers (brief)

- **Mirror or instrument-swap augmentation:** dead per jy447, and TTA would double inference time.
- **Regime-matched replay** (weighting train sequences by a train-vs-valid classifier): jy447's replay gave +0.0004 on its gate and about 0 public. With AUC 0.993 the weights collapse. Low.
- **Born-again generations:** pure-teacher labels gave jy447 +0.0005, and repeated self-distillation over-regularises (Mobahi et al. 2020). Low.
- **Patient function matching** (Beyer et al., CVPR 2022): only matters with input augmentation, and then the teacher must run online. Low.
- **Weight-drop:** see C7.

## Probably not worth it

- **TRAM or dual-mode privileged-information networks:** essentially CoLA (+0.0008, noise).
- **Sequence-level KD (Kim & Rush):** for per-row regression it reduces to output matching.
- **CRD or relational KD:** built for classification embeddings; jy447's representation distillation was null.
- **Distilling the backward model (0.99):** maximal unlearnable variance, and K ≥ 50 already hurts.
- **Segment-mean teacher labels:** effective K = hold length. C1 is the discounted, controlled version.
- **Neural CDE, ODE-RNN, GRU-ODE-Bayes or NJ-ODE:** on a regular row grid these reduce to decay gates, which the lattice filter already had.
- **KalmanNet or switching LDS:** overlap with the sticky-HMM and lattice filters, which tied.
- **Gated DeltaNet or TTT layers:** delta memory was null at jy447, and every mixer ties.
- **Heteroscedastic NLL or β-NLL:** reweights rows away from |y|, and MDN heads were tried.
- **Hawkes or queue-reactive models, micro-price, queue imbalance:** need queue sizes and timestamps; decoded book features gave at most +0.001.
- **DeepLOB, TransLOB, TLOB or HLOB front ends:** these are architectures, and those tie here. TLOB reports weak generalisation across market conditions. Kolm et al. and Briola et al. tie the gains to inputs (order flow) and microstructure (tick size), not to the network.
- **Zoneout proper, heteroscedastic dropout (Lambert et al. 2018):** a non-cuDNN loop, with low-data image and MT evidence only.

## Sources (not linked above)

- [Nordhaus 1987](https://econpapers.repec.org/RePEc:tpr:restat:v:69:y:1987:i:4:p:667-74) (in 50 of 51 tests, real forecasters' revisions were positively autocorrelated, i.e. they were too smooth), [Beyer et al.](https://arxiv.org/abs/2106.05237), [Collier et al. TRAM](https://proceedings.mlr.press/v162/collier22a.html), [Lambert et al.](https://arxiv.org/abs/1805.11614), [Neural Hawkes](https://arxiv.org/abs/1612.09328)
- [Briola et al.](https://discovery.ucl.ac.uk/id/eprint/10218102), [TLOB](https://arxiv.org/abs/2502.15757), [Privileged Features Distillation](https://arxiv.org/abs/1907.05171) (output-level, which we already do)
- [Cho & Hariharan](https://openaccess.thecvf.com/content_ICCV_2019/html/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.html), [PKD for online action detection](https://arxiv.org/abs/2011.09158), already used in the October round.
- **Unverified.** I did not read the exact ablation tables for TRN or Hoffman et al. (CVPR 2016, modality hallucination). The FGIT and CUSIDE numbers come from the papers' own tables.
