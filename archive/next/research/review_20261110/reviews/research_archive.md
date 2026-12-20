# research_archive: what the written research and plans proposed, what happened to each idea, and what is still untested

Reviewer key: `research_archive`. Date 2026-11-10. Read-only review; no training, no GPU, no uploads.
"M" = `C:/Users/janag/.claude/projects/D--wnn-connectome-starterpack/memory/connectome-competition-state.md`.
FACT = seen in a file (path given). INFERENCE = my reading.

## 0. Sources actually available

| Source | State |
|---|---|
| `next/research/**` (arch2/final 12 reports, plan_20261030, picks_20261030, plan_20261103_distmatch, flat_holds, loss/, labels/, skeptic_*, arch2/objectives, synth) | read in full |
| `next/README.md`, `next/REGA_README.md`, `next/LAB_README.md`, `next/runs/allvalid_20261110/REPORT.md`, `next/runs/pod_arch_20261028/RESULTS.md` | read |
| Session scratchpad `abbd8ddf…/scratchpad/research2/external/` (jy447_notes.txt, repo metadata of dozken / MarkBrezina / krish-rRay23) | read; only this folder survives |
| `abbd8ddf…/scratchpad/{research, research3, research4, research5, reports, reports2, reports3, critic}` and `cc3138c0…/scratchpad/{research6, research7, research8}` | **all empty (0 files)**. The probe scripts and outputs they held (decoder, spread probes, research5 plateau-breaker probes, research7 fine-tune probes, research8 pick portfolio) are gone; only M's one-line summaries and the copies in `next/research/` remain. |

Consequence: several kills in M can no longer be audited (see section 6).

## 1. Bottom line

1. **Not found: no idea in the archive is of the size of the gap (+0.0071 to #10).** Every pot of that size that the documents identified was probed and the readable part measured at about zero: true spread (+0.030 on H, M 10-28; jy447 says +0.06), per-sequence level (+0.029 jy447, +0.0067 M), hindsight correction (+0.004 with true labels, 0 realistic), big coarse-jump direction (+0.0079 for fixing 10 % of wrong rows; 16 probes negative).
2. What the archive still holds is a handful of never-run or wrongly-closed items worth **+0.0002 to +0.001 each**. Stacked honestly they give about **+0.001 to +0.002 (LB ~0.666-0.667)**, not 0.672.
3. The most useful things I can add are (a) which earlier kills do not survive the later facts, (b) the ten untested items ranked with a decisive test each, (c) a full replication table against jy447's notes, (d) one small CPU check of a proposed yardstick (section 5).

## 2. Catalogue of proposed ideas and their fate

Fate codes: **GPU** = trained here; **LB** = also scored on the leaderboard; **CPU** = killed (or bounded) by a no-training probe; **ARG** = killed by argument or by a quoted source only; **NEVER** = never evaluated.

### 2.1 Labels and teachers

| # | Idea (document) | Fate | Evidence |
|---|---|---|---|
| 1 | Scored-row fine-tune of a train-only base (sweep_objectives §6, README §4) | GPU + LB, core | 0.65662 → 0.65765; later pre-only 0.66195 vs fine-tuned 0.66505 = +0.0031 (M 11-09) |
| 2 | Causal-ensemble distillation in pretraining (plan.md A3, sweep_objectives §4) | GPU + LB, core | D1 0.65980 (+0.0022) |
| 3 | Separate look-ahead teacher K=25 (plan.md runner-up) | GPU, core | teacher H 0.758 |
| 4 | CoLA in-place co-teacher, stop-gradient (plan.md §2, design_conv) | GPU | +0.0008 vs T0, seed spread 0.0019 → noise |
| 5 | CoLA γ=0.5 trunk gradient / shared-trunk dual mode (design_objective, design_attention arm B) | partly GPU | LAe2e (γ=1) used as a teacher (0.7580); never scored as an in-place student |
| 6 | Reader-off self-distillation control A0 (judged.md) | NEVER | not needed after #2 |
| 7 | Soft-label fine-tune 0.2·y + 0.8·cross-fitted label (design_objective stage B) | GPU, 2x128 only | `runs/ftD1_H_xfit_LAe2e_…/metrics.jsonl` e1-6 0.6750/0.6763/0.6764/0.6763/0.6770/0.6767 vs hard 0.6738/0.6753/0.6763/0.6758/0.6763/0.6767; never run on a wide model |
| 8 | Cross-fitted look-ahead labels on valid | GPU | worse as labels: 0.7721 vs 0.7768 |
| 9 | Longer horizons LA50 / LA100 | GPU | all-valid non-fine 0.6006 / 0.5998 vs 0.6015 (LA25) on 2x256 |
| 10 | Teacher weight 0.25 / 0.75 / 1.0 | GPU | 0.6758 / 0.6765 / W1 −0.001; 0.5 best |
| 11 | 8 causal teachers | GPU | 0.6768 vs 0.6774 |
| 12 | Bigger causal teachers (Big2) | GPU + LB | 4x256: 0.66431 → 0.66439 |
| 13 | Gen-2 teachers (Big3) as labels | NEVER (labels on disk: `next/labels/trainBig3_causal_mean.npy`) | teacher mean all-valid 0.6046 vs Big2 0.6027 |
| 14 | Bigger look-ahead teacher (3x256) | GPU | 0.757998 vs 0.757982 → window-limited |
| 15 | Short-horizon teachers K5 / K10, horizon curriculum, learnable teacher LB03 / LB1 (plan_20261103 E1-E3) | **NEVER as students** | teachers trained (0.696 / 0.715 / 0.754 / 0.741); students killed mid-pretrain when the user redirected the round |
| 16 | Ranking-loss student / teacher for a quantile-mapped output | GPU | QM penalty −0.066 in every arm |
| 17 | Quantile map, staircase, level decoders as the shipped output | CPU, sound (bound: corr(g(info), y) ≤ corr(E[y∣info], y)) | −0.03 to −0.065 |
| 18 | Hold-restricted TD(λ) labels (flat_holds C1) | GPU + LB | 0.66453 (−0.0005) |
| 19 | LA + TD mix | GPU | all-valid non-fine −0.0010 |
| 20 | Rao-Blackwellised weights, E∣y∣ from a teacher head (flat_holds C2; = "soft ∣y∣ weights" of the 10-27 workflow) | CPU proxy (R² 0.23, 7 of 8 gates; files gone); never trained | — |
| 21 | Change-truncated look-ahead horizon (flat_holds C3) | CPU proxy only | dropped because TD97 "dominated" it on the learnability plane; that plane then failed to predict the TD students |
| 22 | Future-feature hallucination (C4) | NEVER | — |
| 23 | Teacher-trajectory auxiliary heads (C6) | NEVER (closest: MTP, #31) | — |
| 24 | Truth mixed into labels | GPU | sign(y)·∣L∣ −0.010; smoothed 15 % −0.0015; 50 % raw on two classes −0.0046; α=0.15 raw never run |
| 25 | Attention / recurrent / fully convolutional look-ahead teachers (sweep_transformers rank 4, sweep_recurrent 5, sweep_conv F′) | NEVER | made moot by #14 |
| 26 | Born-again labels (plan_20261030 C4) | CPU proxy | proxy ≤ ft3; jy447 public −0.00057 for own-OOF labels |
| 27 | Predicted-mask / propensity weighting of train rows (loss/e2*, plan_20261030 C3) | CPU proxy | `loss/e2f.log`: PI1/PI2 +0.0004..+0.0006 n.s. vs true-mask W2 +0.0014..+0.0017; jy447 pseudo-scored rows 0 public |
| 28 | Domain-importance weighting, regime-matched replay | CPU + ARG | ESS 10.8 of 2,500; ft hurts train seqs −0.005; jy447 replay +0.00003 public |

### 2.2 Losses and heads

| # | Idea | Fate | Evidence |
|---|---|---|---|
| 29 | Global / batch weighted-Pearson loss (sweep_objectives §1) | GPU, 2 seeds | −0.0018 |
| 30 | Distributional heads: MDN, categorical plug-in, lattice filter, regime-switching, level CE, HL-Gauss, CORAL, hypersphere prototypes (§2) | GPU (+ LB for one) | all tie; prototype head with a 13-epoch fine-tune LB 0.65554; at 3x320 with the short fine-tune non-fine negative |
| 31 | Future-target / multi-horizon auxiliary heads (§3, sweep_evidence 5) | GPU (MTP) | fine-tune 0; from pretraining −0.0017 / −0.0024 (2x128, one seed) |
| 32 | Robust losses, capped or y² weights | CPU readout proxies + ARG | −0.001 to −0.005 |
| 33 | ∣y∣^p peak weighting | CPU preview only | reach 0.36 → 0.47, false alarms ×1.5 |
| 34 | Self-supervised pretraining | ARG + jy447 | — |
| 35 | Per-class heads, coarse specialist, coarse mixture, adapters (§5, design_objective) | GPU, two seeds for the last | noise or negative |
| 36 | Class-weighted fine-tune | GPU | non-fine −0.0004 / −0.0019 |
| 37 | Unscored weight u → 0 / u = 1 | CPU proxy / GPU | −0.0006..−0.0028 / −0.0010 |
| 38 | Structured spread/move head | GPU | −0.008 |
| 39 | Per-target specialists | GPU pilot | −0.0012 at 2× compute |
| 40 | Spread / parity auxiliary head | CPU | tracker decays to 0.50 |

### 2.3 Architectures and inputs

| # | Idea | Fate | Evidence |
|---|---|---|---|
| 41 | Sliding-window Transformer student (sweep_transformers rank 3) | first ARG (jy447), then GPU | pretrain H 0.6773 (+0.0013), fine-tune −0.0010 |
| 42 | minGRU stack (sweep_recurrent 4) | first ARG, then GPU | pretrain 0.6773, fine-tune +0.0002 |
| 43 | Mamba-2 / SSD | GPU | fine-tune −0.0024 |
| 44 | TCN + GRU + local attention hybrid (sweep_conv C, design_attention arm A) | frozen probes, then GPU | −0.0018 |
| 45 | Event-slot attention | frozen probes (−0.0006..−0.0030), then GPU | 0.6792 vs 0.6798 |
| 46 | Pure TCN, Informer, PatchTST, iTransformer as the deployed model | ARG | Informer cannot stream; small CNN on valid only 0.6506 |
| 47 | Deep-transition GRU (sweep_recurrent 1) | GPU pilot (2 epochs, 2x128) | −0.0017, CI [−0.0059, +0.0009] |
| 48 | Gated-feedback / untied deep transition | NEVER | — |
| 49 | Slow-memory branch, multiscale EMA inputs (sweep_recurrent 3) | CPU (`loss/e4_eval2.log` −0.0012..+0.0002) + one interrupted member | m2 H 0.6691 vs 0.6719 |
| 50 | Canon-style short convolutions, learned FIR front (sweep_conv A) | NEVER | jy447 fronts ≈ 0 |
| 51 | **"GRU-former": GRU blocks with gated feed-forward sub-layers (sweep_transformers rank 2, sweep_evidence 3)** | **NEVER** | every block trained here is GRU-only |
| 52 | Event-clocked side GRU (flat_holds C5, sweep_recurrent dual-rate) | GPU + LB (Hold & Strike) | 0.66419 (−0.0009) |
| 53 | Strided multi-rate GRU | ARG | — |
| 54 | Width and depth: 2x320, 3x256, 4x256, 3x320 | GPU + LB | closed twice on H, then +0.0013 / +0.0007 / +0.0007 on the LB |
| 55 | 3x352 | GPU + LB at batch 128 only | 0.66453; LAB_README specified batch 64 |
| 56 | 3x384 with cheaper gates (plain, resscale, low-rank) | GPU + LB | all lose (0.66425) |
| 57 | **3x384 / 3x352 highway with int4 weights (REGA_README)** | **NEVER** (no `pod_regA*` run exists) | — |
| 58 | Dropout 0.2-0.25 with 10 epochs; crop augmentation in pretraining (REGA_README lanes A1-A3) | NEVER | crop in the fine-tune −0.0008; 12 epochs without extra dropout LB −0.0017 |
| 59 | i0-only inputs, dropping the i1 book | GPU | −0.012; −0.0006 |
| 60 | Decoded book, spread readers, gap proxies, path / liquidity / indicator features, LightGBM gating | CPU stackers | all ≤ noise |

### 2.4 Fine-tune stage, inference, process

| # | Idea | Fate | Evidence |
|---|---|---|---|
| 61 | Lower lr, longer chunks, more epochs, all-valid fine-tune | GPU + LB | CH2000 ~0.6595; all-valid 0.66156 / 0.66135 |
| 62 | Earlier pretrain parent, layer-wise freezing, anchors (L2-SP / KD / EMA), regime hedge (plan_20261030) | CPU proxies on existing weights | ≤ +0.0002 |
| 63 | Epoch soups | CPU | H 0.6797-0.6799 |
| 64 | **Fine-tune seed soup** | NEVER | — |
| 65 | Recurrent weight-drop in the fine-tune (flat_holds C7) | NEVER | — |
| 66 | **5-fold chain-grouped gate (README §4, plan_20261030 G1)** | **NEVER run** (no `kfold_*` / `gate_*` runs except the dry rehearsal) | — |
| 67 | One-stage joint training with scored weighting | LB (0.65662 vs 0.65765) + ARG | within LB noise |
| 68 | Test-time adaptation, hindsight correction, retrieval memory, smoothing, per-bucket calibration, chain carry | CPU | all ≤ 0 or rule-violating |
| 69 | Ensembles / blends | H + 1 LB + all-valid means | 0.66220; 4-model mean +0.0004 |
| 70 | C engines fp16 / int8 / int4 | built + LB | int4 0.66499 in 34m47s |
| 71 | Pick portfolio (picks_20261030) | superseded by the auto-pick rule | — |

## 3. Were the kills without a real training run sound?

Later facts used: total H is unreliable below ~0.003; the fine-tune gain is valid-domain adaptation; the LB rewards pretrain capacity that H after the fine-tune cannot see; the pretrain-only upload put the fine-tune at +0.0031.

**Sound (no action):**
- #17 distribution-matched outputs: a mathematical bound plus in-sample fits that still lose 0.064.
- #26, #27, #28, #37 (u → 0), #62: each proxy is weak on its own (total H, 256 sequences), but each has an independent external null in jy447's notes (own-OOF labels −0.00057 public; pseudo-scored rows and replay 0 public; unscored weights 0-1 swept; LoRA / LP-FT / LwF / WiSE-FT / SWA all worse on their 5-fold gate).
- #32, #34, #40, #46, #53: argument plus consistent measurements.
- #60 feature stackers: a stacker on the GRU's residual cannot answer "would the GRU use it if trained on it" (the user's own objection in the i1 case). The retrain evidence is jy447's only ("1,566 hand-made features, decoded queues: 0 for the GRU"). Accept, with that caveat.

**Not sound in the light of later facts:**

| Kill | Why it does not hold | Consequence |
|---|---|---|
| #41-#45 architecture families "closed: fine-tune peak equals the GRU on H, bar +0.004" (`runs/pod_arch_20261028/RESULTS.md`: "the ceiling sits in the fine-tune step, not in the backbone") | The same criterion closed 3x256 (H +0.0000) and 2x320, which then gave +0.0013 and more on the LB. The Transformer and minGRU had the best pretrains of their day (+0.0013) with 2.4-2.5M parameters against the control's 1.19M. They were never put on the all-valid table. | They are comparable to a GRU of equal parameters (4x256: pretrain H 0.67665), not shown better or worse. No lever without a C engine, but "loses" is not established. |
| #7 "soft fine-tune labels add nothing" | Tested at 2x128 only, read at epoch 6. At epochs 1-2, the epochs wide models ship, the soft arm led by +0.0012 / +0.0010. Wide models overfit hard labels after epoch 2; the soft-label arm was never run there. | Untested where it matters (item 3 below). |
| #61 all-valid fine-tune (two LB losses) | Both runs changed the amount of fitting as well as the data (epoch 3 with 16 % more steps; 6 epochs at lr 5e-5). M now reads both as "LB-noise-level". A step-matched run was never made. | Small positive expectation (item 4). |
| #21 change-truncated horizon | Killed by the "learnability" plane, which M (11-04) records as not predicting the TD students. | Low prior anyway (TD lost on the LB). |
| #15 short-horizon teachers | No verdict at all. | Item 6. |
| #69 ensembles, LB part | The uploaded blend paired the epoch-3 control with a regime model taken at **epoch 5**. Long hard-label fine-tunes lose ~0.003 on the LB (CH2000). With prediction correlation 0.989, two equal members should gain about +0.0019 (variance arithmetic), which matches the H gain (+0.0011 over the member mean). The LB result (−0.00015) is what a +0.0015 blend gain minus a ~0.003-weaker member would give. | The test did not show that blending gains nothing. The conclusion still stands on other grounds: distilled same-family members correlate 0.995-0.9995 (expected gain ≤ +0.0008), the all-valid 4-model mean is +0.0004, and a second 3x320 does not fit the time limit. The user has also ruled blends out. |
| #54 "capacity is not the limit" (10-27 to 10-29) | Refuted by the LB; already corrected in M. | — |
| #47 deep transition, #31 MTP from pretraining, #49 multiscale | Single-seed 2x128 pilots at −0.0017 on total H, with seed noise 0.0019: inconclusive, not negative. | Priors are low; I would not reopen them. |

**A caution in the other direction.** On the all-valid table, five models with more parameters or better train fit than the 3x320 (HS1 7.9M, HS2 5.6M, 3x352, low-rank 3x384, 4x256) all sit at −0.0004 to −0.0009 non-fine (`runs/allvalid_20261110/REPORT.md`). The capacity lever may be near its end; the planned 3x384 should be expected at +0.0003 ± 0.0007, not +0.001.

## 4. The ten most promising ideas that were never properly tested

Ranked by expected gain per unit of cost. Expected LB gains are my estimates (INFERENCE).

| # | Idea | Why it is still open | Expected LB | Cost | Cheapest decisive test |
|---|---|---|---|---|---|
| 1 | **3x384 highway with int4 GRU and gate matrices; 3x352 at batch 64** (REGA_README) | Never trained: every 3x384 so far had a cheaper gate. int4 was free on the LB (0.66499 vs 0.66505). | +0.0003..+0.0010 | 1 pod, ~2.5-3 h, ~$2; platform 38-44 min | Pretrain all-valid non-fine ≥ 0.6053 (ref 0.6043, SD 0.0004) and fine-tune epoch 2 non-fine H not worse |
| 2 | **Causal teacher larger than the student** (e.g. 3x512 highway, never deployed) feeding the label's causal half | Every causal teacher so far was at most the student's size (Big2 = 3x256 + 4x256 for a 3x320 student), and the student beats them (0.6043 vs 0.6027). The one LB pair where the teacher was far bigger than the student gained: 2x128 with Big2 labels 0.66066 vs D1 0.65980 (confounded by epochs). "Gen-2 saturated" compared same-size generations only. | 0..+0.0015; about 20 % chance of ≥ +0.001 | Decision is free: it rides on item 1. Then +3 h teacher, +1.5 h student, ~$4 | If 3x384 does not beat 3x320 on all-valid by ≥ +0.001, drop this. If it does, train the 3x512 teacher and require teacher all-valid ≥ +0.002 before a student run |
| 3 | **Soft-label fine-tune (0.2·y + 0.8·teacher) on the 3x320**, read at epochs 2-3 | jy447's actual recipe; here only 2x128, read at epoch 6. `ft_distill.py` and valid labels exist (`labels/validC_causal_mean.npy`, `validLA_LAe2e_la.npy`, `xfit_LAe2e/`). | −0.0003..+0.0008 | 2 fine-tunes, ~10 min pod or ~45 min laptop | Non-fine H at epochs 2 and 3 vs the control, drop-best-3 ≥ 0 |
| 4 | **Step-matched all-valid fine-tune** (same optimiser steps as the R-only epoch 2) | Earlier losses confounded with schedule; jy447: halving the fine-tune data costs 0.0018, so +16 % ≈ +0.0004; jy447 ships full-data fine-tunes | +0.0004 ± 0.001 | 1 fine-tune + 1 upload | None locally (H becomes in-sample); pre-register the step count, then the LB |
| 5 | **Fine-tune seed soup** (3-5 seeds, weights averaged at epoch 2) | jy447: two seeds per member, +0.00014..+0.00019 public; seed-to-seed ±0.0004. Only epoch soups were tried here. Free at inference. | +0.0002..+0.0005 | 3-5 fine-tunes, ~25 min pod | Soup non-fine H ≥ mean of its members + 0.0003 |
| 6 | **K10 or mixed-horizon (K10 + K25) labels for the wide student** | Students never finished. For wide models the trend is monotone toward shorter horizons (all-valid 0.6015 / 0.6006 / 0.5998 for K 25 / 50 / 100); below 25 is unmeasured. jy447 swept 10-2,000 and kept 25, so the prior is modest. | −0.0005..+0.0008 | K10 labels must be rewritten (teacher ~35 min) + 1 student lane, ~$1.5 | Pretrain all-valid non-fine vs 0.6043 |
| 7 | **3x320 with dropout 0.2 and 10 epochs** | Only "12 epochs, no extra dropout" was tried (LB −0.0017). Dropout 0.2 repaired the low-rank model's overfit (H 0.6749 → 0.6767). jy447 lists dropout as "none helps", so the prior is low. | 0..+0.0008 | 1 lane, ~1.5 h | Pretrain all-valid non-fine vs 0.6043 |
| 8 | **Feed-forward sub-layers between GRU blocks** ("GRU-former") | The only block family with positive outside evidence that was never trained here (Jane Street 2nd and 8th place; jy447's Hire-MLP front +0.0013 alone, +0.0005 in the package). Needs a new engine path. | −0.001..+0.001 | ~1 day engine + 1 lane | Pretrain all-valid non-fine at equal weight bytes vs 3x320 |
| 9 | **Put the Transformer and minGRU pretrains on the all-valid table** | Their closure used a criterion that later failed. Checkpoints exist (`runs/pod_arch_20261028/MGU256L4_…/checkpoints/epoch007.pt`). Information only. | 0 (deployment not feasible by Nov 15) | ~10 min GPU inference | Non-fine all-valid vs 4x256-old 0.6022 |
| 10 | **Rao-Blackwellised loss weights** | Proxy-killed, files gone; mechanism is variance of the ∣y∣ weight over long holds | 0..+0.0005 | half a day of code + 1 lane | 2x128 screen, two seeds |

Also open but measurement only: the 5-fold gate (#66). Its minimum detectable effect (0.0013-0.0022, plan_20261030) exceeds items 3-5, so it would not resolve them.

**Sum.** Items 1-7 are partly substitutes. A realistic total is +0.001 to +0.002. That does not reach #10.

## 5. One CPU check made here: does jy447's "leaderboard-matched" class mix give a better local yardstick?

FACT: jy447 reports a leaderboard-matched tick-class mix of 15 / 14 / 30 / 41 % (`jy447_notes.txt` §7.1). Valid is 21.2 / 18.5 / 23.0 / 37.2 %, train 12.3 / 11.9 / 32.9 / 43.0 % (M 11-09). Those four numbers equal 0.31·valid + 0.69·train to within 0.02 in every class (solving each class separately gives 0.30, 0.32, 0.29, 0.34).

I re-weighted the per-sequence moments of the 20 pretrains in `next/runs/allvalid_20261110/` to that mix (script `lbmix_allvalid.py`, output `lbmix_allvalid.json`, both in this folder) and compared each yardstick with the public LB of the ten models that have one.

| Yardstick (all-valid pretrain) | Spearman with LB | Sign agreement on pairs with LB gap ≥ 0.0005 |
|---|---|---|
| all classes | +0.65 | 27 / 29 |
| non-fine | +0.54 | 25 / 29 |
| LB-mix weighted | +0.60 | 26 / 29 |
| train-mix weighted | +0.60 | 26 / 29 |
| coarse only | +0.62 | 25 / 29 |
| u = 0.469 class only | +0.84 | 29 / 29 |

- The LB mix does not improve on the plain all-valid score. The yardsticks are interchangeable at this resolution.
- The u = 0.469 class tracks the LB best. It is one of ten yardsticks tried on ten models, with differences of 0.0001-0.0016, so treat it as a likely selection artefact (INFERENCE). It is, though, the class that the LB over-weights most relative to valid (30 % vs 23 %).
- On every yardstick nothing beats the 3x320 Big2 pretrain; HS2, 4x256-Big2 and 3x352 sit at −0.0001..−0.0002 (SD 0.0003-0.0004) on the LB mix, the LB at −0.0005..−0.0009.
- INFERENCE on the 31 / 69 fit: it describes class composition, not regime. If 69 % of test sequences were train-regime, the fine-tune (which costs −0.005..−0.008 on train sequences, plan_20261030 §0.3) could not gain +0.0031 on the LB.

## 6. Weak or contradictory points in M that touch the archive

1. **Spread.** M 10-27 says the order-book decoder's "decoded spread matches the targets on 100 % of rows"; M 10-26 and 10-28 say the spread is unreadable on scored rows (AUC 0.59-0.65). Both cannot be literally true, and the decoder files (`research4/decode*`) no longer exist. The later 11-09 decode (price columns are four equally frequent move codes on coarse books) supports "unreadable", as does the trained spread head (−0.008) and the fact that a GRU trained on a loss worth +0.03 for the spread never learned it. I put the chance that an exact tracker exists at ≤ 5 %. A one-hour CPU check (integrate decoded signed quote moves with the 1-tick floor on ~100 coarse sequences, score 1-tick vs 2-tick AUC on scored rows) would settle the only gap-sized pot whose kill rests on per-row readers.
2. **Spread oracle size** is quoted as +0.086 (10-26), +0.030 (10-28) and +0.06 (jy447).
3. **Hindsight bound** is +0.0040 at 8 quote changes (10-28) and "≤ 0 from 2 quote changes" (11-06); different estimators.
4. **What the fine-tune is.** jy447 attributes three quarters of its +0.0071 to scored-row weighting. Here u = 1 loses only 0.0010 of a +0.0031 gain, and M calls it domain adaptation. Different bases (their 0.6479 plain GRU, 6 epochs with soft labels) may explain it; it also means this project's fine-tune may capture less of the mask-specific part. Item 3 is the test.
5. **Look-ahead teacher strength.** jy447 reports 0.81 (K=25) and 0.89 (K=50) on a subset about 0.017 above the full set; here 0.758 / 0.806 on H (0.774 on all valid for K=25). The gap of ~0.02-0.05 at equal K is unexplained. It probably does not matter, since stronger teachers made worse students in both projects.
6. **All-valid vs LB on labels.** Old → Big2 labels on 4x256: +0.0017 all-valid, +0.00004 LB. The all-valid table over-reads label changes; do not use it alone for items 2, 6 and 13.

## 7. External intelligence: every concrete technique reported, and whether it was replicated here

Source for all jy447 rows: `…/abbd8ddf…/scratchpad/research2/external/jy447_notes.txt` (public 0.664539, rank 66 of 5,334 on 10-24).

| Technique (jy447) | Their number | Here |
|---|---|---|
| Package: GRU 2x256 (679k) ×0.5 + two seeds of a "fusion" member (124k each: 560 multiscale features → 64 → 1-layer GRU 128, embedding skip) ×0.25 each; 928k parameters, ~46 µs/row, 41.8 min | second-structure member +0.00167, combining models ~+0.004 in total | **Partially.** Members m2 (multiscale) and m3 (raw, plain) were trained with hard labels and judged on total H; no distilled, fine-tuned structurally different member was ever blended. Single 3x320 (2.64M) instead |
| Plain GRU, no normalisation, linear head; input standardised from 64 train sequences, clamp ±8 | — | Their exact recipe was trained (D256jy): 0.6750 vs 0.6767 for the highway model. Faithful, and worse |
| Look-ahead teacher: GRU 2x128 + gated dilated conv reader over t+1..t+K (dilations 1,2,4,8,10), zero-init add | 0.81 / 0.89 | **Faithful** (CoLA; 0.758 / 0.806 on H) |
| Six causal teachers of different kinds (GRU 1x128, 2x128, LSTM, two feature-branch GRUs, a distilled GRU), 3 epochs each | students beat teacher ensembles | **Partially**: 4 → 8 → 2 big GRU teachers, all one family |
| Student pretrain: 3 epochs, lr 2e-3, batch 64, chunk 1,024, 100 % teacher labels (half causal mean, half look-ahead), weight ∣y∣ + 0.2 | distillation +0.00236, look-ahead +0.0013 | **Faithful in form**; 7 epochs, lr 6e-4, floor 0.1 here. LB +0.0022 |
| GRU distils K=25, fusion members K=50; "student falls as the teacher sees more" | — | Confirmed (LA50 / LA100 worse on wide) |
| Scored-row fine-tune: all parameters, 6 epochs, batch 32, lr 2e-4 (1e-4 under test, +0.0016..+0.0020 on a fold), wd 1e-4, clip 1, unscored weight 0.1 | +0.0071 on a 0.6479 base | **Partially**: lr 1e-4, epoch 2 of a 6-epoch schedule, hard labels, R only (1,617 of 1,873). Worth +0.0031 here |
| Fine-tune target 0.2·y + 0.8·cross-fitted look-ahead label | +0.0006..+0.0007 with soups | **Partially**: 2x128 only (tie at epoch 6); never on wide |
| Fine-tune on all 1,873 sequences for the final model | halving the data costs 0.0018 | **Not faithfully**: two all-valid runs with changed schedules lost 0.0008 / 0.0010 |
| Two seeds per member averaged in weight space; 6-way and recipe soups | +0.00014..+0.00019 | **Never** (epoch soups only, not uploaded) |
| Replay of train sequences with predicted masks and soft labels | gate +0.0004, public +0.00003 | **Never**; proxy-killed. Their own result says skip |
| Per-unit specialists routed by tick class | +0.00067 early, later −0.0002..+0.0001 | **Replicated**, three head variants with two seeds: noise |
| 5-fold cross-fit gate over all 1,873 (SE 0.0001-0.0004; public ≈ gate / 3 for label changes; gains < +0.0004 never show) | their selection rule since 10-19 | **Never run** (code ready). Non-fine H and the all-valid pretrain table are used instead |
| Hold-out reported in a leaderboard-matched class mix 15 / 14 / 30 / 41 % | — | Script written 10-26; train-mix H checked 11-09 (sign 4 of 7); section 5 here: no gain as a yardstick |
| Inference: numba kernels, half-precision weights, one compiled call per row; bound by weight bytes | 41.8 min vs 54.6-62 | **Exceeded**: C engine, fp16 → int8 → int4 (34m47s for 2.64M parameters) |
| Sizes 2x384, 2x512, 2x768, 3x256, longer pretraining, second-generation teachers | "no gain; longer-trained parents lose 0.0033" | **Contradicted on size** (LB +0.0027 from 2x256 to 3x320, with highway blocks); **confirmed on long pretraining** (12 epochs −0.0017) and on second-generation teachers |
| 4-layer residual stack with a bounded norm | +0.0007, too slow for them (126 µs) | Covered: 4x256 highway +0.0007 on the LB |
| Hire-MLP input front | +0.0013 alone, +0.0005 in the package | **Never** (item 8) |
| Linear recurrences / SSMs (13 kinds) −0.007..−0.052; Transformer 2x64 ties at 2.5× cost; TCN −0.006..+0.0002; attention over states ±0.0015; event-time designs −0.008..−0.027 | — | **Trained here**: minGRU ties, Transformer −0.0010, Mamba-2 −0.0024, hybrid −0.0018, two-speed −0.0009 LB. Their "linear recurrences lose" does not hold here |
| Features (1,566 hand-made, MiniRocket, decoded queues), feature reweighting, self-supervised losses, optimiser swaps, dropout, Zoneout, random crops, QAT | all ≈ 0 | Stackers only, MTP, crop in the fine-tune: consistent. No retrain with engineered inputs here |
| Mirror / instrument-swap augmentation, validation sequences in pretraining, DANN, density-ratio sampling | negative or 0 public | Mirror infeasible; joint training 0.65662 vs 0.65765; the rest not run |
| Post-processing, per-sequence correction, test-time adaptation with look-ahead labels | negative; "fitted strength 0 every time" | **Replicated**, same result |
| Spread readers, discrete pair head, mask reconstruction | unreadable on scored rows; negative | **Replicated**, same result |
| De-anonymised inputs: a 20-column decoder block fed to the GRU | "pending" on 10-24, no update since | Decoder built, tested only as a stacker (+0.001 coarse) |
| Batch 16 in the fine-tune; pure teacher labels for all members; own-OOF labels; stacked per-unit labels | public −0.0005, −0.00027, −0.00057, −0.00013 | Not run; no reason to |

Other competitors (metadata only; contents not saved):

| Who | What the archive records | Here |
|---|---|---|
| dozken (public 0.6221; `external/dl/dozken_tree.json`) | GRU 2x192, sequence-level Pearson loss; submissions named `chunk4k`, `reset2k`, `reset4k`, `distil160`, `distil_ens`; checkpoints `teacher384.pt`, `mask2.pt`; files `maskmodel.py`, `teacher_label.py`. Quoted in sweep_objectives: distilled student +0.0025 over the best single; valid-only training 0.569 → 0.605; per-sequence recentring 0.6823 → 0.5756 | Distillation replicated; state reset judged unnecessary (`arch2/objectives/d2_position.out`: no position decay on all valid); chunk length varied in the fine-tune only; no mask model |
| MarkBrezina (local 0.6465) | FiLM regime conditioning −0.0031; hard holding and fixed smoothers hurt | consistent |
| Jane Street 2024-25 2nd / 8th (sweep_evidence) | online learning per day (+0.006..+0.008, their largest lever); GRU plus gated feed-forward blocks; longer-horizon auxiliary targets +0.001; many seeds | online learning across sequences is against this competition's rules; feed-forward blocks never tried; auxiliary targets dead |
| Leaders (≥ 0.672) | no write-up found in any round (10-26, 10-28, 11-04, 11-09, 11-10) | not found |

Runtime note from picks_20261030 §"Timeout risk": another team saw the same model go from 38 min to over 64 min within days in September. The auto-picked entry (int8, 42-46 min) has less margin than its int4 twin (34m47s), which scored 0.00006 lower and so will not be picked.

## 8. Files written by this review

- `C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/d9b1baef-52cd-41b2-997d-d13ac64289ce/scratchpad/p1/research_archive.md` (this report)
- `C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/d9b1baef-52cd-41b2-997d-d13ac64289ce/scratchpad/p1/lbmix_allvalid.py` and `lbmix_allvalid.json` (section 5; CPU only, reads 20 moment files of 180 KB each)
