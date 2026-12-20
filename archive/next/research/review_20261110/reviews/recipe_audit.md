# recipe_audit — the leaderboard-best training recipe, audited (2026-11-10)

Scope: `next/nextlib.py`, `trainloop.py`, `softlabels.py`, `train_distill.py`, `ft_valid.py`, `cola.py`, `train_cola.py`,
`write_labels.py`, `train_member.py`, `pod_bigt.sh`, `pod_regA.sh`, `REGA_README.md`, `LAB_README.md`, memory file M, and the
run folders `next/runs/DBT_L3H320_s42_20261108_004503` (pretrain) and `next/runs/ftDBT_L3H320_H_20261108_012924` (fine-tune)
= the 0.66505 model. Nothing was trained, no GPU, no parquet / large .npy read. Scratch scripts (json only) are in this folder:
`scan_configs.py` (hyper-parameter census of 198 real runs), `calc.py`, `ft_traj.py`, `ft_traj2.py`.

FACT = read in a file / log. INFERENCE = my reasoning.

## 0. Bottom line

1. FACT: no correctness bug found. Train-time and inference-time features, state reset, label alignment, EMA / eval mode and
   the loss arithmetic are consistent. The recipe is clean.
2. FACT: the recipe is almost entirely inherited from `src/trainy.py` and most optimisation hyper-parameters have exactly ONE
   value in all 198 real runs (weight decay, EMA decay, betas, warm-up, lr floor, schedule shape, clip, AMP, pretrain chunk
   length, loss floor, loss normalisation, Pearson weight, head width, init; in the fine-tune also batch size, dropout, wd).
3. INFERENCE: every single-valued knob has a prior of at most about +0.001 on the leaderboard. The audit finds no single
   recipe lever of the +0.007 size needed for #10. Realistic total from this area: +0.001..+0.003 if two or three items land.
4. FACT: a joint train+valid schedule was never run in the distilled recipe; replay was never implemented. Both earlier
   "kills" were made on paper from a confounded pair of leaderboard scores.

## 1. Exact spec of the 0.66505 model

### 1.1 Launch lines (FACT, `pod_bigt.sh:35-36,63-65`; `config.json` argv of both runs)
```
train_distill.py --name DBT_L3H320_s42 --no-include-valid --lr 6e-4 --seed 42
   --labels-causal labels/trainBig2_causal_mean.npy --labels-la labels/trainLA_LAe2e_la.npy --w-la 0.5 --alpha 0.0
   --no-export --base-cache none --hidden 320 --layers 3 --batch 64 --epochs 7
ft_valid.py --init runs/DBT_L3H320_s42_.../checkpoints/epoch007.pt --fold H --lr 1e-4 --name ftDBT_L3H320_H
   --no-export --base-cache none            # all other values are defaults; epoch 2 of 6 is packaged
```

### 1.2 Inputs (FACT, `nextlib.py:752-755, 762-792, 795-804`; engine template `nextlib.py:1399-1420`)
- Raw row x = 112 float32 columns as given (already rank-to-normal transformed by the organisers, clipped about +-2.33;
  -5.19934 is the event / missing code, a6 = -5.19934 marks a target change). No extra standardisation, no clipping,
  no special marker or NaN handling: the code value goes in as a number. (Label NaN = missing label, refused:
  `softlabels.py:409-411`.)
- Stream features, 336 = [x, dx, x - ema]: dx_t = x_t - x_{t-1} with dx_0 = 0; ema_0 = x_0, ema_t = ema_{t-1} + 0.1 (x_t - ema_{t-1}).
- Training computes the EMA with a blocked parallel fp32 scan (`ema_fast_torch`, <= 1.5e-6 from the recurrence); evaluation and
  the engine use the exact float32 recurrence. State and features restart at every sequence.
- `LayerNorm(336)` over the feature vector of each row (per-row normalisation, learnable per-feature gain / bias), then `Linear(336 -> 320)`.

### 1.3 Model (FACT, `nextlib.py:244-261, 324-438`; 2,637,414 parameters, `optimizer_info.json`)
- 3 x `HighwayGRUBlock(320)`: `out, h = GRU(LayerNorm(x), h)`; `out_d = Dropout(0.1)(out)`;
  `g = sigmoid(Linear(640 -> 320)([x, out_d]))`, gate bias init 0.5; block output `(1 - g) * x + g * out_d`.
  The gate matrix is 25 % of a block's weights.
- Dropout is ordinary element-wise dropout on the GRU output (independent per row and unit). Nothing on the recurrent state,
  no variational / locked mask, no zoneout, no stochastic depth, no input noise.
- `out_norm = LayerNorm(320)`; heads on it:
  `head_direct` = Linear(320,64) - GELU - Dropout(0.1) - Linear(64,2) (the prediction; clamp +-2 only at export);
  `head_p` (jump logits, last bias -2.5) and `head_delta` (zero-init, training only) = Linear-GELU-Linear.
- Hidden state: zeros at every sequence start (`zero_hidden`), no learned h0. Init: PyTorch defaults (uniform +-1/sqrt(H) for the GRU).

### 1.4 Labels (FACT, label sidecars `labels/trainBig2_causal_mean.json`, `labels/trainLA_LAe2e_la.json`; `write_labels.py`)
- Causal half `trainBig2_causal_mean.npy`: mean of the EMA-weight predictions (fp32, exact features, eval mode, stored fp16) of
  `D256L3_s42` e7 (3x256) and `D256L4_s42` e7 (4x256), both 7-epoch distilled pretrains on train only. IN-SAMPLE: both
  teachers trained on the 10,607 sequences they label. (The D256L4 producer record has `trained_on_valid: null` = unknown
  provenance; harmless for train labels, but it would be refused for valid-kind labels.)
- Look-ahead half `trainLA_LAe2e_la.npy`: CoLA teacher `LAe2e_s44` e5 (run config: 2x128 trunk, batch 32, lr 4e-4, 5 epochs,
  gamma 1.0 = teacher gradients flow into the trunk, alpha_final 1.0 = its student saw hard labels, teacher lr 1e-3).
  `m_t = head_T(z_t + Up(R_t))`, R_t = 5 anti-causal gated convs (k=2, dilations 1,2,4,8,9, C=64) over [x, dx, valid] of rows
  t+1..t+25 (`cola.py:131-155, 380-390`); trunk run with RAW weights. Teacher H WP 0.758 at e5. Also in-sample on train.
- Alignment: label row t = teacher output for row t (causal: forward at t; look-ahead: z_t plus rows t+1..t+25). Files are
  indexed by parquet row group; the loader looks labels up by the batch's own (kind, g) items (`softlabels.py:523-526`).
- Student target `yt = 0.5 * clip(causal) + 0.5 * clip(look-ahead)`; alpha 0 = the hard label is not in the target
  (`softlabels.py:530-535`).

### 1.5 Pretraining loss (FACT, `softlabels.py:538-620`, preset `trainy` in `train_member.py:50`, `config.json` loss_cfg)
Per 1000-row chunk of the 64-sequence batch, s = 1 for rows >= 99 and 0 for rows 0-98 (train has no is_scored):
- level: `sum (|clip y| + 0.10) * s * (pred - yt)^2 / sum (|clip y| + 0.10) * s`, per target, averaged over the 2 targets
  ("chunk" normalisation); weights from the HARD label, target = soft label.
- `+ 0.15 * (1 - weighted Pearson(pred, yt))`, weights `|clip y| * s`, pooled over the 64 x 1000 rows of the chunk.
- `+ 0.05 * jump BCE` (hard label, `|dy| > 0.05`, pos_weight 3.5) `+ 0.05 * delta Huber` (hard label, on jump rows).
- Loss value shares at e7 (`metrics.jsonl`): level 80.6 %, Pearson 14.2 %, jump 2.5 %, delta 2.7 %.

### 1.6 Pretraining optimisation (FACT, `trainloop.py:62-106`, `softlabels.py:644-797`, `config.json` train_cfg)
- AdamW (fused), lr 6e-4, betas (0.9, 0.98), eps 1e-8, weight decay 0.01 on ALL parameters (LayerNorm gains, biases included).
- Schedule per optimizer step: linear warm-up over 5 % (1,162 steps = 0.35 epoch), cosine to a 3 % floor (1.8e-5 at the end).
- One epoch = one pass over all 10,607 train sequences: item list shuffled with `Random(seed*1000 + epoch)`, cut into 166
  batches of 64 whole sequences (last batch 47, kept). No bucketing, no class balancing, no crop.
- Each batch: hidden = zeros; 20 consecutive chunks of 1000 rows; ONE optimizer step per chunk; hidden carried and detached
  (TBPTT horizon 1000). So 20 consecutive optimizer steps use the same 64 sequences. 7 x 166 x 20 = 23,240 steps.
- AMP fp16 autocast + GradScaler; grad-norm clip 1.0 after unscale; LR step skipped when the scaler backs off
  (5 of 23,240 steps were skipped: `loaded_adam_step 23235` in the fine-tune's `optimizer_info.json`).
- Weight EMA, nominal decay 0.999 with warm-up `min(0.999, (1+t)/(10+t))`, updated every optimizer step; EMA weights are
  evaluated on H each epoch and are what the fine-tune starts from.
- 365 s per epoch on a 5090 (43 min per pretrain). Deterministic mode on.
- H by epoch: 0.6730 / 0.6755 / 0.6760 / 0.6764 / 0.6764 / 0.6765 / 0.6766.

### 1.7 Fine-tune (FACT, `ft_valid.py:56-57, 113, 138-152`, `trainloop.py:212-355`, the ft run's `config.json`)
- Data: R = the 1,617 valid sequences outside H; hard labels; batch 32 -> 51 batches (last 17), 1,020 steps per epoch.
- Init: the pretrain's EMA weights (`weights_used: ema`) plus the pretrain's AdamW moments (`loaded_optimizer_state: true`).
- Row multiplier s: 1 on scored rows, u = 0.1 on unscored rows, 0 on rows 0-98.
- Loss: `sum |clip y| * s * (pred - y)^2 / (batch total weight / 20)` (floor 0, "batch" normalisation)
  `+ 0.15 * (1 - weighted Pearson per chunk)`; no aux heads.
- AdamW lr 1e-4, wd 1e-4, same betas / clip / AMP / dropout 0.1 / chunk 1000 / EMA code.
- Schedule sized for 6 epochs (6,120 steps, warm-up 306); the packaged model is epoch 2 = step 2,040, where lr is still
  8.0e-5. So the deployed weights were never annealed; they are an EMA taken at near-peak lr.
- H by epoch: 0.6773 / 0.6803 / 0.6797 / 0.6746 / 0.6680 / 0.6602; train loss 1.059 / 1.040 / 1.005 / 0.961 / 0.920 / 0.894.

## 2. Audit

### 2.1 Checked and found consistent (FACT unless marked)
| Item | Result |
|---|---|
| Train vs inference features | Same definition; blocked fp32 EMA vs exact recurrence differ <= 1.5e-6; evaluation uses the exact one. |
| State reset | Zero hidden per batch of whole sequences in training, per sequence in `predict_groups` and in the engine template. |
| Label alignment | Row t label = teacher output at row t; no off-by-one in `cola.window` (rows c0+1 .. c1+K-1) or in the loaders. |
| Warm-up rows | Rows 0-98 update the state and have zero loss weight, as in scoring. |
| Loss vs metric | Fine-tune loss = metric weights (|y|, floor 0) + Pearson term. Pretrain soft-label weighting on the hard |y| is unbiased for a teacher trained with the same weights (tower property; I re-derived it). |
| EMA / eval mode | Evaluation deep-copies the model, applies the EMA shadow, `eval()`; dropout off; fp32, TF32 off. |
| AMP in the loss | Sums, LayerNorm and BCE run in fp32 under autocast; `pred - yt` promotes to fp32. No fp16 overflow path; 5 skipped steps in 23,240. |
| Gradient clipping | Never binds after the warm-up (M, 11-05 probe). |
| Checkpoint -> fine-tune | EMA weights + AdamW moments load correctly; lr / wd are reset from the CLI. |

### 2.2 Quirks and mismatches (none is a proven loss; each is a single-valued, unablated choice)
1. FACT: the fine-tune's "EMA 0.999" is never reached. The decay warm-up `(1+t)/(10+t)` reaches 0.999 only at step 8,990;
   the fine-tune is packaged at step 2,040 (decay 0.9956). Computed weights (`calc.py`): at ft e2 the EMA has a mean lag of
   204 steps and 90 % of its mass in the last 461 steps (0.45 epoch); at ft e1, 231 steps. The deployed model is a short
   average of an un-annealed trajectory at lr 8e-5.
2. FACT: weight decay is effectively off. Sum of lr over the pretrain = 7.17, so wd 0.01 shrinks weights by 7 % in total
   (factor 0.931); the fine-tune's wd 1e-4 shrinks by 2e-5. It is also applied to LayerNorm gains and biases.
3. FACT: with u = 0.1 the unscored rows still carry about 45 % of the fine-tune's level-loss weight (9.47 % scored rows with
   mean weight 1.388 vs 90.53 % unscored with 1.197, figures from `research/plan_20261030.md`). "Scored-row weighting" is
   really a 55 / 45 mix. Real fine-tunes exist only at u = 0.1 (98 runs) and u = 1.0 (1 run).
4. FACT: fine-tune dropout is 0.1 in all 99 fine-tunes, whatever the pretrain used. The only dropout-0.2 pretrain
   (`DBLK_LGD2`) was fine-tuned at 0.1 (`ftDBLK_LGD2_H.../config.json`), and `pod_regA.sh` `lane()` also calls `ft_valid.py`
   without `--dropout`. Any future dropout lane is confounded unless the fine-tune gets the same flag.
5. FACT (code) / INFERENCE (effect): the recurrent state is fp16 in training (cuDNN GRU under autocast, carried as fp16
   between chunks) and fp32 at evaluation and in the engine. An fp16 state cannot accumulate increments below about 2.4e-4,
   so very slow update gates (z > ~0.9995) cannot be learned accurately. AMP was on in all 198 runs; never ablated.
   Evidence that slow memory matters is weak (multiscale-EMA inputs and longer TBPTT horizons gave nothing), so my prior
   that this costs anything is about 10 %.
6. FACT: 20 consecutive optimizer steps on the same 64 (pretrain) or 32 (fine-tune) sequences: the gradient stream is not
   i.i.d. Inherent to stateful TBPTT; a smaller batch or interleaved streams would decorrelate it. Never varied in a paired run.
7. FACT: train labels are in-sample teacher predictions. INFERENCE: the memorised part of a causal teacher is small (about
   0.02-0.03 of train WP, i.e. a few percent of the noise variance), so cross-fitted train labels are worth <= +0.0003.
8. FACT: `LayerNorm(336)` normalises each row over heterogeneous features, so a marker row (a6 = -5.2 plus its dx and
   x - ema entries) rescales every other feature on that row. Input LayerNorm off was only ever run together with plain
   blocks and another loss (2 runs), never alone. Prior of a gain: low (the per-block pre-LayerNorm removes most of it).

### 2.3 Memorisation signature (FACT from `metrics.jsonl`; reading = INFERENCE)
`hard_corr` = 1 - weighted Pearson of the training predictions vs the TRUE targets (per chunk, dropout on).

| pretrain | e2 -> e7 gain in train WP | e2 -> e7 gain in H |
|---|---|---|
| 3x320 (LB-best) | +0.0299 (0.5337 -> 0.5038) | +0.0011 (0.6755 -> 0.6766) |
| 3x256 | +0.0220 | +0.0029 |
| 4x256 (Big2 labels) | +0.0282 | +0.0025 |
| 3x256, 12 epochs: e7 -> e12 | +0.0179 (0.5160 -> 0.4981) | +0.0001 (0.6760 -> 0.6761) |

After epoch 2 the train fit improves 10-30 times faster than the hold-out. The 12-epoch model then lost 0.0017 on the
leaderboard. INFERENCE: later epochs mostly buy fit that is specific to the training sequences.

Fine-tune (3x320): train loss falls fastest while lr anneals (-0.019 e1->e2, -0.035, -0.044, -0.042, -0.025) and H falls
0.6803 -> 0.6602. Small models do not do this (2x128: train loss 1.072 -> 1.041 over 6 epochs, H still rising).

Collapse speed as a red flag (FACT, `ft_traj2.py`, all at lr 1e-4, chunk 1000): H(e4) - H(e2) is -0.002..-0.006 for 3x256,
4x256, 3x320, TD97, resscale; it is -0.0138 for the 12-epoch pretrain (LB -0.0017 although its e2 H tied) and -0.0131 for
Hold & Strike HS2 (LB -0.0009 although its e2 H was the best ever). Two of the three cases where e2 H mis-predicted the
leaderboard are the two fastest collapsers (TD97 is the third and is not flagged). n = 2, so use it only as a warning:
"H(e4) - H(e2) <= -0.010 means do not trust the e2 H".
Also FACT: dropout 0.2 in pretraining did not slow the collapse (lrgate: -0.0118 with 0.2 vs -0.0088 with 0.1), but see 2.2 item 4.

### 2.4 Weak inferences in M that touch the recipe
| M's statement | Why it is weak |
|---|---|
| "One-stage joint training lost on the LB (0.65662 vs 0.65765)" | The joint model was 2x128, hard labels, uniform row weights, 5 epochs; the other arm added scored-row weighting. Staging and weighting are confounded. No joint run exists in the distilled recipe. |
| "Anchors L2-SP / KD / EMA: lambda path tops at +0.0002" | A linear interpolation between two finished models, not a training run with an anchor. |
| "Layer-wise freeze: best splice -0.0001" | Splicing layers of a finished fine-tune, not training with frozen layers. (It does show the GRU carries 79 % of the gain, so head-only style adaptation is limited.) |
| "Longer pretrain hurts" | One leaderboard sample (-0.0017, about 2 sigma of LB noise). Supported by the collapse flag above, so probably right. |
| "Batch 128 lost" | Confounded with width 352 and another machine; M itself says batch was not the cause. |
| "Capacity is the only lever that keeps paying" | The last three steps (+0.0007, +0.0007, +0.0001) are each inside the 0.001 LB noise; the 5-upload monotone trend is what carries it. |
| "2x128 3-epoch (LB 0.66066) > 5-epoch D1 (0.65980) despite lower H" | Three things differ: pretrain passes (3 vs 5), causal labels, fine-tune epoch (e3 vs e6). All but the labels point to "less fitting is better on the LB". |

## 3. Hyper-parameter census (FACT: `scan_configs.py` over 198 real runs in `next/runs`; pod runs that were not pulled are missing)

P = pretrain (99 runs), F = fine-tune (99 runs). "Single" = one value in every GRU run.

| Knob | Values seen (count) | Status | Prior on LB upside, with reason |
|---|---|---|---|
| Width / depth | 128-384 / 2-4 | swept | Next step 3x384 int4: +0.0007..+0.001 (already planned). |
| P epochs (passes) | 5 x44, 7 x25, 10 x4 (Transformer), 12 x1, 2-3 pilots | tied to model size | Never "fewer passes at the same number of updates" for a big model. 12 hurt; 3 >= 5 at 2x128 (confounded). +0..+0.001 for 4-5 passes. |
| P batch | 32 x58, 64 x28, 128 x1 | never paired at fixed model | Batch 32 doubles updates per pass. +0..+0.001. |
| P chunk length | 1000 x87 | single | 2000: 0 (fine-tune showed a flat peak). 500: a way to get more updates per pass. |
| P peak lr | 4e-4 (b32), 6e-4 (b64), 3e-4 (Transformer) | tied to batch | +-0.0005; H is 0.673 after epoch 1, so lr is not far off. |
| Warm-up / floor / shape | 5 % / 3 % / cosine (0.1 warm-up on the Transformer only) | single | ~0. |
| Weight decay | 0.01 (all GRU runs), 0.1 (4 Transformer runs); F 1e-4 x99 | single, effectively off | 0.05-0.1 on matrices only (shrink factor 0.70-0.49) is the standard counter to the memorisation in 2.3. +0..+0.001. |
| Dropout | 0.1 everywhere; 0.2 once (lrgate, P only) | single for the highway GRU | 0.2 raised lrgate's pretrain H by +0.0018 but not its fine-tuned score. +0..+0.0007; must also be set in the fine-tune. |
| Dropout type | element-wise on GRU output | single | Locked (per-sequence) masks: 3-line change; unknown, small. Zoneout needs a non-cuDNN GRU: not worth it. |
| EMA decay | 0.999 x186 | single | P: ~0 (lr is annealed, EMA ~ raw). F: see 2.2 item 1; soups of fine-tune epochs were flat on H, so ~0. |
| Optimizer / betas | AdamW (0.9, 0.98) | single | Other families ~0. SAM is the one principled option against sharp, sequence-specific minima: 2x pretrain cost, P(>= +0.001) about 20 %. |
| Gradient clip | 1.0 | single | 0 (never binds). |
| AMP | on x198 | single | See 2.2 item 5; 10 % that it matters. |
| Loss floor (P) | 0.10 x87 | single | ~0: with soft labels the floor only gives zero-target rows some weight; the fine-tune uses 0. |
| Loss normalisation (P) | chunk x87 | single | ~0 (64 x 1000 rows per chunk makes chunk ~ batch). The `metric` presets were added on 11-10 and never trained. |
| Pearson weight | 0.15 x186 | single | ~0 (pure batch-Pearson pretraining lost; M calls calibration-type objectives closed). |
| Aux heads | 0.05 / 0.05; off in 2 local runs + the lab run | tested | 0 (tie). |
| w_la | 0.25 / 0.5 / 0.75 / 1.0 | swept | Peak at 0.5. Per-class w_la untested, <= +0.0005. |
| Head width | 64 x186 | single | ~0 (64 units for 2 outputs is not a bottleneck). |
| Init | PyTorch default, gate bias 0.5 | single | ~0. |
| Input variant / input norm | stream x181; multiscale x3; raw_std x2 (always with plain blocks) | confounded | ~0. |
| Hidden-state init, warm-up rows | zeros, 99 rows | single (a probe said the early dip comes from the data) | 0. |
| Sequence sampling | uniform shuffle | single | Class-balancing towards valid's mix would favour fine ticks, whose gains have never transferred: <= 0. |
| Per-class label mix, input noise, feature dropout, stochastic depth | none | never tried | Inputs are discrete codes after a rank transform, so noise is risky; ~0. |
| F lr | 1e-4 x85, 2e-4 x7, 5e-5 x4, 3e-5 x3 | swept | Done. |
| F epochs / stop | 6-epoch schedule x91; pick e2 (3 layers) or e3 (2 layers) | swept on H; LB: only e2/e3, plus "longer" variants that all lost | The softer side (fewer steps or fewer exposures than e2) has never been on the LB. |
| F batch | 32 x99 | single | Decouples optimizer steps from exposures; see lever L2. |
| F chunk | 1000 x97, 2000, 5000 | swept | Flat peak; chunk-2000 e6 lost 0.0029 on the LB. |
| F u | 0.1 x98, 1.0 x1 | two points | u = 0.03 untested; +-0.0005. |
| F seeds | 42 x96, 43 x3 | single | Seed soup untested: +0.0003..+0.0008. |
| F optimizer state | load x83; fresh x11 (only when a head was added) | tested once at 2x128 (tie) | 0. |

## 4. Joint train+valid schedule

### 4.1 Was it ever run? (FACT)
- `scan_configs.py`: of 99 pretrain-type runs only 4 included valid sequences, all `train_member.py` on 2026-10-26
  (`m1_h192_s2`, `m2_ms128_s11` x2, `m3_rawplain128_s12`): hard labels, uniform row weights (`valid_scored_u` is null in
  all 87 runs that record it). All 66 `train_distill.py` runs used `--no-include-valid`.
- The original trainy models (epoch5 / ckbest, LB 0.65662 / 0.65605) were joint, also uniform and hard-label.
- Replay: no data-replay code exists in any trainer (grep for replay / rehears: only CUDA-graph "replay" and rehearsal
  notes). The one mention is `research/flat_holds/lit_review.md:108`: jy447's regime-matched replay gave +0.0004 on its
  gate and about 0 on the public board.
- `research/plan_20261030.md:58` killed "one-stage --valid-scored-u" on paper, citing 0.65662 vs 0.65765 (see 2.4).
- The code path half-exists: `train_distill.py` without `--no-include-valid` appends R and demands
  `--labels-causal-valid / --labels-la-valid` (`train_distill.py:206-208, 317-319`); `labels/validC_causal_mean.npy` and
  `labels/validLA_LAe2e_la.npy` exist (train-only producers, so they pass the strict check).

### 4.2 (a) Replay of train batches during the valid fine-tune — minimal change (about 30-40 lines)
Cleanest form = "learning without forgetting" on train rows, no label files needed:
1. `ft_valid.py`: flags `--replay-train N` (train sequences per epoch) and `--replay-weight rho`.
   Per epoch `items = valid train_groups + Random(seed*1000+epoch).sample(train groups, N)`. `BatchLoader` already mixes
   kinds and returns `has_scored` per item, so `row_multiplier` gives train rows s = 1 and valid rows the 1 / 0.1 weights.
2. `trainloop.fit`, next to the `class_mult` block (`trainloop.py:276-280`): `s = s * kind_mult[:, None]` with
   `kind_mult = rho` for train items. A train sequence carries about 1 / 0.19 = 5 times the weight of a valid sequence
   at u = 0.1 (same figure as `README.md:144`), so rho = 0.19 gives equal weight per sequence.
3. Target for train rows: keep `teacher = copy.deepcopy(model).eval()` (the pretrain weights) at the start of `fit`; per
   chunk run it under `no_grad` with its own carried hidden state and use `Y_t = where(is_train, teacher_pred, clip(Y))`.
   This answers the objection in `plan_20261030.md` ("KD on unscored rows would undo the +0.0047"): the anchor acts only on
   train-period rows, never on valid rows.
   Alternative with the existing label files: switch the fine-tune to `softlabels.fit_soft`, make `alpha` a per-item vector
   (`softlabels.py:734`), and let `SoftBatchLoader._load` fill `L = clip(Y)` for kinds without label files (`softlabels.py:523-526`).
4. `total_steps` already follows `len(train_items)`; nothing else changes. Export is untouched.
Cost: the fine-tune goes from 82 s to about 3 min per epoch on a 5090. Judge: H cannot see valid-period over-fitting, so
only an upload decides. Prior: mean about 0, range -0.0005..+0.001.

### 4.2 (b) Valid sequences in pretraining with a domain flag — minimal change (about 35 lines, no engine change)
1. `ResConnectomeAuxiliaryGRU` (`nextlib.py:419-425`): `self.dom_bias = nn.Parameter(torch.zeros(hidden_dim))`, created only
   when `arch["domain_flag"]` is set (old checkpoints stay loadable; `infer_arch_from_state_dict` detects `dom_bias`);
   in `backbone`: `x = input_proj(in_norm(prep(feats)))`, then `x = x + self._dom * self.dom_bias` when `self._dom` is set.
2. `softlabels.fit_soft` batch loop: `model._dom = tensor([k == "valid" for k, _ in b["items"]]).float()[:, None, None]`.
   `TL.evaluate_and_save` / `NL.predict_groups`: `_dom = 1` (the test is valid-like).
3. Export: fold the flag into the bias (`input_proj.bias += dom_bias`, exact because the flag is constantly 1 at test
   time) before `engine2_member`; the C engine and ONNX graph do not change.
4. Data: drop `--no-include-valid`, pass the two valid label files and `--valid-scored-u 0.1`. With chunk normalisation
   this cuts a valid sequence to 0.19 of a train sequence, so add a `valid_mult` (5-10) next to `class_mult`, or repeat
   the valid items in the list. For Big2-consistent valid labels run `write_labels.py --kind valid` on the two teachers
   (inference only) after fixing the D256L4 provenance record.
5. Optionally keep the short fine-tune on top (the 10-26 run "fine-tune after joint training made H worse" suggests it adds little).
Judge: R is then in the pretrain, so the all-valid yardstick is unusable and H (SE 0.002-0.003) cannot resolve it; only an
upload decides. Prior: mean about 0, range -0.001..+0.001. Low priority.

## 5. Candidate levers from this area

| # | Lever | Expected LB gain | Cost | Cheapest decisive test |
|---|---|---|---|---|
| L1 | Pretrain "fewer passes / more regularisation" lanes at 3x320, added to the planned width round: (i) 4 epochs b64; (ii) batch 32 x 4 epochs (26.5k updates, 4 exposures instead of 7); (iii) wd 0.05 on matrices only; (iv) dropout 0.2 in pretrain AND fine-tune | +0.0005..+0.0015 for the best lane, P(some lane passes) about 0.4 | about 3 h of one 5090, about $3 | All-valid non-fine WP of the pretrain vs 0.6043 (CI +-0.0005, needs >= +0.0010), then ft e2 non-fine H >= 0 and H(e4) - H(e2) > -0.010 |
| L2 | Single-exposure valid adaptation: fine-tune at batch 16 and take epoch 1 (2,040 steps = today's e2, each sequence seen once) | 0..+0.001; it is the least-memorising form of the step that is worth +0.0031 | 15 min laptop or 3 min pod | Non-fine H of (b16, e1) vs (b32, e2), paired; if equal or better, upload it |
| L3 | Fine-tune seed soup (weight average of 4-5 fine-tunes from the same pretrain, seeds differ) | +0.0003..+0.0008 | 1 h laptop or 15 min pod; free at inference | Non-fine H of the soup vs the mean of its members |
| L4 | Zero-training checks: (i) fp16-state vs fp32 inference of the LB-best pretrain on 32 H sequences; (ii) weight soup of pretrain e5+e6+e7 on all-valid | (i) 90 % nothing; (ii) about 0 | 5-10 min GPU inference | WP difference > 0.0005 or drift growing with the row index -> one fp32 pretrain lane |
| L5 | Script fix: pass `--dropout` to `ft_valid.py` in `pod_regA.sh` and any dropout lane | removes a confound | 1 line | — |
| L6 | Replay-LwF fine-tune (4.2 a) | -0.0005..+0.001 | 40 lines + 10 min | Upload only |
| L7 | Joint pretrain with domain flag (4.2 b) | -0.001..+0.001 | 35 lines + one pretrain | Upload only |

Honest total for this area: about +0.001..+0.003, i.e. 0.666-0.668 with the width round. It does not reach 0.6722.
