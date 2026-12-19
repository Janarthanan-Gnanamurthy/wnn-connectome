# early_era - review of the Oct 6-25 era (FINAL)

Reviewer key: early_era. Read-only review; no training, no GPU, no dataset loads.
FACT = seen in a file or command output (path given). INFERENCE = my reading.
"Prior run" = the earlier cut-off run of this task (digest: scratchpad/resume/early_era_digest.txt); its scripts and outputs are in this folder (ptmeta_out.txt, valsets*.py, bs_pair*.py, configs_scan.json).

## 0. Bottom line
- The early era contains NO hidden lever of the +0.007 size needed for the top 10. Every early idea family maps onto something M later tested on the two-stage recipe and found tie or negative (section 3).
- Three things in it are new relative to M and worth knowing:
  1. Early validation scores were measured on three different 256-sequence subsets whose difficulty differs by up to 0.020; cross-trainer comparisons from that era are invalid until corrected (section 1).
  2. The "fit the valid period harder -> H up, LB down" pattern already appears in the first two LB uploads (section 2, trainy rows).
  3. Five recipe settings inherited from trainy.py were never varied in isolation in next/ (section 4). Each is a cheap pilot; none has evidence of more than about +0.001.

## 1. Validation-subset trap (FACT, prior run; next/runs/allvalid_20261110/*_moments.npy, 20 leak-free pretrains)
| subset | definition | used by |
|---|---|---|
| H | sorted(random.Random(42).sample(range(1873),256)) | trainy.py, trainer*.py, trainingg.py, gemini_code*.py, mdn_new*.py, gated_jump/joint/peak/discrete/regime trainers, next/ |
| VB | np.random.RandomState(42).choice(1873,256) | train_resgru_v2.py:264, train_resgru_transition.py:346 |
| VA | np.random.default_rng(42).choice(1873,256) | train_resgru.py:284 (256 seqs), train_baseline.py:272 (128 seqs) |
- Overlaps: H&VB 32, H&VA 39, VA&VB 32 sequences.
- Same model scored on each subset: VB - H = +0.0116 (range +0.0092..+0.0141); VA - H = -0.0084 (-0.0095..-0.0071); VA128 - H = -0.0056 (-0.0075..-0.0041); all-1873 - H = +0.0123..+0.0137.
- One fixed model over random 256-subsets: pooled WP sd 0.0156 (p5 0.6621, p95 0.7142).
- Coarse-class weight share: H 0.502, VB 0.438, VA 0.470, all valid 0.477. H is the hardest of the three.
- All early "cal_wp" values are also (a) calibrated in-sample on the same subset (alpha/beta, and in trainy the jump-filter gains: trainy.py:999-1009, best_val_wp = cal_wp) and (b) best-epoch selected.

## 2. Table of early variants (question a)
Scores: value stored in the checkpoint (prior run, ptmeta_out.txt; pickle scalars only). "H-eq" = score moved onto H with the section-1 offsets (INFERENCE, +-0.003). "incl. valid" = the other valid sequences were in the training set (include_valid default True from Oct 11 on).
| date | script (src/) -> artifact | idea | subset | stored score | H-eq | LB |
|---|---|---|---|---|---|---|
| Oct 6-7 | calibrate_baseline.py -> submission_calibrated.zip | organisers' GRU + std-matching affine | - | - | - | 0.65040 (M line 361) |
| Oct 7-8 | train.py, train_full.py (ResConnectome) | pure Pearson loss, input jitter N(0,0.01/0.005), dropout 0.20/0.15, EMA 0.995 | VB | not found | - | not found |
| Oct 10 | train_baseline.py -> artifacts_baseline | retrained baseline GRU | VA128 | e3 raw 0.66026 | ~0.666 | not found |
| Oct 10-15 | train_resgru.py -> artifacts_resgru | 2x128 pre-norm residual GRU, raw 112 inputs, \|y\|-wMSE, lr 1e-3 | VA | e4 (step 48000) raw 0.66328 (t0 0.6464, t1 0.6801) | ~0.672 | not found |
| Oct 10 | submission_ensemble.zip | baseline + resgru average | - | not found | - | not found |
| Oct 11 | train_resgru_v2.py -> artifacts_resgru_v2 | partitioned input projections (i0 52->56, i1 52->56, aux 8->16), dual heads, balanced wMSE | VB, incl. valid | e4 0.67920 (t0 0.6845, t1 0.6739) | ~0.668 | not found |
| Oct 11 | (trainer not in src) -> artifacts_attngru | GRU + attention stream | unknown | e3 (step 19500) 0.65985 | ? | not found |
| Oct 11 | train_resgru_transition.py | transition/velocity loss + quiescence penalty + scaled tanh 2.05 output | VB, incl. valid | e3 raw 0.66595 / cal 0.66700; pred std 0.51 (others 0.80-0.85) | ~0.655 | not found |
| Oct 12-13 | train_resgru_gated_jump.py (file now byte-identical to train_resgru_auxiliary.py) | aux jump/delta heads, jump-gated output | H, incl. valid | e3 cal 0.64796 | 0.648 | not found |
| Oct 13 | train_joint_resgru.py | joint (t0,t1) state classification + residual head | H, incl. valid | e3 cal 0.67173 | 0.672 | not found |
| Oct 13 | train_discrete_resgru.py | discrete-state head | H | e1 cal 0.1486 (broken; zips are named "smoketest") | - | not found |
| Oct 13 | train_peak_joint_resgru.py | peak-conditioned joint head | H, incl. valid | e3 cal 0.66915 | 0.669 | not found |
| Oct 13 | train_resgru_peak_aware.py | peak-aware loss | H, incl. valid | e3 cal 0.66723 | 0.667 | not found |
| Oct 14 | train_regime_joint_resgru.py | 4 latent regimes + FiLM-style conditioning | H, incl. valid | e1 cal 0.66591 | 0.666 | not found |
| Oct 14 | trainingg.py | regime FiLM direct head, plateau and spread losses, DDG-DA per-sequence weights | H | no artifact | - | not found |
| Oct 14-15 | gemini_code*.py -> artifacts_resgru_auxiliary_fast | gated bottleneck frontend for dx/dev, tail calibration, ~285K params | H | not found | - | not found |
| Oct 15 | trainer-2.py | event-latched GRU: per-feature affine standardisation instead of input LayerNorm, 2-scale EMA inputs (448), HL-Gauss 64 bins, antisymmetric coupling, chunk 2000, is_scored-aligned loss | H | no artifact | - | not found |
| Oct 15-18 | trainy.py (= trainer_sus.py) -> artifacts_resgru_auxiliary | stream inputs [x, dx, x-EMA0.1], highway blocks, aux jump/delta + chunk Pearson; batch 16, 5 ep | H, incl. valid | e1 0.66296, e2 0.66934, e3 0.66994, e5 0.67197 | same | **0.65662** (e5) |
| Oct 18 | same, batch 32, ~13-epoch schedule (checkpoint_best / checkpoint_latest) | - | H, incl. valid | best e7 0.67402; latest = e13 (step 99320), best unchanged | same | **0.65605** (e7) |
| Oct 16-17 | mdn_new.py, mdn_resgru_direct_blend_t0focus.py -> artifacts_mdn_resgru_compact | mixture-density head blended with direct head, hidden 96, t0 loss weight 1.2, antisym loss 0.15 | H, incl. valid | e3 blend 0.67208 / cal 0.67270 | 0.672 | not found |
| Oct 17 | mdn_new_transition_weighted.py | + transition-weighted level loss | H, incl. valid | e1 blend 0.66072 / cal 0.66173 | 0.661 | not found |
| Oct 17-18 | trainer_try_again.py, trainer.py, trainer_resume.py | TV plateau loss, focal jump loss, dead-zone filter; low-RAM loaders | H | not found | - | not found |
| Oct 18 | diagnose_hold_jump.py -> diagnostics_hold_jump/ (8 valid seqs) | output gating by jump probability | - | t0 direct = soft = hard 0.6147; t1 0.5288 / 0.5284 / 0.5263 | - | - |
| Oct 23 | trainer_next.py -> artifacts_latched_resgru (onnx only) | latched output, jump loss weight 0.30 | H | not found | - | not found |
Root zips (names/dates only): 22 submission_*.zip dated Oct 10-23 (submission_ensemble Oct 10 ... submission_latched_resgru Oct 23) plus submission.zip (Oct 13) and mdn_resgru_direct_blend_t0focus.zip (Oct 16). Only three early LB scores are recorded anywhere I read: 0.65040, 0.65662, 0.65605.

Reading of the table (INFERENCE):
- On a common scale the whole Oct 10-18 architecture effort moved validation by about 0.000-0.006: plain residual GRU ~0.672 H-eq (uncertain: its valid-inclusion flag is unknown and it is a best-of-48-evaluations pick) vs trainy 0.672. Later clean evidence in M (Traw 0.6662 vs T0 0.6696) puts the stream+highway+norm bundle at +0.003..+0.005.
- trainy e7 at batch 32 beat e5 at batch 16 by +0.0020 on H and lost 0.0006 on the LB, and six further joint epochs added nothing on H. This is the first instance of the pattern M established later.
- The MDN hidden-96 model (0.6721 uncalibrated at e3) is the best early score per parameter, +0.002 over trainy e3 (0.6699). Single run, in-sample calibration with more knobs, different schedule length: not significant. Same family as M's level/HL-Gauss/CORAL/hypersphere heads (tie on H, -0.0043 on LB for the one uploaded).

## 3. Ideas dropped early: was the kill fair, and did M retest? (question b)
| early idea | early evidence | later test in M | verdict |
|---|---|---|---|
| jump-gated / latched / dead-zone output filter | gating <= direct (diagnostics_hold_jump) | smoothing, latch, settle window all negative | dead, fair |
| discrete, joint, peak-joint heads | joint +0.002 n.s.; discrete broken | LBF lattice, level CE, joint tick-pair heads: tie or negative | dead |
| regime gate / FiLM head | e1 only | RSEM 6 regimes: -0.0006..-0.0019 | dead |
| MDN / HL-Gauss distributional readout | +0.002 n.s. | HL-Gauss +0.0009, CORAL +0.0005, hypersphere LB -0.0043 | dead |
| attention stream | 0.6599 | hybrid -0.0018, transformer -0.0010 | dead |
| transition/TV/plateau losses, bounded tanh | -0.012 on the same subset | flat outputs hurt; outputs never reach the clamp | dead, fair |
| partitioned i0/i1/aux projections + dual heads | ~-0.004 H-eq vs plain | i1-book drop tie; per-target specialists -0.0012 | dead |
| multi-scale EMA inputs | - | m2 / Tms: tie or worse | dead |
| DDG-DA sequence weights | no run | domain weighting killed (ESS 10.8) | dead |
| t0 loss weight 1.2 | bundled with MDN | t0-only specialist worse | not isolated, low prior |
| affine calibration | in-sample only | per-class / global rescale <= +0.0004 | dead |
| valid sequences inside pretraining | trainy default | fine-tuning a joint-trained base lost 0.008 on H; two-stage beat joint by +0.0010 LB | dead |
| per-feature standardisation instead of input LayerNorm | trainer-2.py, never run | only inside the m3 / Traw bundle (raw_std + plain blocks + no norms + other loss) | NOT isolated (section 4, T1) |
| input jitter + dropout 0.15-0.20 | train.py, no score | dropout 0.2 only on 3x384 lrgate | NOT isolated (T3) |
| chunk 2000 in pretraining | trainer-2.py, never run | chunk tested in the fine-tune only | NOT isolated (T5) |

## 4. trainy.py vs next/ (question d) and what was never varied
FACT (src/trainy.py line numbers; next/runs/DBT_L3H320_s42_20261108_004503/config.json; next/nextlib.py header):
| item | trainy.py (LB 0.65662) | next/ LB-best pretrain |
|---|---|---|
| features | [x, dx, x-EMA(0.1)] 336 dims, LayerNorm(336) across features | same (EMA via 128-row kernel in training, exact at export) |
| model | 2x128 highway GRU, head 64, aux jump + delta heads | 3x320, same block and heads |
| level loss | (\|clip y\| + 0.10) x mask, all rows after warm-up, is_scored ignored (l.277, 897) | same form on soft labels (floor 0.10, chunk norm); fine-tune uses floor 0 and batch norm |
| other terms | 0.15 chunk Pearson, 0.05 jump BCE (pos weight 3.5), 0.05 delta Huber | same |
| optimiser | AdamW betas (0.9, 0.98), wd 0.01, clip 1.0, lr 4e-4, 5% warm-up, cosine to 3% (l.840-857) | same, lr 6e-4 |
| EMA of weights | 0.999 with warm-up (l.395-409) | same |
| data | train + valid minus H jointly, hard labels | train only, soft labels; then 2-epoch scored-row fine-tune on R |
| epoch | 12,224 sequences; batch 16 -> 15,280 updates/epoch (ckpt global_step) ; shuffle random.Random(42+epoch) | 10,607 sequences; batch 64 -> 3,320 updates/epoch |
| total updates | 76,400 (5 ep) | 23,240 (7 ep) |
| chunk | 1000, state carried | 1000 |
| export | affine calibration fitted on H; jump filter fitted but epoch5.pt carries only cal_alpha / cal_beta (prior run, key listing) | none |
INFERENCE: next/ is a faithful copy; the real differences are data staging, labels, batch size and width.

Config scan (FACT; configs_scan.json in this folder, 137 pretrain-like configs under next/runs, top two directory levels only): no standard-model pretrain ever changed any of these five settings on its own:
- T1 input LayerNorm: --no-in-norm appears only with input=raw_std + loss=wmse_pearson (m3, Traw).
- T2 pretrain loss floor / norm: w_floor 0 + norm batch appear only in lattice-head and smoke runs.
- T3 dropout: 0.1 everywhere except 3x384 lrgate (0.2).
- T4 batch <= 32 at width >= 256: none (only the look-ahead teacher LAT3).
- T5 pretrain chunk != 1000: none.
Evidence on T4 (prior run, summary.json of D256b128_s42_20261027_034454 vs D256_s42_20261027_032829): batch 128 / 11,620 updates vs batch 64 / 23,240 updates: H e7 0.67549 vs 0.67602, train hard_corr 0.5187 vs 0.5199. Update count is not the limiter; T4 is unlikely to pay.

Candidate pilots (all need the user's OK for training; none run by me):
| test | command change | cost | gate | my expectation |
|---|---|---|---|---|
| T1 | train_distill.py --no-in-norm, standard 2-epoch 2x128 distilled pilot; control already exists bit-identically three times (0.66848 / 0.67068) | 1 arm, ~10.5 min on the 4060, $0 | e2 >= +0.002 on H and non-fine not negative | P(pass) ~15%; LB value if it scales +0.001..+0.002 |
| T2 | same pilot with floor 0 + batch norm in pretrain | 1 arm, ~10.5 min | same | P(pass) ~10%; <= +0.001 |
| T3 | already on M's list (3x320, dropout 0.2, 10 ep) | pod ~1.3 h, ~$0.9 | all-valid non-fine >= +0.0010 | 0..+0.001 |
Mechanism for T1 (INFERENCE): LayerNorm over the 336 inputs rescales every feature by the row's own spread; on marker rows (16.8% of rows) the -5.2 event codes and their +-7.5 dx spikes inflate that spread, so all other inputs shrink exactly on the rows where the target jumps (rough arithmetic, not measured: one coded column adds about 0.3 to a row mean-square of about 0.4, i.e. roughly 20-30% shrink). Engine support exists (next/engine2/e2_extract.py:766 writes identity in_ln when in_norm is absent).

## 5. EDA facts not in M (question c)
- eda/README.md (train sample): mean t0 -0.265 / t1 -0.271; sd 0.99 / 0.99; range [-23.65, 12.48] / [-23.17, 13.51]; 2.90% / 3.19% of rows outside +-2; Pearson(t0,t1) -0.72, Spearman -0.86; lag-1 autocorrelation > 0.97, half-life 40-60 rows; cross-correlation peaks at lag 0, symmetric.
- docs/diagnostics/lag_analysis.png (plain ResGRU, Oct 11): corr of p(t) with y(t+lag) peaks at lag 0 (t0 0.595, t1 0.533, unweighted) and falls faster toward the future (lag +5: 0.529 / 0.472) than toward the past (lag -5: 0.560 / 0.506): the model is a slightly lagging tracker. Consistent with M's "information arrives late".
- docs/diagnostics/feature_importance.png (gradient saliency, plain ResGRU): i0 prices 0.155 > i0 volumes 0.143 > i0 dp 0.119 > i0 dv 0.105 > i1 dp 0.103 > i1 dv 0.098 > a-block 0.078 > i1 prices 0.076 > i1 volumes 0.030; top columns i0_p4 0.40, i0_v15 0.33, i0_p17 0.32, i0_v4 0.30, i0_v0 0.29. Agrees with M's ablation except that saliency under-rates the a-block (ablation: -0.082).
- diagnostics_hold_jump/*.csv (8 valid seqs): jump head PR-AUC 0.946 / 0.953, recall 0.95-0.96, precision 0.86-0.87; jump direction accuracy 0.80 / 0.84; WP on jump rows 0.83 / 0.81 vs quiet rows 0.63 / 0.54.
- Early H -> LB offset: 0.67197 -> 0.65662 = -0.0154, the same as today's 0.68034 -> 0.66505 = -0.0153.
- whats_up.pdf = "Alfa Connectome Walkthrough", printed 2026-10-31 from a claude.ai artifact; a summary of M as of Oct 31 (pages 3 and 10 viewed). No early-era content. Its statement "capacity is not the limit" was later contradicted by the LB (2x256 0.66235 -> 3x320 0.66505).

## 6. Not found / limits
- LB scores for any early variant other than the three listed; the attngru trainer; scores for trainingg.py, trainer-2.py, gemini_code*.py, trainer_try_again.py, trainer_next.py.
- Whether train_resgru.py was run with --include-valid.
- configs_scan.json does not cover run folders nested more than two levels deep.
- PDF pages 1-2, 4-9 and 11 were not viewed in this run (image budget); the two viewed pages are a later-era summary.
