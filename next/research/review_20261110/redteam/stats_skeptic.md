# stats_skeptic — statistics and consistency review of the draft plan (FINAL, 2026-11-10)

Reviewer key: `stats_skeptic`. Read-only on the repo; no training, no GPU, no uploads. CPU scripts and outputs are in
`C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/a1a52c62-22af-4dbb-9e72-79c288834909/scratchpad/p2/ss/`:
`se_allvalid.py/.out`, `se_h.py/.out`, `twin_blend.py/.out`, `mc.py/.out`, `mc2.py/.out`, `mc3.py/.out`.
FACT = read in a file or computed here. INFERENCE = my reasoning. "M" = the experiment history file.

## 0. Bottom line

1. **The plan's headline "+0.001..+0.003, P(>= 0.668) ~25 %" does not survive.** My Monte-Carlo gives a median public
   gain of **+0.0006 with the draft's gates** and **+0.0010 if the leaderboard judges every lane**; P(>= 0.668) is
   **about 1 %** (0.05 % to 7 % across stress cases). The draft's own ranges, fully added, give 3-8 %, so 25 % is
   inconsistent with the draft itself. P(>= 0.6734) < 0.1 %.
2. **"P(new public best) ~75 %" is too low and says nothing.** With 9-13 uploads of near-equal models, a new best
   arrives in 89-92 % of runs even if every item has exactly zero effect (pure seed/sample draws). With my intervals
   it is 98-99 %. About +0.0003 of the expected gain is selection noise that will not carry to the Final Dataset.
3. **The pretrain gate destroys most of the plan's value.** "All-valid non-fine >= 0.6053" would have rejected two
   of the three real capacity wins on the leaderboard, and it cannot see the mechanism of P2-P4 at all (the 12-epoch
   model: all-valid +0.0001, leaderboard -0.0017). P(pass) is 25 % for a lane that is truly worth +0.001 and 5-7 % for
   a working regulariser. Replace it with a "not broken" check and let the leaderboard judge: 4 more uploads, mean
   public gain +0.0007 -> +0.0011, P(>= 0.666) 25 % -> 55 %.
4. **The 5-fold yardstick cannot judge F3 or F4.** Its paired SE for a fine-tune-form change is 0.0003-0.0006
   (all classes) or 0.0006-0.0009 (non-fine): the claimed 0.0004 is right only for the all-class score. MDE is
   0.0009-0.0025 against expected gate effects of about 0.0006. Worse, it is valid-period data, the same yardstick
   family that put all three "more fitting" variants on the wrong side of the leaderboard. More sequences reduce
   variance, not that bias.
5. **F1's soup is worth about +0.0002, not +0.0003..+0.0008** (new measurement on three existing seed pairs).
   **F4 duplicates a public null** (jy447: replay +0.00003 public; LwF and DER worse on their gate).
6. **Under auto-pick the draft's rule is backwards.** The bit-identical fast build scores 0.66499 < 0.66505, so it can
   never be auto-picked. The only way to get a 25-minute final entry is for a fast-build upload to score above
   0.66505; four seed twins do that with probability 0.80 (0.90 with the soup) at zero expected private cost.
7. Slots: the draft as written needs 8-11 of ~25; with the leaderboard as judge 13-14 (16-17 with all four twins).
   Affordable. The binding limit is 5 per day on Nov 11-12, not the total.

---

## 1. What I computed (all FACT)

### 1.1 Sampling error on all 1,873 valid sequences (`se_allvalid.out`; 19 pretrain pairs vs the LB-best pretrain)
| Quantity | Value |
|---|---|
| Paired SE of a non-fine delta, sequence bootstrap | median **0.00043** (range 0.00030-0.00071) |
| Paired SE of an all-class delta | median **0.00034** (0.00024-0.00047); big-model cluster 0.00029 |
| Chain-cluster bootstrap vs plain (1,496 clusters, 284 with more than one sequence, largest 6) | ratio 0.98-0.99: chaining does not inflate the SE |
| Clusters split across the 5 folds | 0 |
| Same pairs on H: non-fine SE / all-class SE | 0.0012 / 0.0017 |
| Scaling H -> all valid | non-fine x 1/2.80 (sqrt(1475/205) = 2.68); all-class x 1/4.59 (sqrt(n) says 2.70: H's total is dominated by a few fine sequences) |
| Non-fine score of the reference by fold | 0.6074 / 0.6089 / 0.6056 / 0.5850 / 0.6160 (folds differ by up to 0.031) |

So the all-valid non-fine 95 % half-width is **+-0.00085**, not the "+-0.0005" in the task text and M line 351
(REPORT.md's own CIs, e.g. [-0.0011, +0.0004], agree with my figure).

### 1.2 Fine-tune pairs on H (`se_h.out`)
| Pair type | Non-fine delta SE on H | All-class SE on H |
|---|---|---|
| Fine-tune seed twins, same pretrain (3 independent pairs, 10 epoch rows) | 0.0008-0.0018 (rms 0.0012) | rms 0.0009 |
| Observed twin deltas, same rows | rms **0.0006** | rms 0.0007 |
| Substantive fine-tune-form change (u = 1, crop, soft labels) | **0.0017-0.0025** | 0.0011-0.0017 |
| Tiny change (class weights A, MTP heads) | 0.0003-0.0004 | 0.0002-0.0003 |
| Epoch contrast on the LB-best (e1 vs e2, e3 vs e2) | 0.0030 / 0.0031 | 0.0019 / 0.0021 |
| LB-best e2 vs its own pretrain | +0.0046, SE 0.0037 (z 1.2) | +0.0037, SE 0.0023 (z 1.6) |

- Observed twin deltas are not larger than their own sequence-bootstrap SE, so no population-level seed variance is
  detectable; the seed part of a recipe delta is at most about 0.0005 per pair of runs.
- The step that is worth +0.0031 on the leaderboard is not significant on H (z 1.2-1.6). H cannot see 0.003.

### 1.3 Seed twins: prediction correlation and the gain of averaging two seeds (`twin_blend.out`, raw H predictions)
| Pair (same pretrain, fine-tune seeds 42 / 43) | Pred corr, non-fine | Average minus mean of members, non-fine [95 % CI] | Variance arithmetic | All-class |
|---|---|---|---|---|
| 2x256 control, e2 | 0.99863 | +0.00020 [+0.00018, +0.00024] | +0.00021 | +0.00015 |
| 2x256 control, e3 | 0.99897 | +0.00015 [+0.00014, +0.00017] | +0.00016 | +0.00012 |
| RSEM T6, e3 | 0.99865 | +0.00020 [+0.00018, +0.00023] | +0.00020 | +0.00015 |
| RSEM T6E, e3 | 0.99870 | +0.00020 [+0.00017, +0.00023] | +0.00019 | +0.00014 |
| 3x320 pod vs laptop (same seed) | 0.99989 | +0.00002 | +0.00002 | +0.00001 |
| Two pretrain seeds + fine-tune (adapters 42 / 43) | 0.99668 | +0.00050 [+0.00047, +0.00053] | +0.00050 | +0.00045 |

- Formula rho x (sqrt(K / (1 + (K-1) c)) - 1) reproduces every row to 0.00001. For K = 4 seeds it gives
  +0.00023..+0.00031 non-fine (about +0.0002..+0.00025 all-class); K = 5: +0.00025..+0.00033.
- This is prediction averaging, an upper bound for a weight soup. It matches jy447's public figure for two-seed
  soups (+0.00014..+0.00019).
- The statistic "soup minus mean of its members" has SE about 0.00002-0.00003 on H. It is the one local yardstick in
  this plan that resolves its effect (z > 5).

### 1.4 Board movement (`p1/web/lb_wnn33_all.json`, snapshot 14:39 UTC)
- 22 of the 55 entries ranked 51-105 and 24 of the top 50 set their best in the last 24 h.
- 18 entries sit within 0.001 below 0.66505; 26 entries within 0.003 below it submitted in the last 48 h.
- #10 rose +0.00065 per day over the last two days. For #100 the record bounds the rise at 0 to +0.0003 per day
  (0.66435 was "not in the top 100" on Nov 7; #100 is 0.66526 today). #50's rise: not found.

---

## 2. Item by item

Columns: closest earlier test and whether the item duplicates a dead lever; the draft's expected gain; my re-derived
public score minus 0.66505 with a 90 % interval (for F and P rows the interval includes the upload's own seed and
sample noise); P(the upload beats 0.66505); the stated gate and whether it can resolve the effect.
"Value of a slot" = E[max(0, score - 0.66505)] (`mc3.out`).

| Item | Closest record | Draft | Mine (90 % interval) | P(> 0.66505) | Slot value | Gate verdict |
|---|---|---|---|---|---|---|
| S2 fast prelude rebuild | none (engine) | 0 | exactly -0.00006 (bit-identical to 0.66499) | 0 | 0 | Sound as an engine check. It cannot become the auto-picked entry (section 6). |
| S3 e1 of the laptop twin | Never on the LB. H: e1 is +0.0008 over the pretrain (SE 0.0036), e2 +0.0046. The ledger's two regressions put e1 at 0.66273 / 0.66451 | "direction" | -0.0012 (-0.0029..+0.0005) | 0.12 | +0.00006 | Comparator is sound: twin vs pod differ by corr 0.99989, so +-0.0001. Call a difference under 0.0003 "flat". |
| S3 e3 | LB: every "more fitting" variant lost (-0.0008, -0.0010, -0.0029, -0.0043). Ledger: 0.66408 / 0.66483 | "direction" | -0.0008 (-0.0018..+0.0002) | 0.09 | +0.00003 | Same. About 80 % that both land below 0.66505 and nothing changes. |
| F1 one seed twin | None uploaded | noise probe | 0 +- 0.0004 | 0.50 | +0.00010 | One twin gives sigma a 95 % CI of [0.32 d, 22.6 d]: it does not measure the noise. Four twins plus the base give [0.60 s, 2.87 s]. |
| F1 4-seed soup | #5 seed averaging "nothing" (H); #7 epoch soups = single; jy447 +0.00014..+0.00019; section 1.3 | +0.0003..+0.0008 | **+0.0002 (-0.0001..+0.0006)**; true effect +0.0001..+0.0004 | 0.84 | +0.00022 | "LB" is fine. Add the local check of section 1.3. The draft's upper end is 2-4x the measured arithmetic. |
| F2 5-fold soup | #60, #61 all-valid fine-tunes lost 0.0008 / 0.0010 on the LB (2x256, more steps too); jy447 ships full-data fine-tunes, halving costs 0.0018 | 0..+0.001 | +0.0002 (-0.0003..+0.0007) | 0.71 | +0.00027 | No local test exists (in-sample). LB only. Substitute for the F1 soup: together about +0.0003, not +0.0004. |
| F2 as a yardstick | #91: M's own 10-30 verdict "MDE 0.0013-0.0022 > every remaining lever; standby only" | SE 0.0004 | SE 0.0004-0.0006 all-class, 0.0006-0.0009 non-fine | - | - | Cannot resolve F3 / F4 and is biased for them (section 3.2). |
| F3 soft-label fine-tune | #39 at 2x128. My re-score at e1 / e2: cross-fit labels +0.0017 / +0.0015 and +0.0013 / +0.0001; plain look-ahead labels 0.0000 / -0.0007; each SE 0.002. jy447: gate +0.0006, pure teacher labels -0.00027 public, own-OOF labels -0.00057 public | -0.0003..+0.0008 | +0.0001 (-0.0006..+0.0008) | 0.58 | +0.00024 | Fold gate fails (section 3.2). One R-only run and one upload instead. |
| F4 replay with the frozen pretrain's predictions | **Duplicate of a public null**: jy447 replay +0.0004 gate / +0.00003 public; LwF and DER (replay with stored outputs = this design) worse on their gate. M #83, #86 proxies <= +0.0002 | -0.0005..+0.001 | -0.0001 (-0.0008..+0.0006) | 0.42 | +0.00014 | Fold gate is biased against it by construction. Lowest-value training item. Drop, or run only if S3 shows e1 >= e2. |
| P1 3x384 highway int4 | Never run. Nearest: 3x352 batch 128 (LB -0.0005, all-valid -0.0004), cheap-gate 3x384s (other blocks). Capacity law predicts +0.0010 | +0.0003 +- 0.0007 | +0.0003 (-0.0008..+0.0015), two-peaked: 45 % law holds (+0.0010), 55 % plateau (-0.0001) | 0.62 | **+0.00047** | Gate fails (section 3.1). |
| P2 batch 32 x 4 epochs | 12-epoch pretrain LB -0.0017; 2x128 3-epoch +0.0009 (confounded); batch 128 at 2x256: H -0.0005. Never at width >= 256 | 0..+0.001 | 0.0000 (-0.0012..+0.0012) | 0.50 | +0.00028 | Gate cannot see the mechanism. The record holds two opposite predictions (train-fit law: loss; memorisation reading: gain). |
| P3 dropout 0.2, both stages | Low-rank 3x384 with dropout 0.2: all-valid 0.6034 vs 0.6034 (delta 0.0000); fine-tuned non-fine -0.0014 (SE 0.0015); jy447 "dropout, Zoneout: no gain" | 0..+0.0007 | -0.0002 (-0.0012..+0.0008) | 0.38 | +0.00016 | Same. Weakest lane. |
| P4 weight decay 0.05 on matrices | None (single-valued in 198 runs); jy447 "optimiser swaps: 0" | 0..+0.001 | -0.0001 (-0.0011..+0.0009) | 0.44 | +0.00020 | Same. |

Notes on the table:
- The draft gives P2-P4, F1 and F2 one-sided ranges that start at 0. Every one of them can lose (3x352 with half the
  updates lost 0.0005-0.0010 against the law; the dropout-0.2 model lost 0.0014 non-fine after its fine-tune). The
  one-sided ranges inflate the draft's sum by about +0.0002 per item.
- P(> 0.66505) for the pretrain lanes includes a regression term: 0.66505 is the best of about seven big designs,
  so a new pretrain of the same recipe is expected about 0.0001 below it.
- Substitutes, not additive: {F1 soup, F2 soup}; {S3 e1, F3, F4} all reduce the fit to hard valid labels;
  {P2, P3, P4} share one mechanism and only one pretrain can be shipped. P1 x (P2..P4) needs a second pod round.

---

## 3. The gates

### 3.1 Pretrain gate "all-valid non-fine >= 0.6053 (ref 0.6043)"
FACT, history of the three capacity steps that won on the leaderboard:
| Step | All-valid non-fine delta | LB delta | Passes +0.0010? |
|---|---|---|---|
| 2x256 -> 3x256 | +0.0011 | +0.0013 | yes, by 0.0001 |
| 3x256 -> 4x256 | -0.0004 | +0.0007 | no |
| 4x256 Big2 -> 3x320 Big2 | +0.0004 | +0.0007 | no |

FACT, the only exposure-type experiment: 12-epoch vs 7-epoch 3x256: all-valid +0.0001, non-fine H +0.0003, LB -0.0017.
FACT: inside the six-model cluster, all-valid non-fine has r = -0.10 with the LB (lb_ledger).
FACT: the reference 0.6043 is the maximum of 20 models; three near-equal designs sit at 0.6039.

Operating characteristics (`mc3.out`; SE 0.00043 sampling, 0.0006 with the all-valid-to-LB scatter):
| Truth | P(pass the draft gate) |
|---|---|
| Lane equal to the base | 0.05 |
| Capacity lane truly worth +0.0010 on the LB | 0.25 |
| Regulariser truly worth +0.0010 on the LB | 0.07 |

INFERENCE: under its own gate the plan trains four lanes for about $4 and uploads 0.3 of them on average.

**Replacement (pre-registered):**
- R1 "not broken": all-valid non-fine >= 0.6035 (delta >= -0.0008, about 1.9 SE). P(pass) 0.97 for an equal model,
  0.05 for a lane at the TD97 / plain-3x384 level (-0.0015).
- R1b: fine-tune e2 only (no epoch choice per lane), and H(e4) - H(e2) > -0.010 (recipe_audit's collapse flag, n = 2,
  a warning only).
- R1c: measured or projected platform time <= 40 min.
- Then one upload per lane; the leaderboard judges.

### 3.2 Fold yardstick for F3 / F4 (claimed SE 0.0004)
First-principles SE of a paired delta between two fine-tune recipes, cross-fitted over 1,873 sequences:
| Component | All-class | Non-fine |
|---|---|---|
| Sampling, substantive fine-tune-form change (H SE from 1.2, scaled by 1/2.7..1/4.6 or 1/2.8) | 0.00025-0.0006 | 0.0006-0.0009 |
| Seed noise, 10 independent runs (<= 0.0005 per pair, averaged over 5 folds) | <= 0.0002 | <= 0.0002 |
| Total | **0.0003-0.0006** | **0.0006-0.0009** |
| MDE (5 % two-sided, 80 % power) | 0.0009-0.0017 | 0.0017-0.0025 |

- The claim "0.0004" is inside the range for the all-class score and 1.5-2x too small for the non-fine score. It
  equals jy447's upper figure. M line 210 put the MDE at 0.0013-0.0022, which my numbers reproduce.
- Expected gate effect for F3: about +0.0006 (jy447's figure; public = gate / 3 for label changes; gate gains under
  +0.0004 never showed). With a rule "delta >= +0.0010": P(pass) 0.16-0.33 if the effect is real, 0.01-0.13 if it is
  zero. Not decisive either way.
- Bias (FACT, kill_audit 2.2): proto13, chunk-2000 e6 and the 12-epoch model scored +0.0036 / +0.0011 / +0.0003 on
  non-fine H and -0.0043 / -0.0029 / -0.0017 on the LB; unchained H shows the same (+0.0022, +0.0020). A cross-fit
  over valid is the same period. F3 and F4 change exactly the amount of fit to hard valid labels, so the expected
  error of the fold verdict for them is a bias of unknown size, not the SE.
- Cost of fold-judging both: 15 fine-tunes, about 6 h of the laptop GPU. One R-only run each plus one upload each is
  about 1 h and gives an exact public score.

**Replacement:** F3 = one R-only run, upload e2. F4 = drop (or one run only if S3 shows e1 >= e2 - 0.0003).
F2 is kept only for its soup upload, and only if laptop GPU time is spare after F1 and F3.

### 3.3 Soups
Pre-registered local check that can resolve the effect: soup non-fine H minus the mean of its members >= +0.00015
for K = 4 (expected +0.00023..+0.00031, SE about 0.00003), and soup within 0.0001 of the prediction average of its
members. The earlier proposal "members + 0.0003" (research_archive item 5) sits above the expected effect and would
fail about half of the working soups.

### 3.4 Leaderboard as judge
- FACT: identical weights reproduce to 0.00006. INFERENCE: a re-fine-tuned twin moves by sd 0.0002-0.00035
  (per-upload 0.00015-0.00025; H twin SEs scaled to 1,970 test sequences; lb_ledger's bound 0.00034; jy447 quotes
  +-0.0004). A new pretrain adds 0.0001-0.0003.
- FACT: the paired sampling SE between two big models on about 1,900 sequences is 0.00029, and the six cluster
  designs differ by sd 0.00014 on the LB. They are statistically one model. Every "lost 0.0005-0.0009 to the base"
  is 1.8-3.1 sampling SE against a reference that is the maximum of seven.
- R2 (stacking rule): a variant becomes the base for further work only if it scores >= 0.66505 + 0.0005. Re-set the
  margin to twice the twin sd once the four twins are scored.
- R3: never choose between two candidates on a public difference under 0.0003.

---

## 4. Upload slots

| Use | Draft as written | Leaderboard as judge |
|---|---|---|
| S2 | 1 | 1 |
| S3 | 2 | 2 (1 under auto-pick: e1 only) |
| F1 | 2 | 2, or 5 with all four twins |
| F2 soup | 1 | 1 |
| F3 / F4 | 0-2 (after the fold gate) | 1 (F3) + 0 (F4 dropped) |
| P1-P4 | 0.3 expected (gate pass 5-25 % each) | 4 |
| Combination, final rebuilds | 2-3 | 2-3 |
| **Total** | **8-11** | **13-14; 16-17 with all four twins** |

About 25 slots remain (5 per day on Nov 11-15; up to 4 more today, one was used at 08:46 UTC). The leaderboard as
judge is affordable with 8-12 spare. The constraint is the daily cap: Nov 11-12 carry up to 10 candidate uploads.
Order by slot value: P1, P2, F2 soup, F3, F1 soup, P4, P3, twins, S3 e1, S3 e3.

---

## 5. Monte-Carlo (`mc.out`, `mc2.out`; 400,000 draws; units = public score minus 0.66505)

Model: upload = recipe effect (section 2 intervals; P2-P4 correlated 0.4) + pretrain-specific part (sd 0.0001-0.0003,
persists when the same pretrain is re-fine-tuned or souped) + fine-tune-seed part (sd 0.0001-0.00025, averaged by
soups). The base's own pretrain part carries a selection bias (+0.5 sd). Final step: a 4-seed soup on the best lane
if it beat the base by 0.0003, plus the soft-label form if it looked better.

| Scenario | P(new best) | Median gain | 95th pct | P(>= 0.666) | P(>= 0.667) | P(>= 0.668) | P(>= 0.6734) |
|---|---|---|---|---|---|---|---|
| Every item exactly zero effect (noise only) | 0.89-0.92 | +0.0003 | +0.0008 | 0.01 | 0.000 | 0.0000 | 0 |
| My intervals, draft gates | 0.97-0.98 | +0.0006 | +0.0017 | 0.22-0.25 | 0.03 | 0.0005 | 0 |
| **My intervals, leaderboard judges every lane** | **0.99** | **+0.0010** | **+0.0021** | **0.54** | **0.07** | **0.0014** | **0** |
| Same, every positive item fully additive | 0.99 | +0.0012 | +0.0024 | 0.65 | 0.15 | 0.008 | 0 |
| Same, per-upload noise up to 0.0005 | 0.98 | +0.0011 | +0.0022 | 0.56 | 0.10 | 0.006 | 0 |
| Same, all effect sds x 1.5, fully additive | 1.00 | +0.0016 | +0.0031 | 0.77 | 0.32 | 0.066 | 0 |
| Extreme: sds x 2, noise up to 0.0005, fully additive | 0.99 | +0.0019 | +0.0040 | 0.81 | 0.46 | 0.18 | 0.00001 |
| Draft's own ranges, leaderboard judges, realistic stacking | 1.00 | +0.0014 | +0.0024 | 0.84 | 0.16 | 0.007 | 0 |
| Draft's own ranges, fully additive | 1.00 | +0.0020 | +0.0031 | 0.94 | 0.50 | 0.078 | 0 |
| Draft's own ranges, draft gates, fully additive | 1.00 | +0.0014 | +0.0027 | 0.77 | 0.21 | 0.029 | 0 |

My estimates:
| Claim in the draft | Draft | Mine |
|---|---|---|
| P(new public best) | ~75 % | **~98 %** (89-92 % with no real effect at all) |
| P(>= 0.668) | ~25 % | **~1 %** (0.05 %-7 %; 18 % only in the extreme case) |
| P(public top 50 at the close) | ~25 % | **< 0.5 %** (the #50 score will rise; assumed +0.0005..+0.003 by Nov 15) |
| P(>= 0.6734, public top 10) | < 2 % | **< 0.1 %**; the draft's bound survives |
| Public score after the plan | 0.666-0.668 | **0.6653-0.6671 (5-95 %), median 0.6661** with the leaderboard as judge; 0.6651-0.6667, median 0.6656 with the draft gates |
| Rank | ~50-75 | static rank ~87 at the median; with board drift about 85-105 at the close. P(top 100 at the close) about 0.5 with the leaderboard as judge, 0.3 with the draft gates |

What would have to be true for 0.668: one pretrain lane with a true effect of +0.002 or more. The record's largest
single steps are +0.0031 (fine-tune), +0.0026 (2x128 -> 2x256), +0.0022 (distillation), +0.0013 (depth 2 -> 3).

---

## 6. Auto-pick versus manual selection: sign of the expected value

FACT: the current auto-pick would be the int8 zip (0.66505, three runs of this architecture 42m31s / 46m16s / 45m31s).
FACT: the int4 twin scored 0.66499; the vector prelude is bit-identical, so S2 will also score 0.66499.

| Item | Manual best-of-3 | Auto-pick |
|---|---|---|
| S2 | Needed (a pick must be a scored submission) | No insurance by itself: 0.66499 < 0.66505. An int8 build with the new prelude would tie at exactly 0.66505 in about 36-40 min (INFERENCE from the local -20 %); tie-break rule: not found |
| F1 seed twins, fast build | Zero | **Positive**: P(a fast build tops 0.66505) 0.80 with four twins, 0.90 with the soup; the final entry then runs about 25 min instead of 42-46 |
| F1 / F2 soups, F3 | Zero or positive | Zero or positive (fast builds of the same function) |
| S3 e3 | Zero | **Slightly negative**: 9 % that a model fitted longer to valid becomes the final entry on a separate hidden dataset. Upload e1 only |
| P1 3x384 | Positive | **Negative if it wins narrowly**: 31-35 min, and 58-61 min on a host without VNNI by engine_budget's pre-prelude figure (section 5 there). Worth it only above about +0.0005 [my judgement] |
| P2-P4 (3x320, fast build) | Positive | Zero or positive |
| F4 | About zero | About zero |
| "Do not upload equal-quality variants late" (draft section 4) | - | **Wrong sign while 0.66505 is held by the 42-46 min zip.** Correct only after a fast build holds the best |

M line 273 ("an equal-quality variant only swaps the LB-best by noise, zero or negative EV") assumed the incumbent
was the safe build. It is the slowest build of the best model.

Winner's curse: the public best after about 15 near-equal uploads overstates its own population score by about
+0.0003 (the noise-only row of section 5). Expected private-equivalent gain of the plan: about +0.0006-0.0007.

Selection under manual best-of-3 (draft section 4):
- Pick 2 = the 5-fold soup has prediction correlation about 0.999 with pick 1. E[max of the two] exceeds one pick by
  about 0.56 x sd(difference) = +0.0001. It is nearly a duplicate pick.
- No pick hedges the case that valid adaptation does not transfer to the Final Dataset (public: +0.0031; Final: not
  found). A pretrain-only 3x320 in the fast build (0.66195 public as int8, already scored at 45.5 min) is both the
  "fast model" and that hedge; it needs one upload in the fast build to be selectable.

---

## 7. Plan changes I recommend

1. Drop the +0.0010 all-valid gate for P1-P4. Use R1 / R1b / R1c (section 3.1) and upload every lane that passes.
2. Do not judge F3 / F4 on the folds. F3: one R-only run, one upload. F4: drop.
3. F1: upload all four twins if slots allow (measures the twin sd with 4 dof; under auto-pick it is the timeout
   insurance). Expect +0.0002 from the soup, not +0.0003..+0.0008. Gate the soup locally with section 3.3.
4. F2: run only for its soup upload and only after F1 and F3; it is a substitute for the F1 soup.
5. S3: keep (2 slots, no training), with the rule "a difference under 0.0003 is flat"; expect both below 0.66505
   (78 %). Under auto-pick upload e1 only.
6. Replace the odds in section 0 of the plan with section 5 of this report, and tell the user that the central
   outcome is 0.6656-0.6665 (25-75 %) and rank about 85-105 at the close.
7. Under auto-pick: reverse "no equal-quality variants late" until a fast build holds the public best; keep P1 only
   if S2 measures <= 35 min for it.
8. Under manual: make pick 3 the pretrain-only fast build, not a second fine-tuned model.
9. Fix the stated precisions: all-valid non-fine +-0.00085 (SE 0.00043); 5-fold SE 0.0003-0.0009; one twin does not
   measure LB noise.
10. Order uploads on Nov 11-12 by slot value (section 4).

## 8. Small additions from this lens (none is a gap-sized lever)

| Lever | Mechanism | Expected public gain | P(>= +0.003) | Decisive test |
|---|---|---|---|---|
| Leaderboard judges every non-broken lane | Keeps the right tail of four wide-variance shots that the gate throws away | +0.0004 on the plan's mean (0.0007 -> 0.0011) | 0.001 | Monte-Carlo run here (section 5) |
| All four seed twins uploaded | Order statistics of exchangeable draws; noise calibration; fast-build insurance under auto-pick | +0.0000..+0.0002 public | 0 | Exchangeability: P(some twin > base) = 0.80 (simulated 0.801) |
| Nine-member soup (4 seeds + 5 folds), only if both exist | Variance arithmetic at corr 0.9988 | +0.0003 (+0.0001..+0.0005) | 0 | Section 1.3 formula; local check 3.3 |
| Weight interpolation w0 + lambda (w2 - w0), lambda 0.5-0.75, only if S3 shows e1 >= e2 - 0.0003 | Finer scan of the fine-tune amount with no training. Dead-list #88 was judged on H, which is blind on this axis (kill_audit 2.2) | 0..+0.0005, conditional | 0 | S3 itself |

## 9. Not found / limits

- LB noise between same-recipe retrains: still unmeasured (no twin was ever uploaded). My 0.00015-0.00025 per upload
  is an inference from H twins scaled to 1,970 sequences.
- Fine-tune seed pairs exist only at 2x256. A 3x320 fine-tune over-fits faster, so its seeds may differ more and the
  soup could reach +0.0004; no data.
- Rise of the #50 and #100 scores per day: only bounds (section 1.4).
- Earlier pretrain epochs of the LB-best run (to test "fewer passes" with no pod): only `epoch007.pt` is on disk.
- Final Dataset size, tie-break between equal public scores, and the selection rule itself: not found.
- My effect intervals are judgement anchored on the record; the stress rows of section 5 show how far the conclusions
  move if they are 1.5-2x too narrow.
