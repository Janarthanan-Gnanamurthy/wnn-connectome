# kill_audit — adversarial audit of the "dead list" (2026-11-10)

Scope: every lever marked dead / closed / killed / no-go in the experiment history M
(`C:/Users/janag/.claude/projects/D--wnn-connectome-starterpack/memory/connectome-competition-state.md`, plus
`peaks-not-causally-knowable.md`), re-scored where saved H predictions exist.
No training, no GPU, nothing in the repo modified. One sequential CPU job was run (4 min 28 s, below-normal priority).

## 0. Bottom line

1. **No dead idea comes back to life.** 845 saved H prediction files (190 runs) were re-scored on NON-FINE H.
   About 110 experiment-vs-own-size-control comparisons were made. Apart from the levers already confirmed on the
   leaderboard (distillation, width/depth), **not one comparison has a non-fine gain whose 95 % CI excludes 0**.
   The largest non-fine positives among "dead" ideas are +0.0008 to +0.0021 and all sit inside seed noise.
2. **The re-scoring makes most kills stronger, not weaker.** Nine ideas that looked neutral or positive on total H are
   negative on non-fine H (hypersphere head, group heads, level-CE pretraining, coarse mix, sequence-NLL head, ...).
   Seven kills were pure fine-class artefacts on total H, but they turn into ties, not wins.
3. **Two historical kills were false, and both were capacity**: "DEPTH line CLOSED" (3x256, Oct 27) and "2x320 does not
   beat 2x256" (confounded with LA50 labels). Both later paid on the leaderboard (+0.0013, +0.0014).
4. **The yardsticks are weaker than M states.** Non-fine H is better than total H (Spearman with the LB 0.64 vs 0.35 over
   16 LB-scored models), but it is not "8 of 8": it mis-ranks 4 clear LB results, and a single non-fine delta has a
   95 % CI of about ±0.003. No local yardstick predicts the LB of a retrained model to better than ±0.0005–0.0008 (1 sd).
   Six "LB facts" used in M are smaller than that.
5. **Honest size of what is left**: the under-tested items below add up to roughly +0.001 to +0.002 on the public LB.
   Nothing in the dead list is a +0.007 lever. Probability of reaching #10 (0.6722) by reviving dead ideas: under 3 %
   (my judgement, not measured).

---

## 1. What was run (FACT)

| Item | Value |
|---|---|
| Script | `C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/d9b1baef-52cd-41b2-997d-d13ac64289ce/scratchpad/p1/scan_moments.py` |
| Input | every `next/runs/**/oof/ema_epoch*_pred.npy` (smoke / dry / aborted runs skipped), read one file at a time |
| Output | `.../p1/h_moments.npz` — per-sequence weighted moments, 845 files x 256 H sequences x 2 targets |
| Run time | 267.8 s, 0 failures; 35 files skipped (5 `ftcola_*` fold runs that contain no H sequences) |
| Why needed | `next/runs/coarse_scan.json` stores only pooled `coarse`, `other`, `all`; non-fine H is not derivable from those (weighted Pearson is not additive) |
| Sanity 1 | 414 files overlap `coarse_scan.json`: max abs difference 2.7e-15 (all) and 9.3e-15 (coarse) |
| Sanity 2 | reproduces M's non-fine deltas exactly: TD97 −0.0004, HS2 −0.0006, RSI1 −0.0030, lab 3x352 −0.0016, 4x256-Big2 −0.0005 |
| H composition | fine 51 seqs (26.0 % of weight), u.241 48 (15.9 %), u.469 61 (7.9 %), coarse 96 (50.2 %); non-fine = 205 seqs (134 unchained, 71 chained) |

Analysis scripts and raw outputs (same folder):
`ka_lib.py`, `ka_analyze.py`, `kill_audit_rescore.txt` (all comparisons), `kill_audit_rescore_extra.txt`,
`kill_audit_lbnoise.txt`, `kill_audit_all_files.csv` (817 files: total, non-fine, unchained, per-class H).

Column legend used below: `tot` = total-H delta; `NF` = non-fine-H delta with paired-bootstrap 95 % CI over sequences;
`d3` = non-fine delta after dropping the 3 most helpful sequences; `help` = share of non-fine sequences that improve.

---

## 2. Yardstick audit

### 2.1 Every yardstick against the leaderboard (FACT)

16 uploaded models have clean H predictions on disk (2x128 to 3x384; LB 0.65554 to 0.66505).

| Yardstick | Spearman with LB (16 models) | Pair signs right, abs(dLB) >= 0.001 | Big-model family only (10 models, 29 pairs with abs(dLB) >= 0.0004) |
|---|---:|---:|---:|
| Total H | +0.35 | 60 / 88 (68 %) | 23 / 29 |
| **Non-fine H** | **+0.64** | **69 / 88 (78 %)** | **26 / 29** |
| Non-fine, unchained only | +0.64 | 69 / 88 | 19 / 29 |
| Unchained total | +0.30 | 58 / 88 | 19 / 29 |
| Coarse only | +0.47 | 62 / 88 | 24 / 29 |
| Fine only | +0.08 | 50 / 88 (57 %, chance) | 15 / 29 |

- Non-fine H is the best H-based yardstick. Fine-class H is noise (Spearman +0.08).
- The Nov-7 advice "use unchained H as the local score" is **not** supported: dropping the chained sequences makes the
  big-model ranking worse (19 / 29 vs 26 / 29).

### 2.2 Where non-fine H is wrong (FACT)

| Comparison | Non-fine H | d3 | help | LB |
|---|---:|---:|---:|---:|
| proto13 (13-epoch fine-tune) vs D1 | **+0.0036** [−0.0024, +0.0098] | −0.0006 | 33 % | **−0.0043** |
| chunk2000 e6 vs 2x256 e3 | **+0.0011** [−0.0047, +0.0076] | −0.0034 | 40 % | **−0.0029** |
| TXC0 (3-ep pretrain, ft e3) vs D1 (5-ep, ft e6) | **−0.0023** [−0.0065, +0.0020] | −0.0039 | 63 % | **+0.0009** |
| 3x256 12-epoch vs 3x256 7-epoch | +0.0003 [−0.0028, +0.0036] | −0.0014 | 47 % | **−0.0017** |
| 4x256 Big2 labels vs old labels | +0.0024 [−0.0002, +0.0048] | +0.0013 | 46 % | +0.00004 |

Three of the five differ in the **amount of training / fine-tuning**. INFERENCE: every H variant (also unchained
non-fine: proto13 +0.0022, chunk2000 +0.0020) rewards longer fitting of the valid period that the test does not reward.
H is therefore unusable for choosing fine-tune length, and that choice has only ever been made on H.

### 2.3 The robust statistics do not separate winners from losers (FACT)

| Real LB winner | Non-fine H | d3 | help |
|---|---:|---:|---:|
| 3x256 vs 2x256 (LB +0.0013) | +0.0003 [−0.0029, +0.0037] | −0.0016 | 48 % |
| old 4x256 vs old 3x256 (LB +0.0007) | +0.0003 [−0.0023, +0.0027] | −0.0009 | 44 % |
| 3x320 Big2 vs old 3x256 (LB +0.0014) | +0.0031 [+0.0005, +0.0060] | +0.0018 | 44 % |
| 3x320 Big2 vs 2x256 (LB +0.0027) | +0.0034 [+0.0002, +0.0065] | +0.0019 | 44 % |
| D1 vs ftT0, distillation (LB +0.0022) | +0.0050 [+0.0013, +0.0086] | +0.0034 | 41 % |

"Helped >= 50 % of sequences" fails for every real winner, including the LB-best. "Drop-best-3 >= 0" rejects two of five
real winners. Neither rule should be used as a gate.

### 2.4 Precision (FACT)

- CI half-width of a single-seed non-fine delta: 0.0026–0.0035 (six typical pairs). Total H: 0.0021–0.0058.
- Same-recipe noise on non-fine H: D2 vs D1 (seed, 2x128) −0.0016; T0 s43 vs s42 +0.0012; 2x256 fine-tune seed 43 vs 42
  −0.0011 (e2) / +0.0004 (e3); 5090 vs L40S +0.0010; 3x320 laptop vs pod −0.0003.
- So five of M's "8 of 8" sign matches rest on deltas of 0.0003–0.0006, each about 0.3 sd. They are weak evidence one by one.

### 2.5 Leaderboard noise for retrained models has never been measured (FACT + INFERENCE)

FACT: identical weights re-uploaded in other number formats differ by 0.00004–0.00006, so the LB itself is exact.
FACT: no same-recipe / different-seed pair was ever uploaded.
FACT (`kill_audit_lbnoise.txt`): for the 10 GRU-family uploads, a straight-line fit of LB on the best local yardstick leaves

| Local yardstick | Pearson | Residual sd | Residual sd without the 12-epoch model |
|---|---:|---:|---:|
| All-valid pretrain non-fine (1,873 seqs) | +0.64 | 0.00081 | 0.00053 |
| H fine-tuned non-fine (205 seqs) | +0.66 | 0.00080 | 0.00060 |
| H fine-tuned total | +0.40 | 0.00098 | 0.00078 |

INFERENCE: LB differences below about 0.001 between two retrained models are not distinguishable from unexplained
spread. That covers TD97 (−0.0005), lab 3x352 (−0.0005), 4x256 vs 3x320 (−0.0007), RSI1 (−0.0008), HS2 (−0.0009) and
depth 3→4 (+0.0007). Read them as "no gain shown", not as "measured loss". The decisions do not change.
The 12-epoch pretrain (−0.0017, residual −0.0017) is the one LB loss no local yardstick explains.

---

## 3. Re-scoring results (FACT; full list in `kill_audit_rescore.txt`)

### 3.1 The only non-fine positives among dead ideas

| Dead idea (scale) | Total H | Non-fine H [CI] | d3 | Reading |
|---|---:|---:|---:|---|
| CoLA in-place co-teacher A1 vs T0 (2x128, hard labels) | +0.0008 | +0.0021 [−0.0017, +0.0051] | +0.0010 | superseded: offline distillation gives +0.0061 [+0.0034, +0.0087] on the same control |
| Hybrid TCN+GRU+attention, pretrain (1.69M) | −0.0005 | +0.0016 [−0.0003, +0.0035] | +0.0005 | fine class −0.0050 hid it; after fine-tune +0.0002 / −0.0001 → tie |
| minGRU 4xd256, pretrain (2.51M) | +0.0013 | +0.0014 [−0.0007, +0.0032] | +0.0008 | all four classes up; after fine-tune +0.0011 / +0.0008; versus the 3x256 GRU (1.72M) +0.0001 / +0.0006 → equals a GRU of similar size |
| LVs (sqrt-weighted level CE) vs LVpre | +0.0005 | +0.0014 [−0.0004, +0.0036] | +0.0002 | help 36 %; LVpre itself is −0.0020 vs D1 |
| Adapters G3, seed 43 | +0.0007 | +0.0010 [−0.0017, +0.0035] | −0.0002 | seed 42 is −0.0011 |
| t0 / t1 specialists combined (2x128, 2 ep) | −0.0012 | +0.0007 [−0.0016, +0.0032] | −0.0004 | tie at 2x the compute |
| RSEM T6 at e5 (2 seeds) | −0.0003 / −0.0009 | +0.0007 / +0.0004 | <0 | negative at e3 on both seeds (−0.0012 / −0.0016) |

### 3.2 Total-H "neutral or positive" that is negative on non-fine H

| Idea | Total H | Non-fine H [CI] | Coarse |
|---|---:|---:|---:|
| Hypersphere head 6 ep (2x128) | +0.0027 | −0.0004 [−0.0033, +0.0024] | −0.0009 |
| Group heads G2 vs D1 | +0.0022 | −0.0018 [−0.0043, +0.0011] | −0.0042 |
| Adapters G3 seed 42 | +0.0021 | −0.0011 | −0.0022 |
| LVseq (sequence NLL) | +0.0025 | −0.0028 | −0.0030 |
| Level CE from pretraining (LVpre) | +0.0004 | −0.0020 [−0.0055, +0.0017] | −0.0045 |
| Coarse mix M2 | +0.0004 | −0.0029 [−0.0064, +0.0004] | −0.0041 |
| Coarse mix M1 | −0.0010 | **−0.0045 [−0.0081, −0.0014]** | −0.0093 |
| QT03 (ranking teacher + student) | +0.0005 | **−0.0039 [−0.0077, −0.0002]** | −0.0050 |
| Latch, detached, mean head (2x256) | −0.0004 | −0.0023 [−0.0059, +0.0011] | −0.0048 |

### 3.3 Kills that were fine-class artefacts on total H (they become ties)

| Idea | Total H | Non-fine H | Fine class |
|---|---:|---:|---:|
| Deep-transition GRU (2x128, 2 ep) | −0.0017 | +0.0001 [−0.0018, +0.0020] | −0.0057 |
| Hybrid, fine-tune e2 | −0.0012 / −0.0018 | +0.0002 / −0.0001 | −0.0043 / −0.0052 |
| Level head at 2x256 (LV256, e3) | −0.0009 | +0.0002 [−0.0026, +0.0029] | −0.0031 |
| Lattice belief filter head (LBF1, e6) | −0.0013 | −0.0002 [−0.0031, +0.0025] | −0.0039 |
| i1-book drop | −0.0006 | +0.0005 [−0.0012, +0.0022] | −0.0033 |
| Raw / plain / no-norm inputs (Traw vs T0) | −0.0035 | +0.0011 [−0.0045, +0.0065] | −0.0139 |
| t0 / t1 specialists | −0.0012 | +0.0007 | −0.0054 |

### 3.4 Architecture families on non-fine H (all 2x256-budget, single seed)

| Backbone | Pretrain NF vs 2x256 GRU | Fine-tune NF, best vs best | Verdict |
|---|---:|---:|---|
| 3x256 GRU (reference, LB +0.0013) | +0.0012 [−0.0007, +0.0033] | +0.0003 | LB winner |
| minGRU 4xd256 | +0.0014 | +0.0008 [−0.0039, +0.0054] | equals the 3x256 GRU |
| Hybrid | +0.0016 | −0.0001 | tie, about 5x inference cost |
| SSM d192 L4 | +0.0003 | −0.0021 (coarse −0.0047) | loses |
| Transformer 4xd256 | +0.0003 | −0.0038 (coarse −0.0089) | loses |
| Event-attention Transformer | n/a (e10 file not on disk) | −0.0025 (coarse −0.0064) | loses |
| + structured spread head | n/a | **−0.0065 [−0.0113, −0.0015]** | loses |
| RSEM T6E, seeds 42 / 43 | n/a | −0.0032 / **−0.0040 [−0.0071, −0.0009]** | loses |

### 3.5 Other points the re-score settles

- **u = 1.0 in the fine-tune (3x320)**: −0.0007 [−0.0041, +0.0030] at e2, +0.0007 at e3. A tie. M's "the scored-row
  weighting u = 0.1 is worth about +0.001" is not supported; it agrees with the Oct-30 finding that the fine-tune gain is
  domain adaptation, not mask adaptation.
- **MTP heads in the fine-tune**: −0.0001 [−0.0009, +0.0007]. The tightest null in the whole history.
- **chunk 2000**: at equal epoch 3 it is +0.0002 from the control. Its LB loss (−0.0029) came with 6 epochs instead of 3,
  so the upload tested fine-tune length, not TBPTT horizon.
- **Fine-tune epoch for big models**: e1 vs e2 −0.0034 to −0.0038, e3 vs e2 −0.0014 to −0.0016 (3x320, two machines);
  4x256 e3 vs e2 −0.0011. All CIs include 0 (half-width 0.005). H prefers e2 but cannot resolve it (see 2.2).

---

## 4. The dead list

Evidence codes: **LB** leaderboard-tested · **R2** trained with >= 2 seeds or robust statistics (all-valid 1,873-seq CI,
tight paired CI) · **T1** trained, single seed, judged on total H · **T1n** trained, single seed, judged on non-fine H ·
**PX** CPU proxy or probe on frozen predictions · **ARG** argument only.
Verdicts: **SD** solidly dead · **PD** probably dead · **UT** UNDER-TESTED.
"NF" = my non-fine re-score versus the own-size control; blank = no saved predictions or not applicable.

### 4.1 Ensembles and members

| # | Lever | Date | Scale | Ev. | Measured effect | NF re-score | Verdict |
|---|---|---|---|---|---|---|---|
| 1 | Fine-tune of ckbest on R (base had seen R) | 10-26 | 2x128 | T1 | −0.008 by e6 | | SD (mechanism) |
| 2 | Diverse members m2 multiscale / m3 raw-plain | 10-26 | 2x128 | T1 | ensemble +0.0002 / +0.000, corr 0.985–0.989 | | PD |
| 3 | Wide-model averages (lr5e5, LA50, W320) | 10-27 | 2x256 | PX | within ±0.0002 | | PD |
| 4 | Blend CTRL + RSEM T6 | 10-28 | 2 x 2x256 | LB | 0.66220 vs 0.66235, 60m21s | members: T6 e5 +0.0007 vs CTRL | SD (time) |
| 5 | Seed-averaging CTRL (2 seeds) | 10-28 | 2x256 | PX | "nothing" | | PD |
| 6 | Pretrain-model means (2 / 4 / 8 models) | 11-10 | 3x320 class | R2 | all-valid +0.0003 / +0.0004 / −0.0003 | | SD |
| 7 | Weight soups of fine-tune epochs | 10-27 | 2x256 | PX | 0.6797–0.6799 = single e3 | | PD; **seed soups never tested (UT)** |

### 4.2 Architecture and capacity

| # | Lever | Date | Scale | Ev. | Measured effect | NF re-score | Verdict |
|---|---|---|---|---|---|---|---|
| 8 | Transformer / TCN / SSM verdicts sourced from jy447 | 10-26 | — | ARG | — | | superseded by 9–15 |
| 9 | StreamTransformer 4xd256 | 10-28 | 2.38M | T1 | −0.0010 [−0.0057, +0.0037] | −0.0038 [−0.0103, +0.0025] | PD |
| 10 | minGRU 4xd256 (two fine-tune lrs) | 10-28 | 2.51M | T1 | +0.0002 [−0.0034, +0.0035] | +0.0008; = 3x256 GRU | PD (no gain at equal size, no engine) |
| 11 | Hybrid TCN + GRU + attention | 10-28 | 1.69M | T1 | −0.0018 [−0.0062, +0.0019] | −0.0001 (fine-class artefact) | PD (tie, 5x cost) |
| 12 | Event-stream attention TFM2EV | 10-29 | — | T1 | −0.0019 [−0.0049, +0.0007] | −0.0025 | PD |
| 13 | Structured spread / move head | 10-29 | — | T1 | −0.0098 [−0.0133, −0.0063] | −0.0065 (CI excl. 0) | SD |
| 14 | Transformer-sized recipe (lr 3e-4, wd 0.1, 10 ep) | 10-29 | — | T1 | pretrain 0.6764 vs 0.6773 | | PD |
| 15 | SSM (Mamba-2 / SSD) | 11-05 | 1.11M | T1 | −0.0024 [−0.0061, +0.0008] | −0.0021 | PD; SSM v2 never run |
| 16 | Deep-transition GRU dt2 | 10-27 | 2x128, 2 ep | T1 | −0.0017 [−0.0059, +0.0009] | +0.0001 | PD on cost (1.6x per row) |
| 17 | **Depth 3x256 ("DEPTH line CLOSED")** | 10-27 | 3x256 | T1 | 0.0000 [−0.0021, +0.0022] | +0.0003 | **FALSE KILL: LB +0.0013 on 11-07** |
| 18 | **Width 2x320 ("does not beat 2x256")** | 10-27 | 2x320 | T1 | 0.6784 vs 0.6798, LA50 labels vs LA25 | +0.0002 vs 2x256 with the same LA50 labels | **FALSE KILL (confounded): width later LB +0.0014** |
| 19 | Lattice belief filter head LBF1 | 10-27 | 2x128 | T1 | −0.0013 (e6), 50/50 blend +0.0003 | −0.0002 | PD |
| 20 | RSEM 6-regime (round 1) | 10-28 | 2x256 | T1 | −0.0019 [−0.0059, +0.0015] | −0.0028 | PD |
| 21 | RSEM no-regime | 10-28 | 2x256 | T1 | −0.0031 | −0.0026 [−0.0053, −0.0001] | SD |
| 22 | RSEM T6 (teacher tick head) | 10-28 | 2x256, 2 seeds | R2 | −0.0006 at e5 | e3 −0.0012 / −0.0016 | SD as a gain |
| 23 | RSEM T6E (event heads) | 10-28 | 2x256, 2 seeds | R2 | −0.0014 | −0.0032 / −0.0040 | SD |
| 24 | Hold & Strike two-speed HS2 | 11-09 | 5.6M | LB | 0.66419 (−0.0009) | −0.0006 | SD |
| 25 | Hold & Strike HS1 | 11-09 | 7.9M | R2 | all-valid −0.0008 (P>0 0.03) | −0.0028 | SD |
| 26 | 3x384 plain blocks (+TD97) | 11-08 | 2.87M | R2 | all-valid −0.0021 [−0.0030, −0.0012] | −0.0035 | SD |
| 27 | 3x384 resscale init 0.1 | 11-08 | 2.87M | R2 | all-valid −0.0013 | −0.0043 | SD |
| 28 | 3x384 resscale init 1.0 | 11-08 | 2.87M | LB | 0.66425 (−0.0008) | −0.0030 | SD |
| 29 | 3x384 low-rank gate, ± dropout 0.2 | 11-08 | 3.09M | R2 | all-valid −0.0009 [−0.0018, −0.0001] both | −0.0021 / −0.0036 | PD |
| 30 | 4x256 instead of 3x320 | 11-08 | 2.24M | LB | 0.66439 vs 0.66505 | −0.0005 | PD (inside LB spread) |
| 31 | 12-epoch pretrain | 11-07 | 3x256 | LB | 0.66194 (−0.0017) | +0.0003; all-valid +0.0001 | PD; unexplained locally; shorter than 7 never tried |
| 32 | 3x352 (batch 128, lab PC) | 11-09 | 3.17M | LB | 0.66453 (−0.0005) | −0.0016; all-valid −0.0004 | PD (inside LB spread; lowers the prior for 3x384) |
| 33 | Bigger look-ahead teacher (3x256 CoLA) | 11-08 | teacher | R2 | teacher H 0.757998 vs 0.757982 | | SD |
| 34 | Gen-2 causal teachers (Big3) | 11-08 | teacher | PX | H +0.0002, all-valid +0.0019 | | PD (labels are worth ~0 on the LB, see 47) |
| 35 | Highway 3x384 with int8 | 11-08 | timing | — | ~60 min | | reopened by the int4 engine (not dead) |
| 36 | Event-driven row skipping | 11-10 | engine | PX | stale rows 7.5 % | | SD |

### 4.3 Labels and distillation

| # | Lever | Date | Scale | Ev. | Measured effect | NF re-score | Verdict |
|---|---|---|---|---|---|---|---|
| 37 | CoLA in-place co-teacher | 10-26 | 2x128 | T1 | +0.0008 (seed spread 0.0019) | +0.0021 [−0.0017, +0.0051] | superseded by offline distillation |
| 38 | Cross-fitted look-ahead labels | 10-27 | labels | R2 | 0.7721 vs 0.7768, CI excl. 0 | | SD |
| 39 | Soft / look-ahead labels in the fine-tune | 10-27 | 2x128 | T1 | 0.6731 / 0.6730 vs 0.6736; D1 0.6751 vs 0.6767 | −0.0017, +0.0002, −0.0007, −0.0010 | PD |
| 40 | LA50 labels, narrow (D3) | 10-27 | 2x128 | T1 | +0.0007 | −0.0004 | PD |
| 41 | LA50 labels, wide | 10-27 | 2x256 | R2 | −0.0014; all-valid −0.0009 | −0.0006 | SD |
| 42 | LA100 labels | 10-27 | 2x128, 2x256 | R2 | −0.0010 / −0.0034; all-valid −0.0017 | −0.0028 / −0.0035 | SD |
| 43 | w_la 0.25 / 0.75 (LA50) | 10-27 | 2x128 | T1 | −0.0016 / −0.0009 | −0.0011 / −0.0008 | PD (flat optimum; never at 3x320) |
| 44 | w_la 1.0 (W1) | 11-10 | 2x128, 3 ep | T1n | −0.0008 to −0.0012 at 6 checkpoints | −0.0008 / −0.0011 | PD |
| 45 | 8 causal teachers (Sc8) | 10-27 | 2x128 | T1 | −0.0006 | −0.0001 | PD |
| 46 | TD(λ) labels, narrow (TD99 / TD97) | 11-04 | 2x128 | T1 | −0.0012 / −0.0002 | −0.0023 [−0.0044, −0.0003] / −0.0012 | PD |
| 47 | Labels Big2 vs old on 4x256 | 11-08 | 4x256 | LB | +0.00004 | +0.0024; all-valid +0.0017 | labels ≈ 0 on the LB |
| 48 | TD97 at 3x320 | 11-08 | 3x320 | LB | 0.66453 (−0.0005) | −0.0004; all-valid −0.0016 | SD |
| 49 | TDMIX at 3x320 | 11-08 | 3x320 | R2 | all-valid −0.0010 [−0.0016, −0.0003] | −0.0013 | SD |
| 50 | K5 / K10 / LB03 / LB1 / CUR students | 11-04 | 2x128 | — | killed mid-pretrain by a change of plan | | **UT: no verdict exists** |
| 51 | Ranking-loss students QR01 / QR03 / QT03 | 11-04 | 2x128 | T1 | −0.0003 / −0.0022 / +0.0005 | +0.0006 / −0.0023 / −0.0039 | PD |
| 52 | Soft abs(y) weights from the teacher | 10-27 | — | PX | 7 of 8 gates failed | | PD |
| 53 | Born-again labels | 10-30 | 2x256 | PX | proxy 0.67962 <= ft3 | | PD |
| 54 | Truth direction x teacher size (A3) | 11-09 | 2x128, 3 ep | T1n | −0.0093 [−0.015, −0.004] | −0.0099 | SD |
| 55 | 0.15 smoothed truth + 0.85 teacher (A4) | 11-09 | 2x128, 3 ep | T1n | −0.0014 to −0.0017 | −0.0014 [−0.0028, 0.0000] | PD |
| 56 | Raw truth mix / truth only (lab PC) | 11-09 | 3x352 | T1n | −0.0046 (CI excl. 0) / −0.009 | | SD |
| 57 | 0.15 raw truth (A1), class-targeted truth (A2) | 11-09 | — | — | never run here | | UT, low prior given 55–56 |
| 58 | Per-class w_la | 11-10 | — | ARG | curve flat ±0.001 | | PD |
| 59 | Teacher-ceiling hypothesis | 11-10 | 21 models | PX | truth-only models share 92–93 % of the teacher's wrong calls | | SD |

### 4.4 Fine-tune stage

| # | Lever | Date | Scale | Ev. | Measured effect | NF re-score | Verdict |
|---|---|---|---|---|---|---|---|
| 60 | All-valid fine-tune, lr 1e-4, e3 of 6 | 10-27 | 2x256 | LB | −0.0008 | | PD |
| 61 | All-valid fine-tune, lr 5e-5, e6 | 10-28 | 2x256 | LB | −0.0010 | | PD (two losses, each about 1.5 residual sd; never at the 3x320 e2 recipe) |
| 62 | Long fine-tune + warm restart (proto13) | 11-05 | 2x128 | LB | −0.0043 vs D1 | +0.0036 (H is blind) | SD |
| 63 | chunk 2000 / 5000 in the fine-tune | 10-27, 11-06 | 2x256 | LB | ~0.6595 (−0.0029) at **e6** | +0.0002 at equal e3 | SD for "e6"; horizon itself is a tie |
| 64 | Fine-tune lr 5e-5 (wide) | 10-27 | 2x256 | T1 | 0.6792 vs 0.6798 | −0.0005 | PD |
| 65 | Fine-tune lr 2e-4 (narrow) | 10-26 | 2x128 | T1 | tie | −0.0013 [−0.0075, +0.0042] | PD |
| 66 | Hypersphere prototype head | 11-05, 11-08 | 2x128, 3x320 | T1n | 3x320: −0.0004 (d3 −0.0009) | 2x128 −0.0004; 3x320 −0.0011 | SD |
| 67 | HL-Gauss / CORAL / TEA heads | 11-05 | 2x128 | T1 | +0.0009 / +0.0005 / below control | −0.0009 / +0.0004 / 0.0000 | PD |
| 68 | Level head LV03 / LV1 / LVpre / LV256 | 11-04 | 2x128, 2x256 | T1 | −0.0002 / −0.0008 / +0.0004 / −0.0009 | −0.0008 / −0.0027 / −0.0020 / +0.0002 | PD |
| 69 | Level CE weighted by abs(y) (LVy / LVs) | 11-04 | 2x128 | T1 | +0.0001 / +0.0010 vs LVpre | +0.0002 / +0.0014 | PD |
| 70 | Sequence-NLL level filter (LVseq 1 / 2) | 11-04 | 2x128 | T1 | +0.0029 CI [−0.007, +0.018] | −0.0028 / +0.0006 | PD |
| 71 | Lattice latch, end-to-end | 11-06 | 2x256 | T1 | mean head −0.010 at pretrain e7 | | SD |
| 72 | Lattice latch, detached | 11-06 | 2x256 | T1 | −0.0004 [−0.003, +0.003] | −0.0023 | PD |
| 73 | Gate training / staircase outputs | 11-06 | 2x256 | T1 | staircase 0.647–0.658 vs raw 0.680 | | SD for score |
| 74 | MTP heads in the fine-tune | 11-06 | 2x256 | R2 | 0.0000 | −0.0001 [−0.0009, +0.0007] | SD |
| 75 | MTP from pretraining | 11-06 | 2x128 | T1 | −0.0017 / −0.0024 | −0.0014 / −0.0028 | PD |
| 76 | MTP test-time self-correction | 11-06 | 2x256 | PX | in-sample +0.0012–0.0016; cross-fit +0.0009 / 0.0000; 5 seqs carry 91–95 % | | PD |
| 77 | Scored-only (u → 0) | 10-30 | 2x256 | PX | readout refit −0.0006 to −0.0028 | | PD |
| 78 | u = 1.0 fine-tune | 11-10 | 3x320 | T1n | best epoch −0.0010 | e2 −0.0007, e3 +0.0007 | PD (tie; "u = 0.1 is worth +0.001" unsupported) |
| 79 | Class-weighted fine-tune (CWA / CWB) | 11-09 | 3x320 | T1n | −0.0004 / −0.0019 | CWB [−0.0037, −0.0004] | SD |
| 80 | Crop augmentation in the fine-tune | 11-10 | 3x320 | T1n | −0.0019 at e2 | −0.0019 [−0.0053, +0.0013] | PD; pretrain crop never run |
| 81 | Predicted-mask weighting of train rows | 10-30 | 2x256 | PX | captures 35–42 % of the gain (bar 50 %) | | PD |
| 82 | Layer-wise freeze / splice | 10-30 | 2x256 | PX | best −0.0001 | | PD |
| 83 | Anchors L2-SP / KD / EMA | 10-30 | 2x256 | PX | interpolation path tops at +0.0002 | | **UT as real training: a replay fine-tune was never trained** |
| 84 | One-stage joint training with valid | 10-30 | — | ARG | old LB 0.65662 vs 0.65765, confounded | | UT, low prior |
| 85 | Class / age reweighting | 10-30 | 2x256 | PX | in-sample +0.00004, cross-fit −0.0031 | | PD |
| 86 | Domain-importance weighting of train | 10-30 | 2x256 | PX | effective sample 10.8 of 2,500 | | PD |
| 87 | Earlier pretrain parent (e3 / e4) | 10-27 | 2x256 | PX | −0.0013 / −0.0002 | | PD |
| 88 | Regime hedge pre + 0.75 (ft − pre) | 10-27 | 2x256 | PX | ≈ 0 | | PD |
| 89 | Density-shaped unscored weight | 10-27 | 2x256 | PX | +0.0006 (P>0 0.67) | | PD |
| 90 | Pretrain-only upload | 11-09 | 3x320 | LB | −0.0031 | −0.0046 | SD (proves the fine-tune) |
| 91 | 5-fold cross-fit gate | 10-30 | — | ARG | MDE 0.0013–0.0022 | | never run (UT as a yardstick) |
| 92 | Learned warm-up | 10-27 | — | PX | dip comes from the data | | PD |

### 4.5 Loss, output shaping, calibration

| # | Lever | Date | Scale | Ev. | Measured effect | NF re-score | Verdict |
|---|---|---|---|---|---|---|---|
| 93 | Batch-Pearson pretrain | 11-07 | 2x128, 2 seeds | R2 | −0.0012 / −0.0024 | −0.0021 [−0.0039, −0.0001] / −0.0015 | SD |
| 94 | Profit / bounded-position outputs | 11-07 | 2x256 | PX | −0.0014 to −0.074 | | SD |
| 95 | abs(y)^p peak-weighted MSE | 11-04 | — | PX | preview: small levels overshoot 2.6–3.9x | | PD (never trained) |
| 96 | Quantile map / weighted map / QM-trained students | 11-03, 11-04 | 2x128–2x256 | PX + T1 | −0.033 to −0.066 | | SD |
| 97 | Snap to ticks / staircase / flatten / freeze | 10-27, 11-04 | 2x256 | PX | −0.0058 to −0.063 | | SD |
| 98 | Causal smoothing, slew limit, despike, clip | 11-03 | 2x256 | PX (cross-fit) | every grid point <= 0 | | SD |
| 99 | Magnitude rescale, global and per class | 11-04 | 2x256 | PX | 0.0000 / −0.002; per class −0.0013 to −0.0017 | | SD |
| 100 | Per-bucket readout calibration | 10-27 | 2x128 | PX (cross-fit) | −0.002 to −0.010 | | SD |
| 101 | Per-unit calibration and routing | 10-27, 11-10 | — | PX | <= +0.0001; in-sample +0.0004 | | SD |
| 102 | t0 / t1 link constraints | 11-05 | 2x256 | PX | −0.0031 [−0.0059, −0.0006]; spread constraint −0.0060 | | SD |
| 103 | Gradient clipping | 11-05 | 2x128 | PX | never binds after warm-up | | SD |
| 104 | Per-target specialists | 11-05 | 2x128, 2 ep | T1 | −0.0012 [−0.0050, +0.0016] | +0.0007 | PD on cost (2x compute for a tie) |
| 105 | Level decoder / settling window / confidence gate | 11-04, 11-06 | — | PX | 0.445–0.657 vs raw 0.680 | | SD for score |

### 4.6 Information, features, test-time

| # | Lever | Date | Scale | Ev. | Measured effect | Verdict |
|---|---|---|---|---|---|---|
| 106 | Spread reading (t0 + t1), three efforts | 10-26, 10-28 | — | PX | scored-row AUC 0.62–0.65; swap −0.0014 to −0.030 | SD |
| 107 | Order-book decoding (decoder, scope check) | 10-27, 11-09 | — | PX | <= +0.003 AUC, <= +0.001 coarse WP; 4 states = 99.6 % of holds | SD |
| 108 | Hand-crafted linear features | 10-26 | — | PX | <= 0 | PD |
| 109 | i0-only inputs | 10-29 | 2x128, 2 ep | R2 | −0.0121 [−0.015, −0.009]; NF −0.0109 | SD |
| 110 | i1-book drop | 11-05 | 2x128, 2 ep | T1 | −0.0006 [−0.0019, +0.0007]; NF +0.0005 | PD (tie) |
| 111 | Multiscale-EMA inputs (Tms teacher) | 10-26 | 2x128, hard labels | T1 | −0.0009 vs T0; NF +0.0007 / −0.0005 vs the two T0 seeds | PD (tie; never at scale) |
| 112 | Mirror augmentation | 11-05 | — | PX | 12 of 112 columns have a partner | SD |
| 113 | Residual scan of slow features | 11-05 | — | PX | +0.0008 n.s.; one sequence | PD |
| 114 | Donchian features and aux target | 11-07 | — | PX | cross-fit −0.001; aux +0.0004 | SD |
| 115 | Classic indicators | 11-07 | — | PX | −0.0031 to −0.030 | SD |
| 116 | LightGBM gating / CNN + LightGBM | 11-07 | — | PX + small train | 0.6642–0.6679 vs 0.6798 | SD |
| 117 | kNN retrieval memory | 11-06 | — | PX | −0.0005 (and a cross-sequence lookup) | SD |
| 118 | Big-jump direction probes (8 feature families) | 11-09, 11-10 | 697 coarse seqs | PX (chain-grouped CV) | stack AUC below the GRU's in every probe | SD |
| 119 | Jump post-processing | 11-05 | — | PX | −0.001 to −0.037 | SD |
| 120 | Coarse specialist (coarse-only training) | 11-07 | 2x128 | T1 | coarse −0.0049 to −0.0104 | SD |
| 121 | Coarse mix M1 / M2 | 11-07 | 2x128 | T1 | −0.0010 / +0.0004; NF −0.0045 / −0.0029 | SD |
| 122 | Group heads G1 / G2 | 11-07 | 2x128 | R2 | +0.0003 / +0.0022, fragile; NF −0.0004 / −0.0018 | SD |
| 123 | Adapters G3 | 11-07 | 2x128, 2 seeds | R2 | mean +0.0014, d3 −0.0006; NF −0.0011 / +0.0010 | SD |
| 124 | Routed hybrid (fine class → 3x352) | 11-09 | — | LB (indirect) | the 3x352 fine gain did not transfer | PD |
| 125 | Chain carry | 11-08 | — | PX | +0.0004; also against the rules | SD |
| 126 | Position dip | 11-08 | — | PX | five sequences | PD |
| 127 | Test-time error correction / hindsight | 10-27, 10-28, 11-06 | — | PX | true-label ceiling +0.004; realistic <= 0 | SD (no labels arrive at test time) |
| 128 | Delayed-label TTA with teacher reconstructors | 11-06 | — | PX | −0.001 | SD |
| 129 | Cross-class calibration | 11-10 | all valid | PX | in-sample +0.0004 | SD |
| 130 | Train recency weighting (clock columns) | 11-10 | — | PX | per-feature AUC 0.37–0.61 | SD |
| 131 | Shift-robust inputs | 11-05 | — | ARG | tercile analysis only | PD (not run) |
| 132 | Team merge | 10-29 | — | user | ruled out | closed |

### 4.7 Tally

| Evidence type | Count | Share |
|---|---:|---:|
| LB-tested | 15 | 11 % |
| Trained, >= 2 seeds or robust statistics | 22 | 17 % |
| Trained, single seed, total H | 33 | 25 % |
| Trained, single seed, non-fine H | 10 | 8 % |
| CPU proxy / frozen predictions | 44 | 33 % |
| Argument only / never run | 8 | 6 % |

- 43 kills (33 %) rest on one seed and a 256-sequence hold-out. After re-scoring, **none** of them shows a gain.
- 2 were false kills (17, 18), both capacity, both already corrected by the leaderboard.
- Verdicts: about 62 solidly dead, about 58 probably dead, 8 under-tested (7 seed soups, 50, 57, 83, 84, 91, plus the two
  open questions in section 5 that were never on the list).

---

## 5. Top under-tested levers, each with the cheapest decisive test

Expected gains are my INFERENCE unless a number is cited. All tests need the user's approval where they train.

### U1. Measure LB seed noise; fine-tune seed twins and a seed soup
- **Why under-tested**: only fine-tune *epoch* soups were tried (row 7). No same-recipe / different-seed model was ever
  uploaded (2.5). The fine-tune step is the noisiest stage: seed 43 vs 42 moves non-fine H by −0.0011 / +0.0004.
- **Mechanism**: all fine-tunes of one pretrain move along one shared direction (M 10-30: correlation 0.70–0.83), so
  averaging the weights of K seeds should cancel the idiosyncratic part at zero inference cost.
- **Test**: 4 fine-tunes of `runs/DBT_L3H320_s42_20261108_004503/checkpoints/epoch007.pt` with `--seed 43..46 --stop-after 2`
  (about 15 min each on the 4060, about 4 min on a pod); extend `next/soup_eval.py` to average across runs; package int4.
  Upload one single-seed twin and the soup.
- **Decides**: twin vs 0.66505 gives the LB seed sd, which calibrates every sub-0.001 "LB fact". Soup > both singles by
  >= 0.0005 = keep.
- **Expected**: +0.0003 to +0.0008 public. Cost: about 1 h laptop, 2 uploads.

### U2. Scan the fine-tune amount on the leaderboard (zero training)
- **Why under-tested**: fine-tune length was always chosen on H, and H is provably biased for exactly this choice (2.2).
  The 3x320 has LB points only at 0 epochs (0.66195) and 2 epochs (0.66505).
- **Test**: package the existing checkpoints `runs/ftCTRL6_L3H320_H_20261110_024646/checkpoints/epoch001.pt` and
  `epoch003.pt` (laptop twin of the LB-best; e2 differs from the pod run by −0.0003 non-fine) with
  `engine3/make_e3_zip.py --q4=WX,RH`. Two uploads.
- **Decides**: the direction of the optimum for the second-largest transferable lever (+0.0031).
  If e3 >= e2: more valid adaptation helps → revisit lr 5e-5 and row 60–61. If e1 >= e2: less.
- **Expected**: 0 to +0.0007. Cost: no GPU, 2 uploads.

### U3. Chain-grouped 5-fold fine-tune (never run) → yardstick plus an all-valid fold soup
- **Why under-tested**: `next/run_kfold.py`, `next/gate.py` and `next/folds/folds_K5_chain2026.json` have existed since
  10-26 and were never run (row 91). All-valid fine-tunes lost twice on the LB at about −0.001 (rows 60–61), but both were
  single runs with a blind epoch pick.
- **Test**: 5 fold fine-tunes of the LB-best pretrain at the proven recipe (e2). Output 1: a cross-fitted score on all
  1,873 sequences for fine-tune-stage changes (M's own estimate: SE 0.0003–0.0004, against about 0.0015 on H).
  Output 2: the weight soup of the 5 fold models, which has seen every valid sequence while each member stops at e2.
- **Expected**: soup 0 to +0.001. Cost: about 75–110 min laptop or about 25 min pod, 1 upload.

### U4. Replay fine-tune (train + valid batches mixed)
- **Why under-tested**: killed on 10-30 by a prediction-interpolation proxy (row 83), never trained. `ft_valid.py` has no
  replay option (FACT: grep finds none). jy447's public log books "soups / replay / inference" at +0.004 (M 11-10).
- **Mechanism**: the fine-tune over-fits R after e2 (non-fine 0.6057 → 0.5961 by e4). Train batches with the pretrain's
  soft-label loss regularise it.
- **Test**: one run, each step = 1 R batch (hard, scored-row weights) + 1 train batch (soft labels), 3–4 epochs, against
  `ftCTRL6_L3H320_H`. Judge on U3's folds or one upload; H alone cannot decide (2.2).
- **Expected**: 0 to +0.0015. Cost: about 30 lines of code, about 45 min laptop.

### U5. Short-horizon look-ahead teachers (K10) for the student
- **Why under-tested**: the K5 / K10 / CUR students were stopped mid-pretrain (row 50). "25–50 rows is best" rests on
  K = 25 / 50 / 100 only. Teacher checkpoints exist (`runs/pod_teach_20261104/T_K10_s44_20261104_003849`).
- **Test**: write K10 labels, one 3x320 lane beside the next pod round, judge on all-valid non-fine (SE about 0.0004).
- **Expected**: <= +0.0005 (the w_la curve is flat). Low priority.

### U6. minGRU on the all-valid yardstick (information only)
- **Why**: the only non-GRU backbone that is not negative on non-fine H (+0.0014 pretrain, all four classes up).
  It was never scored on all valid. Checkpoint: `runs/pod_arch_20261028/MGU256L4_20261028_222146/checkpoints/epoch007.pt`.
- **Test**: `eval_all_valid.py --ckpt MGU=<path>` (GPU inference, a few minutes).
- **Decides**: only a result >= 0.6040 non-fine (3x256 GRU: 0.6026) would justify a C-engine port. I expect about 0.6027.

### Not on the dead list, but its interpretation is too strong
- **"Nothing wider than 3x320 fits the budget"** was concluded from plain, resscale and low-rank-gate 3x384 (rows 26–29).
  All three removed or factorised the highway gate. None tested structured sparsity of the recurrent matrices, the
  usual way to trade compute for width in 1-CPU recurrent inference. It needs a new kernel and a pruning schedule, so
  it is risky with 5 days left. I flag it as untested, not as a recommendation.
- **3x384 highway with int4 (already planned)**: the 3x352 result lowers its prior. All-valid non-fine 0.6039 vs 0.6043
  for the 3x320 (−0.0004 [−0.0011, +0.0003]) and LB −0.0005. Expect −0.0003 to +0.0007, not +0.0007 to +0.001.

### Do not reopen
All of section 4 marked SD, in particular: spread / decoding / jump-direction probes (15+ independent negatives),
output shaping, class routing, truth in labels, TD labels, cheap-gate widths, two-speed, long or all-valid fine-tunes.

---

## 6. Files

| File | Content |
|---|---|
| `.../p1/kill_audit.md` | this report |
| `.../p1/kill_audit_rescore.txt` | every comparison: total, non-fine with CI, drop-best-3, share helped, unchained, per class |
| `.../p1/kill_audit_rescore_extra.txt` | extra pairs, per-epoch curves, pretrain absolutes, CI half-widths |
| `.../p1/kill_audit_lbnoise.txt` | LB vs local yardsticks, residual sd |
| `.../p1/kill_audit_all_files.csv` | 817 prediction files with total / non-fine / unchained / per-class H |
| `.../p1/h_moments.npz` | per-sequence moments for all 845 files (re-usable: any subset score in milliseconds) |
| `.../p1/scan_moments.py`, `ka_lib.py`, `ka_analyze.py` | code |

`...` = `C:/Users/janag/AppData/Local/Temp/claude/8b04305891a6bd71/d9b1baef-52cd-41b2-997d-d13ac64289ce/scratchpad`
