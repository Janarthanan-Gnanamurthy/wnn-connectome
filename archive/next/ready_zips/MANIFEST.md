# Ready-to-upload probe zips (NOT uploaded)

Built by `engine/build_out.sh` → `engine/src/make_solution.py`. Every zip has the same layout:

| File | Purpose |
|---|---|
| `solution.py` | `PredictionModel`. Compiles the C engine at start-up and self-tests it, falling back to ONNX Runtime if that fails. |
| `gru_engine.c` | The C engine (C99 with GCC vector extensions). |
| `weights.npz` | Per-member weights. Matrices are stored as fp16 in the fp16 builds. |
| `model_fallback.onnx` | ONNX Runtime fallback graph, member 0 only. |
| `BUILD_INFO.txt` | Member sources, build options and md5 of each file. |

Each zip was validated locally: extracted into an empty directory, then `utils.ScorerStepByStep` (the official scorer class) run in a fresh process on 2 held-out sequences (H groups 39 and 51), twice:
- predictions identical between the two processes;
- `None` on warm-up rows; float32, shape (2,) and finite on all 39,802 required rows;
- the C engine was selected.

Logs: `engine/logs/validate_*.json`.

**Calibration hypotheses for platform minutes.** *r* is per-row time relative to the vanilla baseline, measured locally (pinned P-core, interleaved, pooled over 12 repetitions; `engine/logs/timing_pooled.md`).
- **A (through zero):** 27 min × *r*.
- **B (intercept fit):** 22.9 min + 16.0 min × *r*.
- Platform noise on identical code is about ±7% (55m32s vs 59m36s).

**Order:** submit probe1 first. Submit probe2 and ens only after probe1 shows that the C engine ran on the platform.

---

## a) probe1_c_epoch5_fp32.zip — 2,371,083 bytes, md5 `4df09140c130ca1b3d46fc29da025888`

**Contents:** the C engine with the epoch-5 weights (`resgru_auxiliary_epoch5.pt`, α [1.15, 1.05], β [0.13, −0.01]), fp32, K=1. `ENGINE_SIGNATURE=True`.

**What it tests:**
1. Whether the Linux gcc build and the C path work on the platform.
2. The platform's fixed overhead, which decides between calibration A and B.
3. Whether epoch5 is the model behind the 0.65662 leaderboard score.

**How the signature works:** it changes predictions only if the ORT fallback ran. The fallback then returns 0 on rows where step % 64 == 0. The score therefore shows which engine ran, even if the durations of the two paths overlap.

| Outcome | Score | Duration A / B |
|---|---|---|
| C engine ran (expected) | **0.65662** (H WP 0.671971, same as the ORT code to 1e-6; max \|Δpred\| ≤ 8e-6) | **8.3 / 27.8 min** |
| Fallback ran | **≈ 0.6507**: the signature costs −0.00591 on H, SE 0.00017, so 0.65662 − 0.0059 | 36.4 / 44.5 min |
| Score is neither of the two | epoch5 is not the 0.65662 model | — |
| Submission error or timeout | Unexpected. The C engine is exercised in a child process first, so a SIGILL or segfault cannot kill the scorer. Report the log. | — |

**Reading the duration T1 when the score is 0.65662:**
- Fit a line through (*r* = 0.307, T1) and the leaderboard ORT code (*r* = 2.058, about 58.7 min, the mean of the 6 scored aux runs).
- Predicted platform minutes for other configurations, as a function of T1:

| T1 (min) | Slope (min/unit) | Fixed overhead (min) | fp16 K=2 | fp16 K=3 | fp16 K=4 | fp16 H=256 | fp32 K=2 | ORT fallback |
|---|---|---|---|---|---|---|---|---|
| 8 | 29.0 | −0.9 | 16.6 | 25.5 | 39.7 | 33.3 | 33.4 | 38.1 |
| 12 | 26.7 | 3.8 | 19.9 | 28.1 | 41.2 | 35.3 | 35.4 | 39.7 |
| 16 | 24.4 | 8.5 | 23.2 | 30.7 | 42.7 | 37.3 | 37.4 | 41.4 |
| 20 | 22.1 | 13.2 | 26.5 | 33.3 | 44.2 | 39.3 | 39.4 | 43.0 |
| 24 | 19.8 | 17.9 | 29.9 | 35.9 | 45.7 | 41.3 | 41.4 | 44.6 |
| 28 | 17.5 | 22.6 | 33.2 | 38.6 | 47.2 | 43.3 | 43.4 | 46.2 |
| 32 | 15.3 | 27.3 | 36.5 | 41.2 | 48.7 | 45.3 | 45.4 | 47.9 |

**Takeaways:**
- Three fp16 GRU-128 members stay at or under about 41 min for any T1 up to 32.
- A fourth member fits a 40-min budget only if T1 ≤ about 9 min.
- Do not use fp32 for K ≥ 2: the weights spill out of the L2 cache.

## b) probe2_c_epoch5_fp16_k3timing.zip — 1,366,683 bytes, md5 `c1ad2f3255b48f2e01cb550b935d6df3`

**Contents:** epoch5 with fp16 weights as member 0, plus 2 zero-weight copies (`TIMING_PROBE_COPIES=2`). The engine runs 3 members but returns member 0's prediction. `ENGINE_SIGNATURE=True`.

**What it tests:** the platform cost of a 3-member fp16 ensemble. It also confirms the fp16 F16C build on the platform.

**Submit only after probe1 shows the C engine ran.** Otherwise a fallback run, at about 36–45 min, would look like a K=3 run.

| Outcome | Score | Duration A / B |
|---|---|---|
| C engine ran | **0.65662 ± 0.00001** (fp16 on H: +0.0000004, SE 0.000001) | **24.6 / 37.5 min**; after probe1, read the fp16 K=3 column above |
| Fallback ran | ≈ 0.6507 (signature) | 36.4 / 44.5 min |

**Reading the two durations together:**
- With T1 (probe1) and T2 (probe2), both from the C engine, a calibration that uses only the C engine follows: slope = (T2 − T1) / 0.603 and fixed overhead = T1 − slope × 0.307.
- Projected time for any configuration = overhead + slope × *r*. The *r* values are in the timing table of the engine report.

## c) ens_epoch5_ckbest.zip — 1,961,750 bytes, md5 `9c4a7074859333e9420380a2df67ddd5` — OPTIONAL, LOW VALUE

**Contents:** a real 2-member average: 0.5 × epoch5 (with its calibration) + 0.5 × the `checkpoint_best.pt` EMA shadow (α = 1, β = 0). fp16, K=2, no signature. The fallback is epoch5 alone.

**What it tests:** mainly the pipeline for a real ensemble with C-side weighted averaging.

**Measured on H (256 held-out sequences; paired bootstrap over sequences, B = 2000):**

| Model | H WP | vs epoch5 | vs ckbest |
|---|---|---|---|
| epoch5 alone | 0.671971 | — | — |
| ckbest alone | 0.674026 | +0.00205 (SE 0.0017, not significant) | — |
| This ensemble | 0.674315 | **+0.00234** (SE 0.0008, 95% CI [+0.0008, +0.0039]) | **+0.00029** (SE 0.0009, not significant) |

**Expected leaderboard score (hypothesis): about 0.6563–0.6575.**
- Most of the H gain over epoch5 is ckbest's own H advantage.
- That advantage did not carry over to the leaderboard: ckbest scored 0.65605 against epoch5's 0.65662.

| Outcome | Duration A / B |
|---|---|
| C engine ran | 16.3 / 32.6 min |
| Fallback ran | 36.4 / 44.5 min; the score equals epoch5 alone (≈ 0.65662) |

The score does not tell the two outcomes apart. Submit only after probe1.

---

## solc_ftT0_lr1e4_fp32.zip — 2026-10-26, md5 `0dd676f3932b3bff8dc4c3a1f0d8e9ea` — SCORED LB 0.65765 (17m46s), new best

**Model:** a train-only base (`runs/T0_trainonly_s42_20261026_193451`, H128, 10,607 train sequences, 5 epochs, batch 32, seed 42), then a scored-row fine-tune on R, the 1,617 valid sequences outside H (`runs/ftT0_H_lr1e4_20261026_201405`).
- Fine-tune recipe: scored rows weight 1, unscored rows 0.1, lr 1e-4, 6 epochs, batch 32. The EMA weights from epoch 6 are packaged.
- Packaging: single model, fp32, legacy C engine.
  - `gru_engine.c` and `solution.py` are identical to `solc_epoch5_SCORED_0.65662.zip`, apart from LF line endings.
  - So the only change from the platform-verified zip is the weights.

**Score on H:** 0.67357, against 0.67195 for epoch5. The difference is +0.0016, with a 95% CI of [−0.0031, +0.0060], so it is not significant on H. For calibration, ckbest was +0.0021 on H and scored −0.0006 on the LB.

**Validation:** extracted into an empty directory and run through the official `ScorerStepByStep` on H groups 39 and 51.
- The C engine was selected.
- Warm-up rows returned None, and every required row was finite.
- The predictions match torch to 5.9e-6.
- Speed was 31.9 µs/row including the scorer, the same as epoch5. Expected platform time is about 17 min.

**What its LB score tells us:** whether the train-only + scored-row fine-tune recipe beats joint training. A gain of +0.001 or more means it does, and the next step is a final fine-tune on all 1,873 valid sequences.

---

## solc_D1distill_ftH_fp32.zip — 2026-10-27, md5 `4e9664aa0c120646ef2d9607a135542a` — SCORED LB 0.65980 (16m47s), new best

**Model:** the student of the label pipeline, then the same scored-row fine-tune as `solc_ftT0_lr1e4_fp32.zip` (LB 0.65765).
- **Distilled pretraining:** `runs/D1_s42_LAe2e_20261027_011125`. Train set only, 5 epochs, batch 32, seed 42. Target = 0.5 × the mean of 4 train-only causal teachers + 0.5 × a train-only look-ahead teacher (`runs/LAe2e_s44_*`, reads rows t+1..t+25). No hard labels.
- **Fine-tune:** `runs/ftD1_H_hard_20261027_015623`. ft_valid on R, hard labels, lr 1e-4, 6 epochs, u 0.1. The EMA weights from epoch 6 are packaged.
- **Packaging:** fp32 legacy C engine. `solution.py` and `gru_engine.c` are identical to the verified 0.65662 zip.

**Score on H:** 0.67671 against 0.67357 for the LB-0.65765 model, a gain of +0.00314 with 95% CI [+0.0004, +0.0057].
- The same student fine-tuned with cross-fitted look-ahead soft labels also scores 0.67673. The gain comes from the distilled pretraining.

**Validation:** official `ScorerStepByStep` on H groups 39 and 51.
- The C engine was selected; warm-up rows returned None and every required row was finite.
- Predictions match torch within 8.3e-6.
- Speed was 33.5 µs/row, about the same as before: expect about 18 min on the platform.

**Expected LB:** about 0.6595–0.660. The last H→LB ratio was about 0.65 (+0.0016 on H became +0.0010 on the LB).

---

## probe_engine2_D1distill_fp16.zip — 2026-10-27, md5 `ccc2ccdea6a85f4d61a84cd29075173a` (NOT uploaded) — ENGINE PROBE

**Purpose:** the first platform run of engine2, the generalised C engine. It is required for wide (2×256), plain-block and mixed members. Same weights as `solc_D1distill_ftH_fp32.zip` (LB 0.65980), packaged by engine2 with fp16 matrices, with an ORT fallback holding member 0.

**Local validation:**
- The official scorer on H groups 39 and 51 selected the C engine.
- Two-sequence WP was 0.3623731, against 0.3623800 for the fp32 legacy zip.
- Predictions are within 3.9e-4 of torch, as expected with fp16 weights.

**How to read the result:**
- **About 0.6598 (±0.0001) in about 15–20 min:** engine2 works on the platform, and wide or mixed models can ship.
- **About 0.6598 but taking about 55 min or more, or a timeout:** the C build failed and the ORT fallback ran. Do not ship wide models until that is fixed.
- **Any other score:** packaging bug; investigate.

---

## solc_W256distill_ft3_fp16.zip — 2026-10-27, md5 `03dfd7c3ba63f5863ff796ac4ac0bf2b` — SCORED LB 0.66235 (27m12s), new best

**Model:** a wide distilled student trained on the Lium pod.
- **Pretraining:** `runs/D256_s42_20261027_032829`. 2×256 highway GRU, 1.19M params incl. training heads. Train set only, batch 64, lr 6e-4, 7 epochs, labels 0.5 × causal mean + 0.5 × LA25.
- **Fine-tune:** `runs/ftD256_H_20261027_040359`, scored-row hard-label fine-tune on R at lr 1e-4. The EMA checkpoint after fine-tune epoch 3 is packaged.
  - Both wide fine-tunes peaked at epoch 2–3 and then overfit: 0.6798 → 0.6778 at batch 64, 0.6787 → 0.6769 at batch 128.
- **Export:** `runs/W256ft3_20261027_041538`. Legacy engine with FP16_WEIGHTS=True; otherwise `solution.py` and `gru_engine.c` are identical to the verified zips.

**Score on H:** 0.67979, against 0.67671 for the LB-0.65980 model: +0.0031 with 95% CI [+0.0006, +0.0058]. Choosing epoch 3 is slightly optimistic. Expected LB ≈ 0.6615–0.662.

**Validation:**
- Full-sequence parity: legacy C vs ONNX within 2.4e-6 (fp32 build).
- Official scorer on 2 H sequences: the C engine was selected, and the zip is within 2.65e-4 of torch (fp16).

**Timing:** 82 µs/row locally, against 31–35 µs/row for the LB-0.65980 zip, so 2.5×. Projected platform time is about 29–42 min.

**Risk:** this is the first platform run of the legacy engine in fp16 mode (needs F16C). If the C build fails, the ORT fallback would time out.

## solc_W256distill_chunk2000_ft6_fp16.zip — 2026-10-27, md5 `7176b5ec1d5aad05edccd77ff48118a6` — NOT YET UPLOADED

**Model:** the same pretrain as LB 0.66235 (`runs/D256_s42_20261027_032829/checkpoints/epoch007.pt`) and the same R fine-tune (lr 1e-4, 6 epochs, hard labels), with one change: `--chunk-len 2000` instead of 1000. The EMA checkpoint after the **last** epoch (6) is packaged.
- Run: `runs/ftD256_H_chunk2000_20261027_163206`, trained by session b1 with the user's OK.
- Export: `runs/exp_solc_W256distill_chunk2000_ft6_fp16_20261027_165038`. Legacy engine, fp16. `gru_engine.c` and `solution.py` are identical to the LB-0.66235 zip.

**Score on H, epochs 1–6:** 0.6764 / 0.6785 / 0.67979 / 0.6801 / 0.68056 / 0.68055.
- Epoch 6 against the LB-0.66235 model: +0.00076, 95% CI [−0.0030, +0.0048], P>0 0.62. Not significant.
- The longer TBPTT chunk does not raise the peak, but it removes the late-epoch decay: chunk 1000 fell to 0.67777 at epoch 6. Taking the last epoch involves no selection on H.
- Follow-up with chunk 5000 (`runs/ftD256_H_chunk5000_20261027_185228`): epochs 1–6 = 0.6769 / 0.6787 / 0.6793 / 0.6794 / 0.6795 / 0.67986.
  - Epoch 6 against chunk 2000 epoch 6: −0.0007, P>0 0.33.
  - A 50/50 blend with chunk 2000: +0.00004 (corr 0.997).
  - The peak is flat across chunk lengths 1000 / 2000 / 5000, so this line is closed and this zip stays as it is.
- Expected LB ≈ 0.6624–0.6630.

**Validation:**
- Full-sequence parity on 2 H groups: torch, ONNX, C and ORT agree to within 1e-5.
- Official scorer on 2 sequences: the C engine was selected, 198 warm-up rows returned None, and every required row was finite. Predictions are within 3.45e-4 of torch (fp16).
- Same size and engine as the LB-0.66235 zip, so the platform time should be about 27 min.

## solc_W256distill_ft3_fp32.zip — md5 `4a6bd4c7bf7bb974ec3b557990889cf9` (NOT uploaded) — same model in fp32

It uses the exact platform-verified engine path, but at 116 µs/row (3.6×) the projected time is about 38–61 min, which risks timing out. Use it only if fp16 fails to compile on the platform.

---

## solc_W256distill_final6e3_fp16.zip — 2026-10-27, md5 `3dd2559774aff81c3214a442df50f5f8` — SCORED LB 0.66156 (30m16s), below 0.66235: fine-tuning on all valid at lr 1e-4 / epoch 3 likely overshoots; use lr 5e-5 + last epoch for --final

**Model:** the same pretrain as LB 0.66235 (`runs/D256_s42_20261027_032829/checkpoints/epoch007.pt`) with the same fine-tune recipe (hard labels, lr 1e-4, 6-epoch schedule, the EMA checkpoint after epoch 3 is packaged), but fine-tuned on **all 1,873 valid sequences** (`ft_valid --final`) instead of the 1,617 outside H.
- Run: `runs/ftD256LA25_final6_20261027_104909`.
- Export: `runs/exp_solc_W256distill_final6e3_fp16_20261027_111204`. Legacy engine, fp16. `gru_engine.c` and `solution.py` are identical to the LB-0.66235 zip.

**What it tests:** only the 16% more fine-tune data. The H score is in-sample here (H is in the fine-tune), so the LB is the only judge. Expected: about +0.0003 to +0.0007 over 0.66235 (jy447: halving the fine-tune data cost 0.0018).

**Validation:**
- Full-sequence parity on 2 H groups: torch, ONNX, legacy C and ORT agree to within 1e-5.
- Official scorer on 2 sequences: the C engine was selected, warm-up rows returned None, and every required row was finite. Predictions are within 2.65e-4 of torch (fp16).
- Speed: 77.6 µs/row, against 75–77 µs/row for the LB-0.66235 zip measured alongside it, so expect about 27 min on the platform.

## Overnight results (for the record)

All on H, after fine-tuning on R:
- W256 with LA50 labels: 0.6784, below 0.6798 for the LB-0.66235 model, so it was not packaged.
- LA100 teacher: H WP 0.851 after 1 epoch. Its student test did not fit the night (pod job).
- Session b1's lattice-head fine-tune LBF1_ft_T0: 0.6723, against 0.6736 for the plain fine-tune from the same T0.

---

## solc_W256_rsemT6_blend_fp16.zip — 2026-10-28, md5 `fb5cc59c272554bfe416fde4c0f0e62c` — SCORED LB **0.66220** (60m21s, at the time limit), −0.00015 vs 0.66235: the +0.0021 H gain did not transfer. Do not use.

**Model:** an equal-weight average of two members (session b1, `next/rsem_package.py`, engine `next/engine_rsem/`, API 6, fp16 matrices).
- Member 0, the direct head: the LB-0.66235 recipe re-run on an RTX 5090 (D256 pretrain, then the R fine-tune at lr 1e-4, EMA epoch 3). Checkpoint `runs/pod_rsem2_20261028/ftCTRL_H_20261028_132551/checkpoints/epoch003.pt`, H 0.68109. It is also the ORT fallback.
- Member 1: the regime-switching model `RSEM_T6` (`next/rsem.py`). Its parts: a 6-regime sticky-HMM filter on the GRU state; a 72-state tick-lattice head distilled from the teacher (Gaussian around the soft label) with the |y|-tilted readout; a learned mix with a direct head. Same D256 pretrain recipe and R fine-tune, EMA epoch 5. Checkpoint `runs/pod_rsem2_20261028/ftRSEM_T6_H_20261028_132929/checkpoints/epoch005.pt`, H 0.68051.

**Score on H (256 seqs):** the blend gets 0.68187.
- Against the LB-0.66235 model (0.67979): +0.0021.
- Against its own member 0: +0.0008, CI [−0.0006, +0.0022], P>0 0.87.
- The two members correlate 0.989. At fixed epochs 5–6 the blend gains +0.0009 to +0.0018 on both seeds, while seed-averaging the control alone gains nothing.
- **Expected LB:** about 0.663–0.664 (+0.001 ± 0.001).

**Validation:**
- At start-up the C engine was selected after the float64 self-test (regime filter and age counter, including marker rows).
- Package vs torch blend: 4.0e-4 max over 6,000 rows, and 3.1e-4 max over 5 full H sequences (fp16 rounding).

**Timing — read before uploading:** 2.1–2.4× the per-row cost of the LB-0.66235 zip. With pinned cores it measured 377 vs 158 µs/row on a P-core and 1,400 vs 672 on an E-core; unpinned timings on this hybrid CPU jump 5–10×. Projected platform time is about 46–51 min of the 60-min limit (the 0.66235 zip took 27m12s). The timeout risk is not negligible.

---

## solc_W256distill_final6_lr5e5_fp16.zip — 2026-10-28, md5 `77fcb01eb5e83417f241bafcaefd419d` — SCORED LB **0.66135** (28m11s), −0.0010 vs 0.66235. Second all-valid fine-tune to lose (lr 1e-4/e3 gave 0.66156). Fine-tuning on all 1,873 sequences does not help on the public LB. Do not use.

**Model:** the LB-0.66235 pretrain (`runs/D256_s42_20261027_032829/checkpoints/epoch007.pt`, md5 7c4d03ed84f2) fine-tuned on all 1,873 valid sequences (`ft_valid.py --final`), hard labels, lr **5e-5**, 6 epochs, batch 32, EMA checkpoint of the **last** epoch. Run `runs/ftD256_final_lr5e5_20261028_164922` (RTX 5090 pod eager-fox-28, 4 min; also on the Lium volume). Export `runs/exp_solc_W256distill_final6_lr5e5_fp16_20261028_165517`. Legacy engine, fp16; `gru_engine.c` is byte-identical to the 0.66235 zip; `solution.py` is identical line for line (same 225 lines) and differs only in line endings.

**Why this recipe:** the earlier all-valid attempt (`solc_W256distill_final6e3_fp16.zip`, lr 1e-4, epoch 3 of 6) scored 0.66156, −0.0008: at lr 1e-4 epoch 3 on 16% more batches overshoots the optimum. On the H fold, lr 5e-5 rises monotonically to epoch 6 (0.6771 → 0.6792) with no overfitting, so with no held-out set to pick an epoch the last epoch is the safe choice. Halving the fine-tune data costs 0.0018 (jy447), so the 16% more data is worth roughly +0.0003 to +0.0007.

**Score on H:** in-sample (H is inside the fine-tune), 0.7047 at epoch 6: meaningless as a score. Only the LB can judge it. **Expected LB:** 0.6622–0.6630.

**Validation:** parity on 2 full H sequences: torch vs ONNX 4e-6; C package (fp16) vs ONNX 3.8e-4; the C engine was selected; WP on the parity groups identical to 4 decimals. Same size and engine as the 0.66235 zip, so about 27 min on the platform.

**Use:** a private-leaderboard candidate. If it scores ≥ 0.66235 it becomes final pick #1; otherwise keep 0.66235.


## solc_H128proto_e13_fp16.zip — 2026-11-05, md5 `6a5a99055155cc700a92d3d107fc2ac9` — NOT uploaded

**Model:** 2x128 (D1 distilled student, `runs/D1_s42_LAe2e_20261027_011125/checkpoints/epoch005.pt`) fine-tuned on R with the **hypersphere level head** (level.ProtoGRU: 72 learnable prototypes on S^15, logits = kappa x cosine, CE of the true tick level, lambda 1.0): 10 epochs lr 1e-4 seed 43 (`runs/ftLVproto10_H_20261105_001343`), then a warm restart from epoch 10 (EMA + AdamW state, 5 epochs, peak lr 3e-5, `runs/ftLVproto10r_H_20261105_003510`); **restart epoch 3 (= epoch 13)** packaged. The head is stripped at export (`checkpoints/epoch003_base.pt`; stripped vs full regression output max diff 0.0).

**Score on H (held out):** 0.6825 (LB-best 2x256: 0.6798; its 5090 re-run 0.6811; the Oct-28 blend 0.6820 scored LB 0.66220). Epoch 13 is the best of 5 restart epochs (picked on H, optimistic); epochs 12-15: 0.6816/0.6825/0.6815/0.6816. vs the 6-epoch no-head control +0.0058 (P 0.95); the no-head 10-epoch control was not run, so head vs schedule is not separated.

**Expected LB:** 0.661-0.664 (H split SE ~0.002; H->LB has ranged from +0.0021 -> +0.0021 to +0.0021 -> -0.0002). Smaller model than LB-best: ~17 min like D1 (0.65980, 16m47s).

**Validation:** export parity torch/ONNX/C package <= 1e-5 (WP 0.70546 on the 2 parity groups); engine and solution.py byte-identical to the LB-0.66235 zip; FP16_WEIGHTS True; zip vs torch EMA max 5.1e-4 on required rows; C engine selected; 198 warm-up None rows; 32.7 us/row incl. scorer locally.

## solc_W256L3_ft2_fp16.zip — 2026-11-07, md5 `0438441e214b05e475e04e771ea75dbe` — SCORED LB **0.66366** (38m47s, 637 MB), +0.0013 vs 0.66235, new best. Depth transfers to the LB; platform time ratio vs LB-best 1.43x (local timing said 1.67x)

**Model:** 3×256 highway GRU, the LB-0.66235 recipe with `--layers 3`.
- Pretrain `runs/D256L3_s42_20261027_200905`, 7 epochs, H 0.67679: the best pretrain we have, +0.0008 over the LB-best pretrain.
- Fine-tune `runs/ftD256L3_H_20261027_220529`: R only, lr 1e-4, hard labels. The **EMA checkpoint after fine-tune epoch 2** is packaged. Epochs 2 and 3 tie at 0.6798, then it overfits: 0.6725 by epoch 6.
- Export `runs/exp_solc_W256L3_ft2_fp16_20261107_180843`. **engine2** (not the legacy engine, which only supports 2 layers), fp16 matrices, with an ORT fallback.

**Score on H, against LB-best (ftD256_H e3):**

| | Change vs LB-best |
|---|---|
| All H (0.67979) | +0.0000 |
| Unchained H | +0.0005 |
| Without the 3 most helped sequences | −0.0011 |
| Sequences helped | 51% |

Same pattern as CH2000, which was +0.0008 on H and scored 0.6595 on the LB. H can't separate these models; this upload is a leaderboard probe of depth. **Expected LB:** 0.660–0.664.

**Validation:**
- **Parity on 2 full H sequences:**
  - torch vs ONNX: 1.6e-6.
  - engine2 fp16 package vs torch: 2.5e-4 and 2.9e-4.
  - WP on the parity groups is identical to 6 decimals.
- **Fresh unzip, official DataPoint contract:**
  - The C engine is selected and every required row is finite; warm-up returns None (enforced).
  - zip vs torch: up to 2.9e-4.
  - WP: 0.610665 vs 0.610659, and 0.728897 vs 0.728903.

**Timing:** quiet CPU, pinned to one P-core, 4,000 rows × 5 interleaved reps.
- LB-best zip: 57.8 µs/row. This zip: 96.5 µs/row, **1.67×**.
- **Projected ~45 min** on the platform (27.2 × 1.67). Allow 43–48 min for the ±5% run spread.
- The blend's local ratio (2.1–2.4×) matched its platform ratio (2.22×, 60m21s).
- The final dataset is the same size as the public one, so the public run time previews the final run time.

**Risk:** this is the first upload of engine2 itself. Its copy, engine_rsem, did run on the platform with the blend. If the C build fails, the ORT fallback would be far too slow, the run would time out, and with auto-pick it would simply never become the final entry.

**Use:** upload once. The platform auto-picks the best public score. If this beats 0.66235 it becomes the final entry (≈45 min, inside the limit); otherwise LB-best stays.

## solc_W256L4_ft2_fp16.zip — 2026-11-07, md5 `e45bf3798169e3364cdfc285351fe816` — SCORED LB **0.66435** (54m11s, 638 MB), +0.0007 vs 0.66366, NEW BEST (auto-picked final). Projected 50.3 min, ran 54.2 (+8%): ~8 min under the ~62-min kill

**Model:** 4×256 highway GRU, the LB-0.66366 recipe with `--layers 4` (pod gentle-fox-ec, 1x RTX 5090, chain `pod_depth.sh`).
- Pretrain `runs/D256L4_s42_20261107_212944`, 7 epochs, H 0.67665 (3×256: 0.67679).
- Fine-tune `runs/ftD256L4_H_20261107_221455`, R only, lr 1e-4; **EMA epoch 2 packaged (pre-registered, not H-picked)**. H by epoch 0.6771/0.6797/0.6800/0.6774/0.6742/0.6694.
- Export `runs/exp_solc_W256L4_ft2_fp16_20261107_222903`, engine2 fp16 (same engine as the 0.66366 zip).

**H vs the 3×256 LB-best:** −0.0001 overall, unchained −0.0012, drop-best-3 −0.0008, helped 45%. H can't rank these (3×256 was +0.0000 on H, +0.0013 on LB).

**Validation:** parity torch/ONNX/engine2 pass; `valzip.py` 16 H seqs: warm-up None, all finite, zip WP 0.553116 vs torch 0.553115, 1 fp16 spike row of 318,416.

**Timing:** 1.30× the 3×256 zip (pinned, 4,000 rows × 5) → **~50 min projected** (48–53 with the run spread); kill ~62 min. Final dataset is the same size as public.

## solc_W256L3e12_ft2_fp16.zip — 2026-11-07, md5 `85d23dc17a6220a8eee2301390025d31` — SCORED LB **0.66194** (37m21s), −0.0017 vs 0.66366: the 12-epoch pretrain HURTS on the LB. Do not use

**Model:** 3×256, the LB-0.66366 recipe with a 12-epoch pretrain instead of 7.
- Pretrain `runs/D256L3e12_s42_20261107_212814`, H 0.67614 (flat at 0.6760–0.6762 from epoch 7 on).
- Fine-tune `runs/ftD256L3e12_H_20261107_222830`, **EMA epoch 2 packaged (pre-registered)**. H by epoch 0.6774/0.6796/0.6766/0.6658/0.6547/0.6468: overfits much faster after e2 than the 7-epoch pretrain did.

**H vs the 3×256 LB-best:** −0.0002 overall, unchained −0.0004, drop-best-3 −0.0013, helped 48%.

**Validation:** parity pass; `valzip.py` 16 seqs PASS (zip 0.568846 vs torch 0.568848, 4 fp16 spike rows). **Timing:** 1.01× the 3×256 → ~39 min.

## solc_W256L4_ft2_e3i8.zip — 2026-11-08, md5 `64e94e85cbb91907aef9dc11b0b63e6a` — SCORED LB 0.66431 (41m42s vs 54m11s fp16): engine3 int8 works on the platform, score unchanged (−0.00004), platform time ×0.77 (local projection ×0.62 was optimistic)

**Model:** identical weights to `solc_W256L4_ft2_fp16.zip` (4×256, LB 0.66435, 54m11s). Converted with `engine3/make_e3_zip.py`: new `gru_engine.c` + `solution.py` (engine3), same `weights.npz` / `model_fallback.onnx`.

**Engine3:** the platform is 1 vCPU (README), so per-row cost is weight-memory traffic. Build ladder **int8 → fp16 → fp32**: the int8 build (AVX2, `-DWI8`) quantises every matrix per output column at load time and runs exact int16×int8 integer dot products (fused VNNI where the CPU has it; bit-identical to the plain AVX2 path). Half the weight bytes per row. If int8 can't build, it falls back to the same fp16 engine as the 0.66435 zip.

**Accuracy on all 256 H seqs** (`engine_eval.py`): int8 WP 0.679689 vs torch 0.679678 (+0.000010); fp16 engine 0.679678. int8 − fp16 by class: fine −0.00004, u.241 −0.00001, u.469 +0.00003, coarse +0.00007; unchained +0.000015. Per-row |int8 − torch| mean 2.0e-3, p99 8.5e-3.

**Validation:** self-test vs dequantised float64 reference 8.6e-4 (tol 2e-2); `valzip.py` 16 seqs through the official DataPoint path: int8 selected automatically, warm-up None, all finite, zip 0.553174 vs torch 0.553115; VNNI vs plain AVX2 builds bit-identical (40k rows).

**Timing:** pinned, 4,000 rows × 5 interleaved: fp16 4×256 123.5 µs/row, **int8 76.3 µs/row (×0.62)**, 2×256 fp16 57.0 → **projected ~33.5 min** (allow 31–38; the 2×256 ran 27.2 min against a local projection of 25.0).

**Use:** upload as an engine probe. Expected public score ≈ 0.66435 (±0.0001 from int8 rounding). It confirms engine3 on the platform and measures its real time; if it edges out the fp16 zip, the final entry runs ~34 min instead of 54.

## Step 1b, 2026-11-08 (pod lunar-wolf-04, 1.3 h, ≈ $0.86, auto-removed): stronger causal labels + 3×320

**What changed:** the pretrain's causal soft labels. Old: mean of four 2×128 teachers (H 0.6712 as a mean). New `labels/trainBig2_causal_mean.npy`: mean of the two LB-proven pretrains, 3×256 e7 (LB 0.66366) and 4×256 e7 (LB 0.66435); H 0.6770. Look-ahead half, 7-epoch recipe and R fine-tune unchanged; fine-tune epoch 2 packaged (pre-registered). Report: `runs/pod_bigt_20261108/REPORT.txt`; validation: `post_*.log`.

### solc_BT_L3H320_ft2_e3i8.zip — md5 `e28f91fa925ef49a68f9fe9430e27abb` — SCORED LB **0.66505** (42m31s, 640 MB), +0.0007 vs 0.66435: NEW BEST (H predicted +0.0007)
- **Model:** 3×320 highway GRU (2.64M params), new labels. Pretrain `runs/DBT_L3H320_s42_*` H 0.67662; fine-tune `runs/ftDBT_L3H320_H_*` by epoch 0.6773 / **0.6803** / 0.6797 / 0.6746 / 0.6680 / 0.6602.
- **H vs LB-best 4×256 (ft e2):** +0.0007 overall, **unchained +0.0012**, drop-best-3 −0.0001, helped 56%; fine −0.0035, u.241 +0.0027, u.469 −0.0000, **coarse +0.0047**.
- **Engine3 int8 only** (the fp16 build would take ~65 min and time out: moved to `fp16_not_for_upload/`). int8 on all 256 H seqs: 0.680362 vs torch 0.680338 (+0.000024). valzip 16 seqs: warm-up None, all finite, max |diff| 0.040, but flagged FAIL on its fp16-tuned WP tolerance (zip +0.000257 vs torch on 16 seqs, int8 rounding noise; the 256-seq check above is authoritative).
- **Timing:** ×0.73 of the fp16 4×256 → **~39–40 min** projected.

### solc_BT_L4H256_ft2_e3i8.zip — md5 `65bcb1eeb46b7515830e516bd9c4ddae` — SCORED LB **0.66439** (40m06s): +0.0001 vs the old-label int8 4x256 (0.66431) -> the new labels alone do ~nothing on the LB; the 3x320 gain came from width
- **Model:** 4×256, new labels (same size as the LB-best, so this isolates the label change). Pretrain H 0.67695 (old twin 0.67665); fine-tune 0.6773 / **0.6801** / 0.6797 / 0.6753 / 0.6691 / 0.6629.
- **H vs its old-label twin (LB 0.66435):** +0.0004 overall, unchained −0.0000, drop-best-3 −0.0003, helped 56%; fine −0.0032, u.241 +0.0019, u.469 +0.0014, **coarse +0.0036**.
- **Engine3 int8:** all 256 H seqs 0.680142 vs torch 0.680111 (+0.000031); valzip PASS (16 seqs −0.000081). **Timing:** ×0.56–0.62 → **~31–34 min**.

## solc_BT_L3H320_pre7_e3i8.zip — 2026-11-08, md5 `a022c66e7c2478cfb8312b2216db2e31` — NOT YET UPLOADED (diagnostic: pretrain only, NO fine-tune)

**Question it answers:** does the R fine-tune help on the LB at this size? Never tested on the LB (plan_20261030 F3a). The fine-tune's local gain sits mostly on time-chained H seqs (unchained only ~+0.0014 at 2x256), and H overstates it by ~0.002–0.003 via chain leakage.
- **Model:** the pretrain of the LB-0.66505 model (`runs/DBT_L3H320_s42_20261108_004503` epoch 7, EMA), i.e. that model minus its fine-tune. H 0.67662 (the fine-tuned e2: 0.68034).
- **Engine3 int8:** all 256 H seqs 0.676633 vs torch 0.676624 (+0.00001); valzip PASS (16 seqs +0.000054); parity pass. fp16 copy in `fp16_not_for_upload/`.
- **Timing:** same architecture as `solc_BT_L3H320_ft2_e3i8.zip` (42m31s).
- **Reading the result:** LB ≥ 0.66505 → the fine-tune adds nothing on the test period (fine-tune choices stop mattering; consider dropping it). LB well below (e.g. ≤ 0.6635) → the fine-tune is real and worth refining.

## TD(λ) round, 2026-11-08 (pod zesty-orbit-db, 1.6 h, ≈ $0.92, auto-removed): look-ahead half of the labels → TD(0.97)

Same recipe as the LB-0.66505 3×320 (trainBig2 causal labels, w_la 0.5, 7-epoch pretrain, R fine-tune, **epoch 2 packaged, engine3 int8**); only the look-ahead half of the pretrain target changed. Report `runs/pod_td_20261108/REPORT.txt`, checks `post_*.log`. All three: valzip warm-up None, all rows finite; fp16 copies in `fp16_not_for_upload/`.

### solc_TD_TD97_L3H320_ft2_e3i8.zip — md5 `865891e7fa383bdcb8017307abfaf8cd` — SCORED LB **0.66453** (46m16s), −0.0005 vs 0.66505: H +0.0009 did not transfer; train fit 0.5077 (worse than 0.5038) -> as the train-fit rule predicted
- **3×320, look-ahead half = TD97** (`labels/trainTD_l97_la.npy`). Pretrain H 0.67740 (best pretrain ever, +0.0008); fine-tune 0.6783 / **0.6813** / 0.6811 / 0.6759 / 0.6700 / 0.6634.
- **H vs the LB-best (ft e2 0.68034):** **+0.0009** (highest e2 H yet), unchained +0.0005, drop-best-3 −0.0011, helped only 38%; fine +0.0038, u.241 −0.0016, u.469 −0.0000, coarse −0.0000. Narrow, fine-tick-carried gain → roughly a coin flip on the LB.
- **int8 on all 256 H seqs:** 0.681223 vs torch 0.681252 (−0.00003). valzip flagged FAIL only on max |diff| 0.082 > 0.05: one fp16 spike row present in the fp16 build too (5 of 318k rows > 0.01; fp16 WP diff +0.000000). Harmless.
- **Timing:** same architecture as the 0.66505 zip, ×1.00 on clean reps → ~42.5 min.

### solc_TD_TDMIX_L3H320_ft2_e3i8.zip — md5 `0f4946cb1d607ba4929cc76ad474dd85` — not recommended
- 3×320, look-ahead = 0.5 LAe2e + 0.5 TD97. ft e2 0.68050 (+0.0002), drop-best-3 −0.0014, helped 42%, coarse −0.0023: a tie. int8 full H 0.680550 vs torch 0.680500. ~43 min.

### solc_TD_W384T_L3W384plain_ft2_e3i8.zip — md5 `2bf7da44411b9ad6b211cc757cdf056a` — do not upload
- **3×384 PLAIN blocks** (no highway gate) + TD97. Pretrain 0.67595 (−0.0007); ft e2 0.67943 (**−0.0009**), unchained −0.0009, drop-best-3 −0.0032, coarse **−0.0060**. The highway gate is worth more than the +64 width. int8 full H 0.679452 vs torch 0.679429. Timing ×1.01 on clean reps (~43–44 min; the ×2.26 in post_timing.log is a laptop slowdown mid-run).

## New-block 3×384 rounds, 2026-11-08 (pods brave-comet-9f ≈ $0.84, golden-comet-b0 ≈ $0.92) — RECORD ONLY, DO NOT UPLOAD
All: the LB-0.66505 recipe (trainBig2 + LAe2e labels, 7-epoch pretrain, R fine-tune, epoch 2 packaged, engine3 int8), only the block / width changed. Reports `runs/pod_blk_20261108/REPORT.txt`, `runs/pod_blk2_20261108/REPORT.txt`, gap analysis `runs/pod_blk_20261108/GAP_ANALYSIS.txt`. Reference 3×320 highway: train fit 0.5038, H pre 0.6766, ft e2 0.68034.

| zip | model | train fit | H pre | H ft e2 | int8 time | verdict |
|---|---|---|---|---|---|---|
| `solc_BLK_RS384_ft2_e3i8.zip` | 3×384 resscale, scale init 0.1 | 0.5085 | 0.6758 | 0.6773 (−0.0030) | ×1.04 | underfit |
| `solc_BLK_LG384_ft2_e3i8.zip` | 3×384 lrgate | 0.5016 | 0.6749 | 0.6787 (−0.0016) | ×1.21–1.25 | overfit (H drops) |
| `solc_BLK_LGD2_ft2_e3i8.zip` | 3×384 lrgate, pretrain dropout 0.2 | 0.5057 | 0.6767 | 0.6795 (−0.0009) | ×1.25 (~53 min) | fits no better |
| `solc_BLK_RSI1_ft2_e3i8.zip` | 3×384 resscale, scale init 1.0 | 0.5058 | 0.6765 | 0.6790 (−0.0014) | ×1.04 (~44 min; LB run 47m37s) | fits no better — **LB 0.66425** (−0.0008) |

int8 on all 256 H seqs matches torch for each (|diff| ≤ 0.00004); valzip FAIL flags are the one-row fp16-spike max-diff criterion. All lose on coarse after the fine-tune (−0.005 to −0.008). Conclusion: at the ~43-min budget the full-gate highway 3×320 remains the best use of compute.

## "Hold & Strike" two-speed GRU round, 2026-11-08/09 (pod gentle-comet-2e, RTX 5090, ≈ 2.3 h, ≈ $1.85, auto-removed) — NEW ARCHITECTURE, UPLOAD CANDIDATES
Event-driven two-speed GRU (`nextlib.TwoSpeedGRU`): a fast highway stack on every row + a wide slow highway stack stepped ONLY on a6 quote-change marker rows (x[110] == −5.19934, 16.8% of rows; every target change happens on one); the head reads [fast | latest slow] every row. Same recipe as the LB-0.66505 3×320 (trainBig2 + LAe2e labels, 7-epoch pretrain, R fine-tune, **epoch 2 packaged**). Engine API 5 (slow lane in `engine3/gru_engine.c`); zips built by `export_twospeed.py` with **`make_e3_zip.py --q8`** (int8-stored weights: the fp16 zips are 32.8 / 23 MB, over the 20 MB limit; the int8 engine is bit-identical). Report `runs/pod_hs_20261109/REPORT.txt`, checks `runs/pod_hs_20261109/post_*.log`. Timing on valid group 209 (16.7% markers ≈ the dataset rate; H[0] has only ~5%).

| zip | md5 | size | train fit | H pre | H ft e2 | int8 full H (vs torch) | time vs LB-best | verdict |
|---|---|---|---|---|---|---|---|---|
| **`solc_HS_HS2_ft2_e3q8.zip`** fast 3×256 + slow 3×384 | `b651bb9b8bfb7be529c566a6ea2fd72d` | 10.4 MB | 0.5020 | 0.6776 | **0.68168 (+0.0013)** | **0.681703** (+0.00002) | ×0.89 (~38 min) | **UPLOAD FIRST** |
| `solc_HS_HS1_ft2_e3q8.zip` fast 2×256 + slow 3×512 | `ca95658b402f27b8b729c8186be251aa` | 14.6 MB | **0.5001** (best fit yet) | **0.6789** (best pretrain ever) | 0.68143 (+0.0011) | 0.681347 (−0.00008, 427 rows > 0.05) | ×0.87 (~37 min) | second |

- Both "fit better, H holds -> LB candidate" by the train-fit rule (3×320: fit 0.5038, H ft e2 0.68034, int8 0.680362).
- Caveats: after the fine-tune the gain is carried by a minority of sequences (helped 42–44%, drop-best-3 −0.0010 HS2 / −0.0018 HS1); fine (marker-scale) +0.005/+0.009, coarse −0.0011 HS2 / −0.0062 HS1. HS1 overfits R fast (ft e3 0.6749, e4 0.6556): its +0.0023 pretrain lead halves in the fine-tune -> a gentler fine-tune is the obvious follow-up.
- HS1 int8 is more quantisation-sensitive (slow-lane inputs [fast out | normalised features] share one int16 scale; the slow state carries the error between markers) -> per-segment activation scales are a candidate engine fix.
- valzip FAIL flags = the fp16-tuned max-diff criterion (spike rows); 16-seq WP diffs −0.00016 (HS1) / −0.00004 (HS2) are within tolerance. Startup ~2.5 s, int8 build selected first, self-test (incl. child process) OK.

**LB results (2026-11-09):** `solc_HS_HS2_ft2_e3q8.zip` = **0.66419** (−0.0009 vs 0.66505; 40m11s). Do NOT upload `solc_HS_HS1_ft2_e3q8.zip` (non-fine H −0.0028) or `solc_BT_L3H320_pre7_e3i8.zip` (non-fine H −0.0046). New yardstick: H over the non-fine classes (u.241 + u.469 + coarse) — its sign has matched the LB on all 6 comparisons; total H was wrong for TD97 and HS2 (both gained only on the fine class).

## 2026-11-09 — 3×352 highway, trained on the lab PC (RTX 5080, pretrain batch 128)

| Zip | Model | Train fit | H pre e7 | H ft e2 (vs 0.66505 model) | Non-fine H | int8 full H | Time vs LB-best | Size |
|---|---|---|---|---|---|---|---|---|
| `solc_LAB_L3H352b128_ft2_e3i8.zip` (md5 9374b4a89754daab3cce12884cbeb823) | 3×352 highway, LB-best recipe except pretrain batch 128 (83 batches/epoch) | 0.50506 | 0.67742 | 0.68217 (+0.0018) | −0.0016 (fine +0.0091, coarse −0.0028) | 0.682179 (== torch +0.000005) | ×1.23 (~52 min, up to ~57 on a slow run) | 13.2 MB |

Engine support for widths % 32 (32-wide tail tile) was added 2026-11-09 (engine3/test_tile32_engine.py). The non-fine rule (7/7 so far) predicts LB below 0.66505: the gain is fine-tick only, the TD97 / HS2 signature. Timing margin to the 60-min limit is ~3 min on the slowest platform run seen (+9%). Run dirs: runs/lab352_20261109/runs/.

## 2026-11-09 23:27 — small C0 control (user: "finetune c0 control and then package that ... uploaded by today")
- `solc_TXC0_h128_ft3_fp16.zip` (md5 184b8265d3a5d9cf94e5672751cde268, 1.37 MB) **upload this one**: 2×128 highway GRU, pretrain TX_C0_h128_s42 (3 epochs, batch 32, train only, label 0.5 causal + 0.5 LAe2e), fine-tune ftTX_C0_H (R, lr 1e-4, 6-epoch cosine stopped at 3) epoch 3. H 0.67557, non-fine 0.59749, coarse 0.4304. engine2 fp16, parity ≤1e-5, valzip 16 H 0.545794 == torch +0.000007, 25 µs/row incl. harness.
- `solc_TXC0_h128_ft2_fp16.zip` (md5 902bb35fa47925565cb35e68997540a1): same, fine-tune epoch 2. H 0.67463, non-fine 0.59638. Backup only.
- Reference: D1 (2×128, 5-epoch pretrain) H 0.6767 → LB 0.65980. Expect ~0.658–0.660.
- LB: `solc_TXC0_h128_ft3_fp16.zip` = **0.66066** (2026-11-09, 12m26s, 616 MB).

## 2026-11-10 — engine3 int8 kernel v2 ("u8x", VNNI u8×s8) — same LB-best model, faster engine
- `solc_BT_L3H320_ft2_e3u8.zip` (md5 `a250edbafc4949b8298017508dc0a670`, 10,990,541 bytes): the 0.66505 model (3×320, ft e2) repackaged with the new `engine3/gru_engine.c` + `solution_template.py`. Weights identical; only the int8 kernel changed.
- What changed: where the compiler targets AVX-VNNI or AVX512-VNNI+VL (`-march=native`), int8 matrices are stored as uint8 (q+128) in row quads `[N/64][K/4][64][4]`, activations are quantised per matvec call to int8 (|xq| ≤ 127) and `vpdpbusd` does 32 MACs per instruction with no sign-extension (the old kernel was bound by one `vpmovsxbw` per 16 MACs). Exact-integer accumulation, deterministic. Other AVX2 targets keep the old int16-activation kernel (layout 0); `eng_i8_layout()` tells the packer which layout to produce. The start-up self-test reference now quantises activations the same way (tolerance 5e-2 for layout 1; real model ~7e-3).
- Accuracy: engine_eval on all 256 H: **0.680358 vs torch 0.680338 (+0.000020)**; per-row noise is larger than the old int8 (mean |d| 8.5e-3, 0.9% of rows > 0.05 — almost all from the 336-wide input projection's single activation scale) but WP-neutral. valzip 16 H: WP +0.000040 (its per-row 0.01 criterion is fp16-tuned and "fails" by design here).
- Tests: engine3/test_blocks.py ALL PASS (10 members incl. 3×352 tails, lrgate, resscale), test_tile32_engine.py ALL PASS, test_twospeed_engine.py ALL PASS.
- Timing: local pinned result in `runs/night_20261110/timing_u8x.txt` (night chain step 1). Platform projection depends on whether the test CPU has VNNI (unknown): if it does, the run time should drop clearly below 42.5 min; if not, the zip behaves exactly like `solc_BT_L3H320_ft2_e3i8.zip`.
- Purpose of an upload: same expected score (0.66505 ± LB noise) and the platform time of the new kernel, which decides how wide the next model can be. One slot.

## 2026-11-10 03:05 — int4 engine path (GRU Wx/Rh at int4, 64-row group scales) — platform-timing calibration candidate
- `solc_BT_L3H320_ft2_e3q4wr.zip` (md5 `69c4cdc629e30e987b5c85565bb92d3b`, 10,990,601 bytes): the 0.66505 model with the six GRU matrices (Wx, Rh of 3 layers = 78% of the weights) stored as int4 by the VNNI int8 build (`make_e3_zip.py --q4=WX,RH`); input projection, highway gates and head stay int8. Other CPUs (no VNNI) fall back to the fp16 build (the int4 path exists only in the layout-1 int8 kernel; `eng_create` refuses int4 configs elsewhere).
  - **LB 2026-11-10 08:46: 0.66499 in 34m47s** (-0.00006 vs the int8 zip: int4 on the GRU matrices is free on the LB; x0.82 of the 42m31s int8 run, x0.78 of the mean of the three int8 runs; local pinned had said x0.58). The platform CPU has VNNI (the int4 path ran). This is a 35-min version of the LB-best.
- Accuracy (full 256 H, engine vs torch): all −0.00025 [CI −0.0008, +0.0004], non-fine −0.00042 [−0.0012, +0.0003], coarse −0.0008, fine/u.241 0. Per-row noise mean 1.5e-2. valzip 16 H: WP −0.0015 on those (harder) sequences — the 256-seq number is the one to use.
- Timing (pinned, with a GPU job running): old int8 95.4 µs/row, VNNI int8 90.3 (×0.95), **int4 Wx/Rh 55.4 (×0.58 → ~25 min platform by ratio, ~28 min by the bytes model)**, all-int4 53.5. The 1.5 MB of int4 weights fit this core's 2 MB L2; whether the platform core does the same is what an upload would tell. Expected LB: 0.66505 − 0.0003 ± noise.
- Why upload: the platform time of this zip calibrates how wide the next model can be (3×384 ≈ 2.4 MB, 3×416 ≈ 2.8 MB with int4 GRU matrices). Tests: engine3/test_blocks.py (all-int4 on every block + tail widths), test_tile32_engine.py, test_twospeed_engine.py ALL PASS.

- 2026-11-10 03:20: both zips above rebuilt with the final engine source (int4 group size exported and checked at start-up); predictions bit-identical to the validated builds on 8 H sequences; md5/size lines updated.

## solc_BT_L3H320_ft2_e3i8_i1x.zip — 2026-11-11, md5 `0d5403bec0a01b00122e84f460b23d9b` — NOT YET UPLOADED (LB-best + i1 correction)

- **What:** the LB-0.66505 zip (`solc_BT_L3H320_ft2_e3i8.zip`, weights/engine untouched) plus an inference-only correction in
  `solution.py`: x = cumulative i1 mid move (scaled by i1's EMA|d mid|, span 1024) since i0's mid last changed;
  d = C (tanh(x / 3sd) − FM), t0 += d, t1 −= d, clip ±2. C = −0.31885 (0.5 × the full-H slope), sd 36.654, FM −0.02263.
  Contrarian: the model over-follows i1 while i0 holds. `SOLUTION_I1=0` disables it. Built by `i1_fit_build.py`;
  probe history in `runs/i1_probe_20261111/` (i1_leadlag.log, i1_linear2.log, fit_build.log).
- **H:** cross-fitted (fit on one half, scored on the other) all +0.0021 [+0.0000, +0.0046], non-fine +0.0018; unchained seqs
  +0.0017, chained +0.0033. Full-H fit (in-sample): zip 0.683178 vs int8 raw 0.680362 (+0.0028), non-fine +0.0020.
  Best of ~12 variants, so expect less: **LB ≈ 0.6660 (0.6650–0.6668)**.
- **Validation (`i1_valzip.py`, all 256 H seqs, DataPoint contract):** engine c native-i8; warm-up None; all rows finite;
  raw output = documented int8 0.680362; correction matches the offline feature to 7e-8. `_i1` costs 0.77 µs/row
  locally → run time ≈ the base zip's 42–46 min (+<1 min).

- 2026-11-11 12:10 LB: solc_BT_L3H320_ft2_e3i8_i1x.zip = **0.66383** (45m32s), -0.0012 vs the base 0.66505. i1 correction did not transfer -> DEAD, not a final pick.

- 2026-11-11 ~14:00 **`solc_ENS2_BT320_HS2_e3q8q4wrg_vp.zip`** (md5 029ee48e...) = 50/50 average of the LB-best 3x320 ft e2 + HS2 two-speed ft e2 (package_ensemble.py engine2 -> make_e3_zip --q8 --q4=WX,RH,GATE -> gru_engine.c swapped for fast_engine/gru_engine_vecprelude.c). 10.1 MB.
  Full H (256 seqs): all 0.68177 vs deployed LB-best int8 0.68036 = +0.00141 [-0.0002,+0.0034] P>0 0.95; non-fine +0.00074 [-0.0012,+0.0028] P>0 0.77; coarse +0.0008. Row-by-row predict() == eng_run bit-exact; warm-up None; finite.
  Timing (time_zips, runs/ens2_hs2_20261111/time_zips.log): 84.3 us/row vs LB-best int8 94.0 -> platform ~42-43 min (linear fit through int8 42.5/44.8, q4wr 34.8, HS2 40.2), slow run ~45-49. The vecprelude engine is UNPROVEN on the platform.
  Same predictions, current engine: `solc_ENS2_BT320_HS2_e3q8q4wrg.zip` (md5 333ecf35...), 115.7 us/row -> ~47-50 min, slow run ~51-55.
  Expected LB ~0.6655-0.6660 (P beats 0.66505 ~0.7); HS2 was picked as the best of ~15 partners on H (selection bias), the less-selected 4-GRU mean gave the same +0.0016 / NF +0.0009.

- 2026-11-11 22:20 **Instrument-swap round (checkpoint 3, 5090 pod gentle-raven-a4, $1.47).** Pretrains on all 1,873 valid (non-fine vs LB-best pretrain 0.6043): S416 (3x416, +50% i1-swapped train seqs, dropout 0.2) 0.6050 = +0.0007 [-0.0002,+0.0015] P>0 0.94 (first pretrain above the LB-best's; gate +0.0010 missed); S320 (3x320 + swap) 0.6036 = -0.0007 (P>0 0.02) -> swap alone does not help at 3x320.
  ft e2 vs deployed LB-best ft e2 (256 H): S416 all +0.0002 / NF +0.0009 (P 0.68) / coarse +0.0004, drop-best-3 -0.0009; S320 NF -0.0014 (dead).
  Pairs (50/50): best+S416 all +0.0008 / NF +0.0014 (P 0.95) / drop-best-3 +0.0005 BUT 132 us/row (fast engine) -> over the user's < 100 us/row rule, not shipped (runs/ens2_s416_20261111/s416ens_*). best+HS2 90 us/row (fast engine) all +0.0015 / NF +0.0007.
  **`solc_ISW_S416_ft2_e3q8q4wrg.zip`** (S416 ft e2 alone, int4 WX/RH/GATE, current platform-proven engine): 98.2 us/row (LB-best int8 99.9 in the same run) -> ~42-45 min. **`solc_ISW_S416_ft2_e3q8q4wrg_vp.zip`**: same model, fast engine, 78.9 us/row.
  S416 int4 zip on full H (engine_eval, current engine): 0.68004 vs torch 0.68050 (int4 cost -0.0005); vs the deployed LB-best int8 zip: all -0.0003, non-fine +0.0003, coarse -0.0008 -> a TIE with the LB-best (expected LB ~0.6645-0.6655). Only useful as a different-model final pick, not as an improvement.

- **2026-11-11 22:35 LB: `solc_ENS2_BT320_HS2_e3q8q4wrg_vp.zip` = 0.66551, NEW BEST** (+0.00046 vs 0.66505; H said +0.0014). **Duration 59m57s** vs ~42 projected, 639 MB.
  Diagnosis (2026-11-12, runs/ens2_hs2_20261111/layout0/time_L0.log): the same zip with `-DI8_FORCE_LAYOUT0` (non-VNNI fallback: int8 layout 0, int4 and the vector prelude silently off) runs 173-181 us/row locally vs 84-88 on the VNNI path -> map 26 + 0.19 x us = ~59.6 min = the observed time. This run almost certainly landed on a platform CPU without VNNI; the 2026-11-10 q4wr run (34m47s) was on a VNNI host -> platform hosts are MIXED.
  Final picks are re-run on the hidden final set (docs/rules.md) -> time every candidate on the layout-0 fallback as well. S416 int4 zip: 92-97 us/row VNNI, 155-158 on layout 0 (~55-56 min, slow run ~60) -> unsafe, do not pick. LB-best int8 zip (engine without layout 1) runs the same kernel on every host: 42.5 / 44.8 / 45.5 min = the safe anchor.

- 2026-11-15 17:33 **`solc_SIAM_SIA320_ft2_e3q4wrg_vpemu.zip`** (md5 b2862999..., 11.2 MB): Siamese-instrument GRU (nextlib.SiameseGRU, 3x320, 1 weight-tied tower block of 160 per instrument, soft labels, LB-best recipe) -> siam_to_dense.py -> LB-best ft e2 -> engine3 int4 (WX,RH,GATE) + vpemu engine. H torch 0.67892 (LB-best 0.68034: -0.0014; non-fine 0.60358 vs 0.60570; coarse 0.43959 vs 0.44350); int4 engine on all 256 H 0.679368 (+0.0004 vs torch). Pinned timing 46.7 us/row vs W384 vpemu 75.2 (real 34m46s) -> ~25-30 min. NOT an improvement on H; only for an LB look. Same day, all below the LB-best after ft: SIC320 (Siamese + lambda-corr 1.0) 0.67884, DC320 (dense + lambda-corr 1.0) 0.67830; truth-only + AWD runs (dense 3x416 10 / 28 ep, Siamese 320 / 448) peaked at pretrain 0.671-0.673.

- 2026-11-15 19:15 **last-day two-member blends** (package_ensemble engine2 fp16 -> make_e3_zip --q8 --q4=WX,RH,GATE -> vpemu engine; runs/pod_awd_20261115/build_blends.{sh,log}); contract check on 16 H seqs OK (warm-up None, no non-finite rows):
  **`solc_ENS2_HS2_M1_e3q8q4wrg_vpemu.zip`** (md5 f76deed0..., 12.8 MB) = HS2 two-speed ft e2 + M1 (metric-exact pretrain, ftDMET_M1_H) ft e2, 50/50. Zip on all 256 H: all 0.68190 / non-fine 0.60650 / coarse 0.44420 (public pair BEST+HS2 torch: 0.68183 / 0.60640 / 0.44423). Pinned timing 56.5 us/row = x1.00 of the public pair zip (56.7) -> same runtime (42 min typical, 55m16s on the slow host seen).
  **`solc_ENS2_BT320_M1_e3q8q4wrg_vpemu.zip`** (md5 c730e7fe..., 7.4 MB) = LB-best 3x320 ft e2 + M1 ft e2, 50/50. Zip on H: 0.68087 / 0.60619 / 0.44391. Timing 65.8 us/row = x1.16 of the pair -> ~49 min typical, ~64 min on a slow host = TIMEOUT RISK; lottery upload only, not a final pick.
  Blend screen (scratchpad blend_last.py): today's Siamese / corr-loss models add nothing to blends; best 3-ways (BEST+HS2+M1 / +W384) non-fine +0.0003..+0.0004 over the pair but too slow.
