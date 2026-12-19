# Top-10 review — verdict and plan (written 2026-11-11 01:30 UTC)

Scope: eight area reviews (`reviews/`), a four-lens red team on the draft plan (`redteam/`; one lens finished, three were cut off by
the usage limit and are used as partial reports), and the lead's own CPU probes (`probes/`). Nothing was trained or uploaded.

## 1. Verdict

- Public board 2026-11-10 14:39 UTC: we are rank 105 of 1,392 at 0.66505. #10 = 0.67342 (+0.0084), #20 = 0.67019, #50 = 0.66804.
  35 of the 105 entries above us set their best on Nov 10; the #10 cut-off rises about 0.0006 per day. Prizes: top 8 PRIVATE.
- No lever of that size exists in anything tested, shelved or newly probed. The largest gains ever measured here on the leaderboard
  are +0.0031 (valid fine-tune), +0.0026 (2x128 -> 2x256) and +0.0022 (distillation).
- Monte-Carlo over every remaining item (`redteam/ss/mc*.out`): median public result 0.6661 (5-95 %: 0.6653-0.6671);
  P(>= 0.667) about 7 %, P(>= 0.668) about 1 %, P(>= 0.6734) about 0. Expected rank at the close about 85-105.
- A "new public best" will appear in about 9 of 10 runs from noise alone once 9-13 near-equal zips are uploaded (median +0.0003).
  A gain under +0.0005 is not evidence of a better model.

## 2. What this review closed (do not reopen)

| Pot / idea | Size if it worked | Result |
|---|---|---|
| True spread (t0+t1) | +0.032 on H (coarse +0.065) | Unreadable on scored rows. Three stateful tests: transition table with the TRUE previous spread is deterministic on 99.0 % of holds but 88.2 % of scored rows; the event rows cannot resolve the rest (accuracy = base rate, scored-weighted AUC 0.45-0.65); a free-running tracker scores AUC 0.56-0.59 on scored rows (0.82-0.88 unscored); volume-ladder shift matching finds nothing. |
| Ensembles / second member | — | 50/50 blends of the LB-best with minGRU / Transformer / hybrid / SSM: non-fine -0.0002..-0.0018; 4-GRU mean +0.0009 [-0.0007, +0.0026]. Prediction correlation 0.992-0.997 across all architectures. |
| H-tuned soups and blends | — | Tuning blend weights on half of H gains +0.003 there and LOSES -0.0015 non-fine on the other half (P>0 0.24-0.30, `probes/soup_xfit.out`). |
| Metric mismatch | — | Local metric equals `utils.py` to 1e-16. |
| Recalibration (per class, per target) | — | Cross-fitted on all valid: <= 0. |
| Mask reconstruction, order-flow sign features | — | No rule; stackers negative. |
| Dead list (132 levers) | — | 845 saved prediction files re-scored on non-fine H: nothing revives. |

## 3. What is still worth doing, in order of value per upload

| # | Item | Expected public gain | Cost | Notes |
|---|---|---|---|---|
| 0 | Confirm the final-selection rule | — | 10 min (user) | `docs/rules.md` l.24 and the site code say: choose up to 3, best final score counts. The selection page currently shows "closed". |
| 1 | Upload `fast_engine/solc_BT_L3H320_ft2_e3q4wr_vp.zip` | 0 (must score exactly 0.66499) | 1 slot | Bit-identical predictions to the 34m47s zip; expected run time 24-27 min. Port `fast_engine/gru_engine_vecprelude.c` into `next/engine3/gru_engine.c` afterwards so every later zip gets it. |
| 2 | Pod: 3x384 (and 3x352) at the exact recipe, int4 | +0.0003 (-0.0008..+0.0015), P(beats 0.66505) 0.62 | ~2 h, ~$2 | Best single slot. Upload fine-tune epoch 2 of every lane that is "not broken" (all-valid non-fine >= 0.6035); the old gate ">= 0.6053" would have rejected 2 of the 3 real capacity winners. |
| 3 | Four fine-tune seed twins of the LB-best pretrain + their weight soup (`tools/soup_runs.py`) | soup +0.0002 (+0.0001..+0.0004) | ~45 min laptop | First measurement of leaderboard seed noise. Under auto-pick, P(a fast-build twin beats 0.66505) = 0.80, which replaces the 42-46 min int8 final entry by a ~25 min one. Do not use `soup_eval.py --save` for this: it keeps the first run's EMA weights and the packer then ships epoch 1 silently. |
| 4 | Soft-label fine-tune (0.2 y + 0.8 teacher) on the 3x320, upload epoch 2 | +0.0002 (-0.0003..+0.0008) | 26 min laptop | `ft_distill.py` has no `--stop-after`; the valid label files exist. |
| 5 | Chain-grouped 5-fold fine-tunes -> fold soup (then a 9-member soup with item 3) | +0.0002 (-0.0003..+0.0007) | ~65 min laptop | `run_kfold.py` needs `-- --lr 1e-4` and `--no-gate` (its default lr is 2e-4). |
| 6 | Upload epochs 1 and 3 of the laptop twin (`ftCTRL6_L3H320_H`) | 80 % both lower; 20 % a redirect | 2 slots, no training | A difference under 0.0003 counts as flat. Under auto-pick upload epoch 1 only. |
| 7 | Optional pod lanes on 3x320: batch 32 x 4 epochs; weight decay 0.05; dropout 0.2 in both stages | each 0 +- 0.001 | ~45 min each | `pod_regA.sh` fine-tune call lacks `--dropout`; one weight-decay group only. |

Dropped: replay fine-tune (duplicates a public null), all-valid gate for pretrain lanes, the 5-fold run as a yardstick (its
minimum detectable effect, 0.0009-0.0025, exceeds every item it would judge).

## 4. Final selection

- Manual best-of-3 (what the rules say): (1) the public best in a fast build; (2) the seed/fold soup; (3) a hedge. Candidates for the
  hedge: the mask-hedge soup of the u = 0.1 and u = 1.0 fine-tunes (scored rows -0.0004, unscored +0.0014, all rows +0.0011 on H,
  `redteam/fr/soup_score.out`) or the pretrain-only 3x320 in the fast build (0.66195 public; covers "valid adaptation does not
  transfer to the Final Dataset").
- Auto-pick: the final entry today is the int8 zip (42-46 min). Get a fast build above 0.66505 (item 3), then stop uploading
  equal-quality variants. Keep every final candidate at or below about 35 platform minutes; an int4 zip on a host without VNNI
  silently falls back to the int8 kernel.

## 5. Files

- `reviews/`: recipe_audit, lb_ledger, research_archive, kill_audit (+ `h_moments.npz`: per-sequence moments of 845 prediction files),
  early_era, plots_visual, engine_budget, web_intel, lead_notes, the leaderboard snapshot.
- `redteam/`: stats_skeptic (complete), execution / final_round / missed_lever (partial), with their scripts and outputs.
- `probes/`: blend_h, oracles, soup_xfit, and the spread scripts (look, look2, track, amb).
- `fast_engine/`: the vectorised-prelude engine source, its test outputs, the bit-identity script and the rebuilt zip (md5 d7f63a0a...).
- `tools/soup_runs.py`: weight soup across runs that saves a checkpoint the packer reads correctly.
