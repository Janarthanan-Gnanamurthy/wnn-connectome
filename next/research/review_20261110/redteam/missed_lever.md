# missed_lever - red-team report (IN PROGRESS, 2026-11-10 ~20:15 local)

Status: reading done (draft plan, lead notes, eight reviews, METRIC.md, utils.py, jy447 notes copy, M greps).
Tests done so far are in `p2/ml/*.out` (scripts beside them). A spread-tracker test is running next. This file is rewritten at the end.

## Results so far (all FACT, computed on H = 256 valid sequences with the LB-best predictions unless stated)

1. Metric check (`ml/h_checks.out`): local pooled formula == utils.weighted_pearson == utils.GlobalAccumulator to 1.1e-16
   (0.68033787, t0 0.66157, t1 0.69911). Targets beyond +-2: 7.3 % of fine rows, 1.0 % of coarse rows. |pred| >= 2 on 0.03 % of rows.
   Scaling predictions x0.5 / x1.5 / x2: 0.0000 / -0.0017 / -0.0102. Power transforms: all negative. NO metric mismatch.
   The training loss clips targets (|clip y| weights, clipped soft labels) - recipe_audit 1.5 / 1.7.
2. Cross-fitted recalibration to the scored-row tilted mean (`ml/xcal.out`, all 1,873 valid, pretrain model): every variant <= 0
   (per class x target monotone 60 bins: -0.0002 [-0.0005,+0.0001]; affine +0.0001 [-0.0002,+0.0003]). In-sample +0.001..+0.004 is fit.
3. Class mix (`ml/mix.out`): valid 21.2/18.5/23.0/37.2 %, train 12.3/11.9/32.9/43.0 %. Pretrain per-class moments re-pooled at
   jy447's LB-matched mix 15/14/30/41 give 0.6620; the pretrain-only upload scored 0.66195. Metric-weight share at that mix:
   fine 0.209, u241 0.125, u469 0.113, coarse 0.552.
4. Exchange rates (`ml/h_checks.out` item 6): +0.01 class WP is worth +0.0030 pooled (fine), +0.0016 (u241), +0.0007 (u469), +0.0028 (coarse) at the H mix.
5. Scoring mask (`ml/mask1.out`, `ml/pairs.out`): no deterministic rule found. Coarse: P(scored) = 0.009 for the inside state (-1,-1),
   0.12-0.14 for at-touch states, 0.21-0.25 for move states. Scored runs have mean length 3-4 rows; 32-47 % end at a target change.
6. Order-flow sign features as a residual stacker on coarse (`ml/ofi*.out`): negative or n.s.

## Hypotheses (to be completed)
- H1 metric mismatch: RULED OUT.
- H2 calibration / per-class scale in the pooled metric: RULED OUT (cross-fit).
- H3 mask reconstruction on train: not a rule (also jy447: AUC 0.88-0.94).
- H4 spread tracker (free-running HMM over the quote-move codes): TEST RUNNING.
