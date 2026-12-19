# Plan: teachers for a distribution-matched model (2026-11-03)

The user's goal: predictions that match the target distribution (tick-shaped, like the per-class quantile map)
and score higher. Nothing here has been trained yet; every GPU step needs the user's OK.

## What the probes established (CPU, saved held-out H predictions, 2-fold cross-fit)

Scripts: session scratchpad `distmatch_probes.py`, `plot_qm_ladder.py`; `next/plot_postproc.py`.

1. **For a fixed model, a distribution-matched output can never beat the averaged output.** For any function g
   of the model's information, corr(g, y) <= corr(E[y | info], y). Measured: fitted on the very rows it is scored on,
   the per-class quantile map (QM) still loses 0.064 (0.680 -> 0.616). Shuffled true targets (perfect histogram)
   score 0.061.
2. **The QM penalty shrinks only as the model gains information** (raw -> QM):
   causal-teacher mean 0.671 -> 0.602; epoch5 0.672 -> 0.602; T0 0.674 -> 0.605; D1 0.677 -> 0.610;
   student 0.680 -> 0.615; LA25 0.758 -> 0.706; LA50 0.806 -> 0.764.
   Synthetic predictors (student + w x true target) put the break-even at **raw ~0.83**. A causal model needs
   **raw ~0.74 (+0.056)** before its QM output merely ties today's submission. The public LB leader is ~+0.012 above us.
3. **Teachers already help the QM output more than the raw output:** T0 -> D1 raw +0.0031, QM +0.0049;
   T0 -> D256 student raw +0.0062, QM +0.0098 (about 1.6x). Distillation improves the row ranking, which is all a
   quantile map uses. So "a teacher that helps the QM model" = "a teacher that improves ranking" = the same lever as
   for the raw score.
4. **Selective QM is dead.** Tick values only on the rows a causal gate trusts (stability, agreement with causal
   teachers, |p| large, already near a tick), 10/25/50/75 % of rows: -0.014 to -0.061 vs raw. Even 10 % costs.
5. Per class, QM costs -0.036 to -0.049 everywhere (coarse ticks -0.049).

**Consequence.** The only way to a distribution-matched model that scores well is a model with much more
information. Shipping the QM output is ruled out for any causal model we can foresee. The plan below works on the
lever that moves both the raw and the QM score: teachers whose knowledge the student can actually absorb.

## Why a different teacher could help (and why the gains will be small)

- Under squared error, any label L with E[L | past] = E[y | past] has the same optimum; the label's variance around
  E[y | past] sets how fast and how cleanly the student learns. A K-row look-ahead teacher's output T_K satisfies the
  first condition (tower property), and its unlearnable variance grows with K.
- Our own sweep agrees: LA25 ~ LA50 labels (D1 0.6767, D3 0.6774 after fine-tune), LA100 labels hurt (0.6757);
  teacher weight 0.5 beat 0.25 and 0.75. jy447: "the student's score falls as the teacher sees more".
- **Never trained here:** short look-ahead teachers (K = 5, 10), a curriculum of teachers by horizon,
  a teacher trained to be learnable by a causal student.

## Literature

Not done: the literature search was stopped before it wrote a report. Earlier research rounds already cover
privileged-information distillation for online action detection (teacher curriculum T1->T4, arXiv 2011.09158) and
in-place dual-mode distillation from streaming ASR (next/research/arch2/final/sweep_objectives.md section 4).

## Experiments (local RTX 4060, one GPU job at a time; costs from the 10-27 local logs)

Narrow arm = teacher (34 min) + label write (4 min) + 2x128 student pretrain 5 ep (26 min) + scored fine-tune on R
6 ep (4 min) ~ 70 min. Control: D1 (K = 25 labels, seed 42) H 0.6767; same seed, same recipe.

| # | Experiment | GPU time | Gate to continue |
|---|---|---|---|
| E1 | Short-horizon teachers K = 5 and K = 10, students with 0.5 causal + 0.5 LA-K labels | ~2.3 h | best arm >= +0.002 raw vs D1 and QM moves the same way |
| E2 | Horizon curriculum: labels from K = 5 (ep 1-2) -> 10 (ep 3) -> 25 (ep 4-5); reuses E1 labels | ~0.5 h | >= +0.002 vs best single-K arm |
| E3 | Learnable teacher: teacher trained with a causal-student branch and a penalty on the part of its output the branch cannot predict | ~1.5 h (new code ~2 h) | >= +0.002 vs best arm |
| E4 | Wide confirmation (2x256, 7 ep pretrain + 3 ep ft) of the best recipe | pod ~2-3 h (~$2-3) | +0.004 on H vs 0.6798, or 5-fold cross-fit |

Noise: seed spread on H ~0.002 (T0 s42 vs s43 0.0019); single-split SE ~0.002. A narrow screen can only flag
candidates; uploads still need +0.004 on H or the 5-fold gate (memory rule since 10-28).

## Round 5 on a Lium pod (prepared 2026-11-04, rehearsed locally)

Arms (narrow 2x128, teachers seed 44, students seeds 42 and 43, D1 recipe):
K5, K10, K25 (control) look-ahead teachers; LB03 / LB1 = K25 teachers with the learnability penalty
(`train_cola.py --learn-beta 0.3 / 1.0`: L_T += beta * MSE(teacher, sg(causal student))); CUR = curriculum student
(`train_distill.py --la-schedule "1-2=K5;3=K10;4-5=K25"`). Per arm: teacher -> train labels -> 2 students -> 2 fine-tunes.

Files: `next/pod_teach.sh` (pod chain, lanes round-robin over GPUs, one retry per step, markers in labels/),
`next/boot_teach.sh <port> <host> "<gpus>"` (probe, dataset download, installs, code + 4 causal checkpoints upload,
causal labels from the /mnt volume if identical else rebuilt on the pod, detached launch, writes the watcher),
`next/pull_teach.sh` (watcher: logs/metrics every 5 min, H predictions at ft epochs 3 and 6, checkpoints at the end),
`next/teach_report.py <pulled dir>` (per-seed + 2-seed paired deltas vs K25, QM scores, RESULTS.md).
Code changes: cola.py / train_cola.py `--learn-beta`; softlabels.fit_soft `label_schedule`; train_distill.py
`--la-schedule`. test_cola.py checks 1-8 + G + G2 pass; full-chain rehearsal `SMOKE=1` = 35 steps, 0 failures.

Budget: ~5 teacher runs + 6 label sets + 12 students + 12 fine-tunes ~ 9.5 single-job GPU hours; on 2 GPUs with ~3
jobs each, about 3 h wall plus the dataset download. Pod ask: 2 GPUs (L40S or 5090), >= 64 GB RAM, >= 100 GB disk.

## ROUND 5 RESULT (2026-11-04, pod calm-raven-b2 1x RTX 5090, 1.8 h, ~$1.43; seed 42 only on the user's request)

Teachers (H teacher WP, e5): K5 0.696, K10 0.715, K25 0.7575 (Oct 0.758), LB03 0.754, LB1 0.741, QT03 (K25 + ranking
loss 0.3) 0.747. The user then stopped every normal student (K5/K10/LB03/LB1/CUR, killed mid-pretraining -> no verdict)
and kept only the quantile-map work + the K25 control. Fine-tune H WP (raw e6 / quantile-mapped e6, vs K25):

| arm | raw e6 | raw delta (95% CI) | QM e6 | QM delta |
|---|---|---|---|---|
| K25 control | 0.6764 | - | 0.6099 | - |
| QR01 student ranking 0.1 | 0.6760 | -0.0003 [-0.0020, +0.0011] | 0.6098 | -0.0001 |
| QR03 student ranking 0.3 | 0.6742 | -0.0022 [-0.0040, -0.0001] | 0.6093 | -0.0006 |
| QT03 ranking teacher + student 0.3 | 0.6768 | +0.0005 [-0.0052, +0.0092] | 0.6108 | +0.0008 |

Verdict: the quantile-map-specific approach (pairwise ranking loss in the student and/or a ranking-trained teacher) does
not move the quantile-mapped score (all within +-0.001, bar was +0.005); the QM penalty stays ~-0.066 in every arm.
Results: next/runs/pod_teach_20261104{,_qr,_qt,_merged}/ (merged/RESULTS.md) and /mnt/connectome/round5{,_qr,_qt}/.

Follow-up probe (CPU, H): the plain quantile map copies the target's zeros (38 % of coarse targets), although the metric gives
zero targets no weight. A map matched to the |y|-weighted target distribution has no dead zone: LB-best QM 0.6148 -> 0.6281,
QT03 0.6108 -> 0.6236 (+0.013), still 0.052 below raw. Raw magnitude has no headroom: x1.5 -0.002, x2 -0.011, per-class
rescale cross-fit -0.0015; the +-2 clamp is touched on 0.05 % of rows.

## Honest expectation

- E1-E3: +0.000 to +0.003 on H for the raw output, i.e. LB +0.000 to +0.002 (H->LB ratio ~0.7).
- The QM output would follow at ~1.6x: from 0.615 to at most ~0.62. It stays ~0.06 below the raw submission.
- Nothing in this plan reaches the raw ~0.74 needed for a distribution-matched output to compete.
