# Plan: teach the student to hold the level (2026-11-04)

The user's goal: an output that reaches the low/high flat lines and stays there, like the QT03 weighted map seemed to do.
Literature review: `lit_review.md` (same folder). Probes: session scratchpad `hold_profile.py`, `td_probe.py`;
figure `next/plot_holds.py` -> `prediction_plots/holds/holds_profile.png`. Nothing below has been trained.

## 1. What the "reaches but doesn't stay" pattern is (H, scored rows)

Long holds (>= 50 rows) at |level| >= 1 carry **32 % of the metric weight**. Models rescaled to the target by a
|y|-weighted linear fit (score unchanged); the weighted map as-is.

| | reach (mean pred / level), 0-4 -> 50-99 -> 300+ rows into the hold | reaches the level in | then stays on | local WP 0-4 -> 300+ rows |
|---|---|---|---|---|
| student LB-best | 0.28 -> 0.43 -> 0.32 | 43 % of holds | 75 % of later rows | 0.81 -> 0.48 |
| QT03 weighted map (pink) | 0.31 -> 0.58 -> 0.46 | 77 % | 75 % | 0.78 -> 0.45 |
| teacher LA25 | 0.29 -> 0.53 -> 0.37 | 71 % | 82 % | 0.88 -> 0.52 |
| teacher LA50 | 0.35 -> 0.60 -> 0.42 | 77 % | 85 % | 0.91 -> 0.58 |

- The pink line reaches more often only because it stretches the raw output; it stays exactly as long as the raw model
  (it is a monotone function of it) and scores lowest at every hold age.
- The teachers reach further AND stay longer AND score higher: holding a level comes with information.
- The student-teacher gap grows deep into holds (100-299 rows: 0.51 vs 0.68 for LA50).

## 2. Candidate that matches the user's intention: hold-restricted TD(lambda) labels (lit review C1)

A teacher label that says "where the causal view of this hold will settle", built offline from saved causal-teacher
predictions, never looking past the next target change:
G_t = Z_t if the target changes at t+1, else (1 - lambda) q_{t+1} + lambda G_{t+1}
(q = causal-teacher mean, Z = today's label 0.5 causal + 0.5 LA25). lambda 0.97 / 0.99 = half-life 23 / 69 rows.
It rewards moving to the level early and penalises predictable drift, without freezing (freezing/flattening: -0.05).

Probe (H, scored rows; "learnable" = weighted corr with epoch5, a causal model trained on hard targets only):

| label | WP vs y | learnable | WP >= 100 rows into hold | learnable there |
|---|---|---|---|---|
| causal-teacher mean | 0.671 | 0.992 | 0.486 | 0.985 |
| today 0.5 causal + 0.5 LA25 | 0.740 | 0.961 | 0.553 | 0.945 |
| LA25 teacher | 0.758 | 0.880 | 0.572 | 0.843 |
| LA50 teacher | 0.806 | 0.836 | 0.642 | 0.767 |
| **TD lambda 0.97** | 0.776 | 0.935 | 0.620 | 0.897 |
| **TD lambda 0.99** | 0.832 | 0.896 | 0.731 | 0.816 |
| C3 change-stopped horizon (K 5/10/25/50) | 0.735 | 0.906 | 0.571 | 0.844 |

TD labels dominate the look-ahead teachers on both axes, most of all deep in holds (the lit review's go criterion:
recover >= half of LA's deep gain with higher learnability -> passed). C3 is dominated by TD 0.97 -> dropped.

Caveats.
- "learnable" flatters TD a little: TD is made of causal-model outputs, like epoch5.
- Consistency is approximate: the anchor's weight depends on when the hold ends. Bias check: a linear student on
  causal features trained on each label and scored on y gains +0.0031 (TD 0.99) vs +0.0032 (today's label) and
  +0.0040/+0.0042 (LA25/LA50) over fitting y itself -> no visible bias, but no edge for a linear student either.
- A "martingale test" (are the student's in-hold revisions predictable?) gave R^2 0.24, but it selected rows whose hold
  continues (future information) -> INVALID, not used. Legal versions (age-bucket recalibration, hold-anchored inputs)
  were already null in October.

## 3. Experiments (each needs the user's OK; nothing launched)

Control = D1 (local 4060, seed 42, 2x128, labels 0.5 causal + 0.5 LA25, 5-ep pretrain + 6-ep scored fine-tune on R):
H 0.6767. Same recipe, only the LA channel changes (`train_distill.py --labels-la <file> --w-la 0.5`).

| # | step | where / time | gate |
|---|---|---|---|
| T0 | build TD labels on train from `labels/trainC_causal_mean.npy` + `trainLA_LAe2e_la.npy` + train targets (change flags) | CPU, ~15 min | label checks: WP / learnability on valid match the H probe |
| T1 | student TD99: 0.5 causal + 0.5 TD(0.99) | 4060 ~30 min + ft 4 min | raw H >= D1 + 0.002 (paired CI), deep-hold local WP up |
| T2 | student TD97: 0.5 causal + 0.5 TD(0.97) | 4060 ~30 min + ft 4 min | same |
| T3 | (if T1 or T2 passes) wide 2x256 confirmation, 7-ep pretrain + ft | pod ~1 h or laptop ~4 h | +0.004 on H vs 0.6798, or 5-fold gate |

Every arm also gets the hold-profile plot (does it reach and stay like the teachers?) and the QT03-style plots.

Second-line candidates from the lit review (not probed): C4 future-feature hint distillation (student regresses the
teacher's future-window embedding; M cost, teacher in the loop), C2 Rao-Blackwellised weights (E|y| teacher head as
loss weight; |y| is constant over a hold so today one random draw weights a whole hold), C7 recurrent weight-drop in
the fine-tune (cheap, generic). Competition intel: no top-team write-ups (sharing barred until 15 Nov); jy447: look-ahead
labels were the one family that paid; mirroring dead.

## Honest expectation

+0.000 to +0.003 on H for the raw output (LB ~+0.002 at most). The output will NOT become tick-flat: a correlation
metric rewards hedging when the model is unsure, and the hold profile shows the student is unsure deep in holds. What
TD labels can do is move it toward the teachers' curve: reach the level sooner and drift less where it has the evidence.

## RESULT T1/T2 (2026-11-04, local 4060, seed 42)

| student | pretrain e5 | ft e3 | ft e6 | e6 vs D1 (95% CI) | reach | deep local WP |
|---|---|---|---|---|---|---|
| D1 control (LA25) | 0.6723 | 0.6763 | 0.6767 | - | 0.347 | 0.4905 |
| TD99 | 0.6715 | 0.6755 | 0.6755 | -0.0012 [-0.0026, +0.0004] | 0.346 | 0.4863 |
| TD97 | 0.6728 | 0.6763 | 0.6766 | -0.0002 [-0.0018, +0.0017] | 0.347 | 0.4902 |

Gate (+0.002) not met; the students hold levels exactly like D1. Per class: fine ticks + (TD97 +0.0018), coarse - (TD97 -0.0021, TD99 -0.0039). The user keeps the line open and will decide. Files: runs/td_20261104/ (RESULTS.md, logs), prediction_plots/td/, prediction_plots/holds/holds_profile_td.png.
