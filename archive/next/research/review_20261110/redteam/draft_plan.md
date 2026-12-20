# DRAFT PLAN (lead, 2026-11-10 ~17:00 UTC) — to be attacked by the red team

Deadline: 2026-11-15 23:59 UTC (5.3 days). 5 uploads/day. Public best 0.66505 = rank 105. #10 = 0.67342 (+0.0084), #20 = 0.67019,
#50 = 0.66804. Prizes: top 8 on the PRIVATE leaderboard.

## 0. Verdict the plan rests on
- Eight reviews plus the lead's probes (see `../p1/*.md`, especially `lead_notes.md`) found NO lever of the +0.008 size:
  - information pots (spread +0.032, big-move direction, per-sequence level) are real but unreadable (spread: new stateful test, lead_notes 6);
  - ensembles are worth <= +0.001 (lead_notes 3); architecture swaps tie; capacity plateaus above 2.2M parameters;
  - labels / teachers are at their optimum form; everything that fits the valid period harder than 2 epochs lost on the LB.
- Untested or wrongly-closed items add up to about +0.001..+0.003 -> public 0.666-0.668, rank ~50-75.
- Claimed odds: P(public top 10) < 2 %; P(public top 50, i.e. >= ~0.668) ~ 25 %; P(new public best) ~ 75 %.

## 1. Day 0 — no training (Nov 10 evening)
| # | Action | Why | Cost | Check |
|---|---|---|---|---|
| S1 | User checks the final-selection rule (site selection page / Discord) | decides whether equal-quality uploads are free (manual best-of-3) or risky (auto-pick) | 10 min | — |
| S2 | Port the vectorised quantisation prelude into engine3 (bit-identical), rerun the three engine tests, rebuild the int4 zip of the LB-best | 34m47s -> ~25 min: timeout insurance for the Final Dataset and room for 3x416 / a second member | 1-2 h CPU | upload must score exactly 0.66499; time gives the platform gain |
| S3 | Package fine-tune epochs 1 and 3 of the laptop twin (`ftCTRL6_L3H320_H`, int4) and upload both | the fine-tune amount was only ever chosen on H, which is blind to it; LB has only 0 epochs (0.66195) and 2 (0.66505) | no GPU, 2 uploads | direction of the optimum |

## 2. Fine-tune track (laptop RTX 4060, each fine-tune ~12-15 min; needs the user's approval)
| # | Action | Expected public gain | Judge |
|---|---|---|---|
| F1 | 4 fine-tunes of the LB-best pretrain with seeds 43-46 (stop after 2 epochs) -> weight soup; upload one twin and the soup | +0.0003..+0.0008; the twin measures LB seed noise for the first time | LB |
| F2 | Chain-grouped 5-fold fine-tunes (code ready since Oct 26, never run): cross-fitted score on all 1,873 valid sequences (SE ~0.0004) + a 5-fold weight soup that has seen every valid sequence while each member stops at epoch 2 | 0..+0.001 | fold yardstick, then LB |
| F3 | Soft-label fine-tune (0.2 y + 0.8 teacher label) on the 3x320, read at epochs 2-3 | -0.0003..+0.0008 | fold yardstick |
| F4 | Replay fine-tune: each step = one valid batch (hard labels, scored weights) + one train batch whose target is the frozen pretrain model's own prediction | -0.0005..+0.001 | fold yardstick / LB |

## 3. Pretrain track (one rented RTX 5090 pod, ~4 h, ~$4; needs approval)
| # | Lane (all: LB-best labels, batch 64 unless stated, then fine-tune epoch 2) | Expected | Gate |
|---|---|---|---|
| P1 | 3x384 highway, int4 (runs ~31-35 min with the new prelude) | +0.0003 +- 0.0007 | all-valid non-fine of the pretrain >= 0.6053 (ref 0.6043) |
| P2 | 3x320, batch 32 x 4 epochs (same number of updates, 4 exposures instead of 7) | 0..+0.001 | same |
| P3 | 3x320, dropout 0.2 in pretrain AND fine-tune | 0..+0.0007 | same |
| P4 | 3x320, weight decay 0.05 on matrices only | 0..+0.001 | same |

## 4. Final selection
- If manual best-of-3: (1) the public best; (2) the 5-fold soup (all valid data, no blind epoch pick); (3) a fast model (<= 25 min) as time insurance.
- If auto-pick: make sure the public best is an int4 + new-prelude build (<= 35 min); do not upload equal-quality variants late.

## 5. Explicitly not doing
Spread / order-book decoding, big-move direction probes, ensembles or second members, architecture families, bigger teachers or new
label sets, truth in labels, long or lr-changed fine-tunes, output shaping, test-time adaptation, cross-sequence anything.

## 6. Order of work
Day 0: S1-S3. Day 1 (Nov 11): F1 + F2 on the laptop; pod lanes P1-P4 in parallel if approved. Day 2: F3/F4 judged on the fold yardstick;
package the best pretrain lane. Days 3-4: combine the winners (best pretrain + best fine-tune form + soup), final uploads by Nov 14;
Nov 15 is reserve only.
