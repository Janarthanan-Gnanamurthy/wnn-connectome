# lead_notes — facts established by the lead on 2026-11-10 (after the eight reviews started)

All FACT unless marked. Scripts/outputs: `../blend/blend_h.py`, `../blend/blend_h.out`, `web/lb_wnn33_all.json`.

## 1. Live public leaderboard (snapshot 2026-11-10 ~14:39 UTC, 1,392 scored entries of 5,784 registered)

| rank | score | | rank | score |
|---|---|---|---|---|
| 1 | 0.67662 | | 30 | 0.66942 |
| 3 | 0.67586 | | 40 | 0.66859 |
| 5 | 0.67529 | | 50 | 0.66804 |
| 8 (last prize place) | 0.67459 | | 60 | 0.66746 |
| 10 | 0.67342 | | 75 | 0.66655 |
| 15 | 0.67094 | | 100 | 0.66526 |
| 20 | 0.67019 | | **105 = us** | **0.66505** |
| 25 | 0.66966 | | 150 | 0.66300 |

- Gap to #10 is now **+0.0084** (was +0.0071 on Nov 8); to #8 +0.0095; to #20 +0.0051; to #50 +0.0030.
- The top is still moving: 15 of the top 20 set their best in the last 48 h.
- Score histogram: [0.664,0.666) 37 entries; [0.666,0.668) 37; [0.668,0.670) 29; [0.670,0.672) 10; [0.672,0.674) 2; [0.674,0.676) 8; >=0.676: 1.
  INFERENCE: a continuous slope from 0.664 to 0.671 (about 100 entries) and then a separate group of 9-10 at 0.673-0.677.
- Early / low-effort high scores: `GigaSol` 0.66457 with ONE submission on Sep 21; `rishivg` 0.66962 with 17 submissions by Oct 12;
  `iaeste` 0.66867 with 13 submissions by Oct 16; `baselinemax` #3 0.67586 with 11 submissions (best Nov 1).
  So 0.6646-0.6696 was reached in a handful of uploads BEFORE jy447's public notes (Oct 24) - without a long chain of add-ons.
- Veterans: `insuperabilehart` (public #1 of both earlier Wunder challenges) is #13 (0.67134, 137 subs); `sultanmunirov` on the #11 team;
  `vostankovich` (Predictorium 2nd: "the biggest boost came from knowing that this was data from different markets and doing augmentations
  based on that") is on the #1 team.
- Only one duplicate-score pair above 0.661 (0.667746 x2, an account registered today) -> no widely shared high-scoring zip.

## 2. Final selection (see web_intel.md section 2)
`docs/rules.md` and the site code say the participant CHOOSES up to 3 scored submissions for the Final Dataset re-run and the best final
score counts; prizes = top 8 private. M's "auto-pick" (user's statement of Nov 7) contradicts this -> must be checked on the site.

## 3. Blend check on H (new, CPU, saved predictions; base = LB-best 3x320 ft e2: all 0.68034, non-fine 0.60570)

50/50 blend with a partner, delta vs the base alone; NF = non-fine H with paired-bootstrap 95 % CI over sequences:

| partner (fine-tuned) | partner NF | pred corr | blend d(all) | blend d(NF) [CI] |
|---|---|---|---|---|
| 3x320 TD97 labels | 0.60527 | 0.9974 | +0.0009 | +0.0003 [-0.0010, +0.0017] |
| 4x256 Big2 | 0.60519 | 0.9961 | +0.0005 | +0.0006 [-0.0010, +0.0021] |
| Hold&Strike HS2 | 0.60512 | 0.9952 | +0.0015 | +0.0007 [-0.0010, +0.0024] |
| 3x256 | 0.60255 | 0.9960 | +0.0004 | -0.0007 |
| minGRU 4x256 | 0.60310 | 0.9950 | +0.0007 | -0.0002 [-0.0021, +0.0016] |
| Transformer 4x256 | 0.59853 | 0.9916 | +0.0007 | -0.0018 [-0.0046, +0.0008] |
| Hybrid TCN+GRU+attention | 0.60216 | 0.9955 | -0.0004 | -0.0008 |
| Event Transformer | 0.59974 | 0.9934 | +0.0005 | -0.0016 |
| SSM (Mamba-2) | 0.60017 | 0.9944 | -0.0005 | -0.0016 |
| RSEM T6 (e3) | 0.60205 | 0.9923 | +0.0009 | -0.0002 |
| laptop twin of the base | 0.60535 | 0.9999 | -0.0001 | -0.0002 |

- Mean of base + 4x256 + HS2 + TD97-3x320 (4 big GRU-family models): NF +0.0009 [-0.0007, +0.0026], drop-best-3 +0.0002.
- Mean of base + minGRU + Transformer + Hybrid + SSM: NF -0.0018.
- Reading: every model distilled from the same soft labels converges to the same function (prediction correlation 0.992-0.997 even across
  GRU / Transformer / SSM). Blending is worth at most about +0.001 and a second big member does not fit the time limit. Ensembles are NOT
  the gap. INFERENCE: with distillation, the label set (teacher) defines the function; architecture and seeds barely matter.

## 4. Capacity plateau (from lb_ledger.md / kill_audit.md)
Six different designs with >= 2.2M parameters all scored 0.66419-0.66453 and the best 0.66505. On the all-valid pretrain table nothing beats
the 3x320. The 3x352 (batch 128) lost 0.0005. So width beyond 320 is expected at +0.0003 +- 0.0007, not on the old +0.0023-per-doubling line.

## 5. Oracle pots on H with the LB-best predictions (new, `../blend/oracles.py`, `../blend/oracles.out`)

| replace by truth | H all | delta | coarse |
|---|---|---|---|
| nothing (model) | 0.6803 | | 0.4435 |
| the spread part s = (t0+t1)/2, keep the model's move m = (t0-t1)/2 | 0.7127 | **+0.0323** | 0.5086 |
| the move m, keep the model's s | 0.9729 | +0.2925 | 0.9849 |
| sign of m only | 0.8159 | +0.1356 | 0.7553 |
| size of m only | 0.7045 | +0.0242 | 0.5160 |
| per-sequence bias (non-causal) | 0.7248 | +0.0445 | 0.5500 |
| per-sequence affine (non-causal) | 0.7407 | +0.0604 | 0.5812 |

- This CONFIRMS the Oct-28 figure (+0.030) and CONTRADICTS M line 322 ("true spread adds nothing anywhere"). The spread is the only
  gap-sized pot besides move direction. The model's implied spread correlates 0.056 with the truth on coarse scored rows.
- Coarse scored rows: spread 1 tick 77 %, 2 ticks 18 %.

## 6. Spread-tracker test (new, `../spread/look.py`, `look2.py`, `track.py`, `amb.py`): the spread pot is NOT readable

- Structure (FACT, coarse sequences): the 22 i0 price columns are an event code. Four codes (25 % of holds each) = ask up / bid up /
  bid down / ask down; in calm stretches quotes cycle through them around a constant F and the target pair is an exact function of the
  code (this is the "decoded spread matches 100 %" of M line 163). Targets change only on marker rows.
- Transition table on 80 coarse valid sequences (361,706 holds), next spread given the TRUE previous spread and the code:
  deterministic for 98.96 % of holds but only **88.2 % of scored rows**. The exceptions are long holds: a "narrowing" code that leaves the
  spread at 2 (1.07 % of such events, mean hold 43 rows vs 5.9, 9.5 % of the scored rows that follow such events), widening codes that jump
  1 -> 3, and two rare codes. Scored rows concentrate exactly there.
- Can the event's own feature rows resolve those cases? LightGBM on [x_t, x_t-1, x_t - x_t-1, x_t-2, previous hold length] (449 features),
  sequence-grouped 4-fold: accuracy never beats the base rate; AUC weighted by the scored rows that follow = 0.59 (narrowing stays 2),
  0.65 (widening 1 -> 3), 0.45 (rare codes).
- Verdict: even an oracle that knows the previous spread cannot tell the next one in the cases that carry the scored rows, so an integrating
  tracker cannot work. This closes the gap in the earlier kills (they used per-row readers only). The spread pot stays unreachable.
