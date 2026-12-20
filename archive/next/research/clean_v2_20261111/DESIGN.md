# Clean recipe v2 — "instrument-swap distillation" (2026-11-11)

Sources: the Discord #chat log (Oct 14 – Nov 11, raw text in the session scratchpad `discord_raw.txt`) and our own logs
(memory `connectome-competition-state.md`, `research/review_20261110/PLAN.md`, probes). G0 check: `next/iswap_g0_check.py`,
logs `runs/iswap_g0_20261111/`.

## 1. What the two logs say, put together

| Signal | Who / where | What our logs already show |
|---|---|---|
| "model size was the largest gain"; "0.67 is pure ML rigor"; "larger inference time allowance" | arsenyinfo, Anton | Size helped up to 3x320, then stopped: 3x352 LB 0.66453, 3x384 tie on H, peaked at pretrain epoch 3 and drifted down. |
| "build a complex model and regularize it so it self-discovers features"; "tweaking a good-enough architecture is the lowest return" | baselinemax (#3, 11 subs) | Every non-GRU architecture tied or lost (Transformer, TCN, SSM, minGRU, hybrid). The highway GRU is good enough. |
| Seed averaging +0.003–0.005: "a hint that our single model is undertrained?" | Vadim_Sechin | Undistilled models gain +0.002–0.004 from averaging; ours already banked it via distillation. |
| Longer training overfits; bigger models plateau at the same LB | Srikanth; our 12-epoch 3x256 (LB 0.66194) | **The model is data-limited**: train fit improves, H and the LB fall. |
| "Two separate instruments... concatenation is the most basic thing" | baselinemax | i1 carries no usable lead-lag signal for i0 (corr 0.005; the linear correction lost 0.0012 on the LB today). It has never been used as *training data*. |
| "Proper data augmentation" vs "0.67+ needs no augs" | Japjot vs arsenyinfo | Noise, amplitude scaling and random windows hurt others; bid/ask mirroring is impossible here; crops are dead in the fine-tune. |
| Top teams run 50–53 min on the platform | Kenny, baselinemax, Order_of_the_Orb | We use 35–45 min; int4 makes a 3x416 fit in about 43 min. |

The one mechanism that ties these together: **the network has capacity it cannot use because it runs out of data**.
The only untouched source of more real order-book sequences is instrument 1, which is in every row and is
encoded like instrument 0.

## 2. G0 feasibility (40 train sequences, CPU, done)

- **Same encoding for prices.** All 22 price columns and 4 trade-price columns of i1 match the same-index column
  of i0 (quantile distance 0.05–0.31 sd). Volume columns match only loosely.
- **i1 is the quieter instrument.** Its prices change on 11 % of rows against 18 % for i0, and its book volumes on
  37 % against 65 %. That is a domain shift, but the same kind of data.
- **a0–a5 behave like shared clock/context features.** They change at the same rate on i0 events, i1 events and
  neither. a7 leans towards i0 events (0.77 vs 0.48).
- **a6 is i0-specific and is the main obstacle.** It is the standardised log time since i0's last target change
  (R² 0.93 on rows since the last marker; −5.19934 at the marker). Markers happen on only 59 % of i0 price changes,
  so "i1 price change" cannot simply stand in for a marker. A marker rule has to be found first (G0b).

## 3. The recipe

**Data**
- Real: train i0 (10,607 sequences), unchanged.
- Synthetic: the same train sequences with columns 0–51 and 52–103 swapped, so i1 sits in the i0 slot.
  a6 is rebuilt from i1 markers predicted by the G0b marker rule. a7 is kept if G0b shows it is not
  i0-specific, otherwise it is rebuilt the same way.
- Labels for the synthetic sequences come from the same teachers as the real ones, run on the swapped inputs:
  causal mean of D256L3 + D256L4 ("trainBig2") and the look-ahead teacher LAe2e (K = 25).
  Pretraining already uses teacher labels only (alpha 0), so this is the same kind of supervision.
- H stays untouched: nothing from valid goes into the synthetic set.

**Architecture**
- Highway GRU (unchanged block). The lanes are 3x320 (to isolate the data effect) and 3x416 (to use the capacity
  the extra data should unlock).
- One extra input: a source flag (0 = real, 1 = swapped). At export the flag is fixed at 0 and folded into the
  input bias, so the C engine needs no change.
- Rejected: a shared per-instrument encoder. It needs engine work, and the i1 probe says there is no extra
  information for it to extract.

**Loss**
- Unchanged distillation objective: |y|-weighted MSE + Pearson on the soft label 0.5·causal + 0.5·look-ahead.
  The w_la curve peaks at 0.5, and every loss change tried (level heads, staircase, soft fine-tune labels) tied.
- Per-sequence weight 0.5 on swapped sequences, so the real instrument still dominates.

**Training**
1. Pretrain for 7 epochs over real + swapped (2x the steps of the LB-best recipe), batch 64, LB-best
   optimizer and schedule. The 3x416 lane gets dropout 0.2.
2. Scored-row fine-tune on R (valid minus H), truth labels, u = 0.1, lr 1e-4, 3 epochs; package epoch 2.
   This is unchanged: the fine-tune stage levers are exhausted.
3. Package int4 (WX, RH, GATE) on the fast engine. 3x416 is projected at about 43 min.

**Gates (each must pass before the next spend)**
- **G0b (CPU, ~2 h):** a marker rule predicts i0 markers with ≥ 98 % accuracy, using the decoded price-code
  events of the previous and current row.
- **G1 (GPU inference, ~1–2 h):** on swapped inputs, teacher label statistics (scale per tick class, jump rate,
  hold flatness) are within 20 % of the real-i0 statistics.
- **G2 (pod):** the all-valid non-fine WP of the pretrain beats the LB-best pretrain (0.6043) by ≥ 0.0010.
  This yardstick's sign matched the LB on all 6 models compared.
- **G3:** fine-tune epoch 2, non-fine H ≥ the LB-best (0.60570), and drop-best-3 ≥ 0.

## 4. Cost, timeline, honest odds

- Nov 11 evening: G0b (CPU, me), then G1 (laptop GPU, needs your OK).
- Nov 12: pod with 2x L40S, lanes 3x320-swap and 3x416-swap in parallel; pretrain about 3–5 h, fine-tune
  30 min, evaluation about 1 h. Roughly $10–15.
- Nov 13: package, validate, upload. It can also go into a two-model zip with the LB-best if both fit in time.
- Nov 14–15: final picks.
- Odds: about 20–25 % that G2 passes; the a6 rebuild is the largest risk. If it passes: LB +0.002 to +0.004
  (0.667–0.669), the size of distillation's gain. Top 10 still needs about +0.009; this plan does not get there
  on its own.
