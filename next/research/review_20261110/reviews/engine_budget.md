# engine_budget - inference engine and compute budget (final, 2026-11-10)

Scope: next/engine3 (gru_engine.c, solution_template.py, make_e3_zip.py), next/engine2, time_zips.py, M timing facts.
Scratch work: `p1/bench/` (bench.py, bench2.py, budget_calc.py + budget_calc.out, gru_engine_prof.c, pybench.py).
"prior run" = the interrupted first run of this task (digest in scratchpad/resume/engine_budget_digest.txt).
FACT = seen in a file or measured here; INFERENCE = my reasoning.

## 0. Bottom line

1. FACT: about a quarter of the int4 3x320 row cost is a scalar loop nobody had profiled: the per-call activation
   quantisation "prelude" in `matvec_s` / `matvec4_s` (gru_engine.c lines 179-201 and 261-284). A vectorised prelude is
   BIT-IDENTICAL and cuts the local engine time 45.7 -> 32.5 us/row (-29%) at 3x320.
2. INFERENCE: on the platform the same model would drop from 34m47s to about 24-27 min; 3x384 from 38-44 to about 28-35.
3. INFERENCE: the engine cannot close the +0.0071 gap. M's own LB record shows width beyond 320 did not pay
   (3x352 -0.0005, 3x384 resscale -0.0008). Speed buys Final-Dataset safety and at most about +0.001.
4. FACT: docs/rules.md line 24 says the participant CHOOSES which scored submissions are re-run on the Final Dataset;
   M (user, 11-07) says the platform auto-picks. This decides whether the 35-min int4 zip or the 42-46-min int8 zip
   is the final entry. Ask the organisers.

## 1. Per-row cost breakdown, int4 (Wx/Rh) 3x320 on the platform

FACT: 34m47s over 39.4M rows = 52.97 us/row (M line 361). The same architecture in int8 ran 42m31s / 46m16s / 45m31s.
FACT (local, engine only, quiet machine, min of 15-21 reps x 2000 rows, random weights, p1/bench/bench2.py):

| config | A current | F `-fno-math-errno` | G glibc-like lrintf | B vector prelude (bit-identical) | C = B + vector LN |
|---|---|---|---|---|---|
| 3x256 q4 WX,RH,GATE | 35.7 | - | 33.7 | 22.8 | 20.9 |
| 3x320 q4 WX,RH,GATE | 48.4 | 44.7 | 45.7 | 32.5 | 30.3 |
| 3x384 q4 WX,RH,GATE | 68.6 | - | 65.2 | 50.3 | 50.7 |
| 3x448 q4 WX,RH,GATE | 102.8 | - | 99.2 | 76.4 | 71.8 |
| 3x320 int8 (no int4) | 75.3 | - | 70.8 | 60.5 | 60.3 |

G replaces the Windows UCRT `lrintf` by an out-of-line `cvtss2si` function, which is what glibc provides on the
platform. The build line (solution_template.py line 482) has no `-fno-math-errno`, so gcc keeps `lrintf` as a call.
G -> B saving is 10.8 / 13.2 / 14.9 / 22.8 us/row = about 2.9 ns per quantised input.

FACT (prior run, section profile of the glibc-like build, q4 WX,RH, us/row): features 0.07, layernorm 2.46,
prelude 12.81, kernel 28-33 (noisy), activations 4.51, head GELU 0.34, other 0.85. After vectorising: layernorm 0.54,
prelude 1.89, kernel 26.15, activations 5.01, total 34.94.
FACT (prior run, pybench.py, Python 3.11): predict() 2.16 us (np.copyto 0.32, ctypes call 0.45, output copy 0.32,
rest bookkeeping), DataPoint 0.66, scorer-like checks 2.02, full loop 4.52 us/row.

INFERENCE - platform split of the 52.97 us/row (local shares mapped onto the platform total; the local glibc-like
engine 49 us + 4.5 us harness is within 2% of the platform total, so the mapping is close to 1:1):

| part | us/row | share | how it is computed |
|---|---|---|---|
| scorer loop + Python callback | 5.5-8 (M fit); 4.5 local | 10-15% | predict(): copyto, one ctypes call, `cout[:2].copy()` |
| features (x, dx, EMA dev; 336 floats) | 0.1 | 0% | vectorised |
| activation quantisation prelude | 13-15 | 26-28% | 4,496 inputs/row: scalar max + isfinite, then one `lrintf` call per input, plus a memory read-modify-write per input (`S_gsum[k/64] += v`) |
| - input projection (336 inputs) | 1.0 | | |
| - each block: Wx 320 + Rh 320 + gate 640 | 3.8-4.2 | | x3 blocks |
| - head (320) | 1.0 | | |
| layernorms (1,616 elements) | 2.5 | 5% | scalar ordered sums (vaddss chain) |
| matvec kernels (1.77 MB, 2.59M MACs) | 24-26 | 47% | vpdpbusd, 256-bit |
| - input projection, int8, 108 KB | 1.5 | | |
| - each block: Wx int4 173 KB 2.4, Rh int4 173 KB 2.4, gate int8 206 KB 2.9 | 7.7 | | x3 blocks |
| - head 320x64, int8 | 0.3 | | |
| GRU + gate activations (960 units) | 4.3-5.0 | 9% | `vsigmoid`/`vtanh` = 8-wide Cephes-style `vexp` (degree-5 polynomial) + one `vdivps` each; 4 exp + 4 divides per unit per block |
| head GELU | 0.35-0.45 | 1% | 64 scalar `erff` calls |
| other (state copies, highway mix, clamp, NaN guard) | 0.85 | 2% | |

INFERENCE: the kernel cost tracks weight BYTES, not MACs: with the prelude removed the local kernel costs about
15 us/MB while the weights fit the 2 MB L2 (3x256, 3x320) and 18-22 us/MB once they spill (3x384 at 2.15 MB, 3x448 at
2.89 MB). M's platform figure of 17.5 us/MB matches.

## 2. Remaining speed levers

| lever | finding | gain (3x320 int4) | effort | verdict |
|---|---|---|---|---|
| Vectorised quantisation prelude | FACT: bit-identical (max diff 0.0) on all 5 configs; code exists in p1/bench/gru_engine_prof.c under `VEC_PRELUDE` | -13 us/row local; platform 34.8 -> 24-27 min (INFERENCE) | 1-2 h to port into engine3 and rerun test_blocks / tile32 / twospeed | DO FIRST |
| `-fno-math-errno` only | FACT: 48.4 -> 44.7; the scalar chain remains | -3.7 us/row | 1 line | superseded by the row above |
| Vectorised layernorm | FACT: -2 us/row; NOT bit-identical (summation order) | 1-1.5 min | 0.5 h + engine_eval on H | optional |
| Gate int4 (`--q4=WX,RH,GATE`) | FACT (M line 356): free on H; kernel 26.2 -> 24.6 local | 1-1.5 min, -0.3 MB | 0 (supported) | use for every new zip |
| AVX-512 VNNI 512-bit kernel | FACT: the build does NOT use it. No `_mm512` anywhere; with AVX512-VNNI+VL it only switches to the EVEX form of the 256-bit `_mm256_dpbusd_epi32` (lines 168-172). The packed layout already suits 64-byte loads (16 columns x 4 rows), so no packer change and exact-integer results | INFERENCE: 0-25% of the kernel (0-4 min); none on Zen 4; possible frequency penalty on older Xeons; platform CPU model not found | 2-3 h incl. an init-time micro-benchmark that picks the faster kernel | low priority |
| Python per-row overhead | FACT: predict() 2.2 us, already one ctypes call with cached pointers | <= 1 us/row | - | skip |
| Cheaper activations | FACT (prior run): the fast-activation variant D was not faster than C (33.7 vs 32.1) | 0-2 us/row, not bit-identical | 1 h + H check | skip |
| int4 input projection, per-block scales | FACT (M line 359): IP is the quantisation-sensitive matrix (all-int4 -0.0025); it is 6% of bytes | <= 0.7 us/row | - | dead |
| Weight layout / prefetch | access is already one sequential stream per matrix | <= 1 us/row | - | skip |
| Caching products for unchanged inputs | FACT (M line 362): all 112 inputs unchanged on 0.0% of rows; IP is 1.5 us | <= 0.3 us/row | - | dead |
| Low-rank recurrent matrices | needs a new trained architecture; rank H/4 removes 24% of MACs; M's low-rank-gate models lost (LGD2 non-fine -0.0036) | -5 us/row | 1 h engine + full training | not recommended |
| Structured pruning of units after training | removes capacity from the one thing that transferred; needs recovery fine-tunes that overfit after 2 epochs | - | - | not recommended |
| Block-sparse recurrent matrices | see below | cost per non-zero ~1.05x dense | 6-7 h + training | not recommended |

### Block-sparse kernel design (WaveRNN-style)

- Block = one existing kernel step: [64-output tile x 4-input quad] = 256 bytes in int8, [64-output tile x 8 inputs]
  = 256 bytes in int4. Per output tile store `count` and a uint16 list of the surviving input-quad indices, then the
  surviving 256-byte blocks back to back.
- Kernel = today's inner loop with `i = idx[j]` instead of `i += 4` (or 8): the 4 (or 8) activation bytes are fetched
  from `S_xq8 + 4*idx[j]` (2 KB, always in L1).
- The `+128 * xsum` (int8) and `+8 * gsum` (int4) corrections become per-tile sums over the selected quads: precompute
  per-quad sums in the vector prelude and add `qsum[idx[j]]` once per block.
- int4 scale groups become "every 8 surviving blocks of a tile" (still 64 input rows per scale), so the float stage
  and the 12.5% scale overhead are unchanged.
- INFERENCE, cost per non-zero: +2-3 scalar uops per block on top of about 42 vector uops (int4) or 17 (int8) = +5%
  (int4) to +10-15% (int8); index memory 2 bytes per 256 = +0.8%. So about 1.05x the dense cost per MAC.
- Practical block shapes: 64x4 int8, 64x8 int4 (zero kernel change), 32x4 / 32x8 using the existing tail-tile loop
  (overhead doubles to about +10%). 16x4 costs about 1.5x and 8x4 about 2-2.5x per non-zero: not practical.
- INFERENCE, whole-row cost: a 3x640 model at 25% density has the MACs of a dense 3x320 (2.7M) but twice the
  width-linear work (activations +4.7 us, prelude and layernorm +2.4 us vectorised, dense input projection +1.5 us),
  so about 6-7 platform minutes more than dense 3x320.
- Why not: FACT, dense extra width already failed on the LB (3x352 0.66453, 3x384 resscale 0.66425 vs 0.66505) and
  on the all-valid table (3x352 0.6039, 3x384 plain 0.6022 vs 0.6043). A sparse 3x640 has less capacity per unit than
  those. Expected LB 0 +- 0.001, and training is about 4x the 3x320 GPU cost with a mask schedule added to three trainers.

## 3. Largest dense highway GRU at <= 45 and <= 50 min

Model A (M line 361): platform = (0.46 + 0.54 x local ratio) x 42.5..44.8 min. Model B: 5.5 + 17.5 us/MB + 6.3 us/MMAC.
My script reproduces M (model B: int8 3x320 44.3 min, q4wr 34.8, 3x384 43.5, 3x416 50.4, 3x448 57.5).
"vec" = minus the measured prelude saving (2.4-3.3 ns per input; high end also vector LN). All with q4 WX,RH,GATE.
Full table: p1/bench/budget_calc.out.

| config | params | MB | A now | B now | A vec | B vec |
|---|---|---|---|---|---|---|
| 3x320 | 2.60M | 1.51 | 32-34 | 31.7 | 21-27 | 21-25 |
| 3x352 | 3.13M | 1.83 | 35-37 | 37.5 | 23-29 | 26-30 |
| 3x384 | 3.70M | 2.15 | 38-40 | 43.5 | 25-32 | 31-35 |
| 3x416 | 4.33M | 2.52 | 43-45 | 50.4 | 29-36 | 36-41 |
| 3x448 | 5.01M | 2.89 | 47-49 | 57.5 | 32-39 | 43-48 |
| 4x352 | 4.12M | 2.39 | 41-44 | 48.1 | 26-34 | 33-38 |
| 4x384 | 4.89M | 2.81 | 47-50 | 56.1 | 30-39 | 39-45 |
| 5x320 | 4.24M | 2.43 | 42-45 | 49.1 | 25-33 | 32-38 |
| 2x512 | 4.41M | 2.57 | 43-46 | 51.3 | 31-38 | 39-44 |

- Current engine: <= 45 min on both models: 3x384 (40.2 / 43.5). <= 50 min: 4x352 (43.7 / 48.1) or 5x320
  (44.5 / 49.1); 3x416 is marginal (45.0 / 50.4).
- With the vector prelude: <= 45 min: 3x416 (36 / 41), 4x384 marginal (39 / 45). <= 50 min: 3x448 (39 / 48).
- Caveats. Model A for unmeasured configs uses a linear fit of the 5 local ratios on MACs (residuals <= 0.036).
  Model B folds the prelude into its MAC term, so "B vec" is conservative for wide models.
  FACT: the random 3x448 and 4x384 q4 zips were 21.0 and 20.5 MB with fp16 storage, over the 20 MB limit; they need `--q8`.

## 4. Two or more members (same models, q4 WX,RH,GATE)

| members | MB | A now | B now | A vec | B vec |
|---|---|---|---|---|---|
| 2 x 3x256 | 1.98 | 37-39 | 40.2 | 19-27 | 22-29 |
| 3 x 2x256 | 2.08 | 37-39 | 41.8 | 18-27 | 22-29 |
| 3x320 + 2x128 | 1.71 | 34-36 | 35.3 | 19-26 | 21-26 |
| 3x320 + 2x256 | 2.21 | 39-41 | 44.4 | 22-30 | 27-33 |
| 3x320 + 3x256 | 2.50 | 42-45 | 50.0 | 22-32 | 30-37 |
| 3x320 + 4x256 | 2.80 | 46-48 | 55.5 | 23-34 | 33-41 |
| 2 x 3x320 | 3.02 | 48-51 | 59.8 | 26-37 | 38-46 |
| 3 x 3x320 | 4.54 | 65-68 | 87.8 | 31-47 | 55-67 |
| 3x384 + 3x320 | 3.66 | 55-58 | 71.6 | 31-43 | 48-56 |

INFERENCE: multi-member "A vec" low ends are optimistic (the fit ignores per-member width-linear work); use the upper
ends. Today only 3x320 + 2x128 and the 3x256 / 2x256 sets fit 45 min; 2 x 3x320 needs the vector prelude and still
lands at 37-46 min. FACT (M line 351): model means add almost nothing (pairwise correlation 0.995-0.998; best mean
0.6047 vs best single 0.6043 non-fine on all valid), so a second member is worth about +0.0003.

## 5. Final Dataset re-run: risks and ceiling

- FACT: size not found in README / faq / rules. rules.md line 7 calls the public LB "a sample of the test data" and
  the Final Dataset "a separate, hidden dataset"; faq: "60-minute time limit for the entire test set".
- FACT: rules.md line 24: "you will be asked to choose some of your previously submitted and scored solutions".
  M line 273 records the user saying the platform auto-picks the best public score. Unresolved conflict.
- FACT: run-to-run spread on identical architecture 42m31s / 46m16s / 45m31s; RSI1 +8% and HS2 +6% over projection;
  M: run SD about 4.6%, kill shown at 61m57s.
- INFERENCE, survivable size multiplier m with a 2-SD (9%) allowance, T(m) = 2 + m (T1 - 2): T1 45 min -> 1.24x;
  40 -> 1.40x; 35 -> 1.61x; 30 -> 1.90x; 27 -> 2.13x; 25 -> 2.31x.
- FACT (solution_template.py line 516): int4 is used only when the compiled build is int8 layout 1 (VNNI). On a host
  without VNNI the zip silently runs the old layout-0 int8 kernel. For 3x320 that is the known 42-46 min. For a wide
  int4 model it is M's int8 timing: 3x384 at x1.37-1.43 = 58-61 min = timeout. Only ONE layout-1 platform run exists
  (the 34m47s one), so host homogeneity is unverified.
- INFERENCE: if auto-pick is real, today's final entry is the int8 zip (0.66505, 42-46 min), which survives only
  m <= about 1.25. The int4 twin (0.66499, 34m47s) survives m <= 1.6 but cannot be selected.
- Recommended ceiling: 35 min measured on the platform for anything intended as the final entry, until the organisers
  state the Final size; 45 min only if they confirm it equals the public test. Any wide int4 model should also be
  checked against the no-VNNI path (it must stay under 60 min there, or the risk must be accepted knowingly).

## 6. Effort for a block-sparse int8 / int4 kernel

FACT (M lines 349-356 and the file times in the prior-run digest): the u8x kernel took about 45 min (01:00 -> 01:46),
the int4 path about 1-1.5 h including packer, reference and tests (q4_section.c 02:30, engine final 02:49, "done"
03:00), plus 40 min of H verification.
INFERENCE: block-sparse = C kernels for int8 and int4 plus tails 1.5 h; index/mask format, packer, eng_create
validation, API bump 1 h; reference, selftest, test_blocks and a real-model parity test 1 h; exporter 0.5 h
(the ORT fallback graph stays dense with zeros) -> about 4 h of engine work. Trainer side (block-magnitude pruning
schedule and persistent masks in train_distill, softlabels and ft_valid, smoke test) 2-3 h. Total 6-7 h before the
first training run.

## 7. Recommended actions

1. Port the vector prelude into engine3 (1-2 h, bit-identical), rebuild the q4wr zip of the LB-best model, and use
   one upload as the calibration: the score must be exactly 0.66499 and the time tells the platform gain (expect 24-27 min).
2. Ask the organisers: Final Dataset size, choose-vs-auto-pick, tie handling between equal public scores.
3. Do not start block-sparse, low-rank or 512-bit work: no LB evidence that more width or members pays.
4. Use `--q4=WX,RH,GATE` and the fast prelude for every future zip; keep final candidates <= 35 platform minutes.
