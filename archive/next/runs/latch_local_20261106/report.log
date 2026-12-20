# Lattice Latch on H (256 held-out valid sequences, rows after warm-up, both targets)

WP = official weighted Pearson on scored rows. flat = rows equal to the previous row. jumps and off-marker jumps per 1000 rows (the target never jumps off a marker). peak exact / precision = |y|>=1 rows on the exact tick level / big outputs that are right. look gap per class = histogram gap + 2|log jump-rate ratio| (0 = moves like the target).

| output | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | look gap c0/c1/c2/c3 |
|---|---|---|---|---|---|---|---|---|
| target | 1.0000 | 90.3% | 96.9 | 0.0 | 1.000 | 1.000 | 1.000 | 0.00 / 0.00 / 0.00 / 0.00 |
| raw LB-best (LB 0.66235) | 0.6798 | 0.0% | 999.8 | 832.2 | 0.025 | 0.053 | 0.408 | 6.26 / 5.86 / 7.19 / 4.85 |
| snap to ticks | 0.6740 | 70.4% | 296.4 | 189.2 | 0.025 | 0.047 | 0.408 | 5.22 / 4.01 / 3.70 / 1.17 |
| level decoder (Nov 4) | 0.6362 | 90.1% | 99.5 | 56.6 | 0.148 | 0.119 | 0.343 | 1.99 / 0.83 / 0.64 / 0.49 |
| LVpre + settling window (Nov 4 best look) | 0.4453 | 90.3% | 97.1 | 28.6 | 0.246 | 0.146 | 0.397 | 1.51 / 0.70 / 0.28 / 0.64 |
| end to end, pretrain e5, gamma 1 | 0.6288 | 89.2% | 107.8 | 10.8 | 0.015 | 0.041 | 0.450 | 2.51 / 1.17 / 1.28 / 0.57 |
| end to end, pretrain e7, gamma 1 | 0.6257 | 89.2% | 107.7 | 10.4 | 0.017 | 0.042 | 0.439 | 2.47 / 1.19 / 1.20 / 0.56 |
| detached, pretrain e4, gamma 1 | 0.6379 | 89.7% | 103.1 | 10.7 | 0.016 | 0.043 | 0.465 | 1.60 / 1.14 / 1.29 / 0.51 |
| detached, pretrain e7, gamma 1 | 0.6375 | 89.8% | 102.4 | 10.4 | 0.017 | 0.045 | 0.461 | 1.65 / 1.14 / 1.26 / 0.50 |
| detached, pretrain e7, gamma 2 | 0.6481 | 88.6% | 114.2 | 18.3 | 0.037 | 0.038 | 0.383 | 2.58 / 1.13 / 1.59 / 0.87 |
| detached, pretrain e7, gamma 3 | 0.6503 | 87.1% | 128.9 | 31.1 | 0.069 | 0.046 | 0.341 | 4.15 / 1.62 / 2.01 / 1.05 |
| detached, fine-tuned e3, gamma 1 | 0.6513 | 89.5% | 104.7 | 12.0 | 0.019 | 0.046 | 0.465 | 1.56 / 1.04 / 1.21 / 0.60 |
| detached, fine-tuned e3, gamma 2 | 0.6578 | 88.3% | 117.1 | 19.8 | 0.041 | 0.040 | 0.380 | 2.64 / 1.19 / 1.63 / 0.95 |
| detached, fine-tuned e3, gamma 3 | 0.6559 | 86.9% | 131.3 | 32.2 | 0.077 | 0.049 | 0.336 | 4.28 / 2.08 / 2.05 / 1.12 |
| detached, fine-tuned e6, gamma 1 | 0.6506 | 89.5% | 105.1 | 12.0 | 0.021 | 0.049 | 0.459 | 1.58 / 1.03 / 1.20 / 0.60 |
| detached, fine-tuned e6, gamma 2 | 0.6592 | 88.3% | 117.4 | 19.8 | 0.045 | 0.043 | 0.381 | 2.65 / 1.18 / 1.65 / 0.92 |
| detached, fine-tuned e6, gamma 3 | 0.6570 | 86.8% | 131.8 | 32.4 | 0.088 | 0.055 | 0.336 | 4.33 / 2.12 / 2.04 / 1.10 |

## Mean head of the latch runs (the continuous output that would ship) vs LB-best

| run | epoch | WP | vs LB-best (paired, CI95, P>0) |
|---|---|---|---|
| D_LATCH_s42_20261106_003731 | 5 | 0.6650 | -0.0148 [-0.0208, -0.0093] 0.00 |
| D_LATCH_s42_20261106_003731 | 7 | 0.6653 | -0.0145 [-0.0207, -0.0086] 0.00 |
| D_LATCHdet_s42_20261106_072028 | 4 | 0.6761 | -0.0037 [-0.0098, +0.0033] 0.14 |
| D_LATCHdet_s42_20261106_072028 | 7 | 0.6763 | -0.0035 [-0.0093, +0.0028] 0.14 |
| ftLATCHdet_H_20261106_102417 | 3 | 0.6794 | -0.0004 [-0.0031, +0.0027] 0.39 |
| ftLATCHdet_H_20261106_102417 | 6 | 0.6796 | -0.0002 [-0.0034, +0.0036] 0.43 |

## Per-epoch logs

D_LATCH_s42_20261106_003731:
- epoch 1: mean WP 0.6565 | staircase WP 0.6086, flat 89.7%, off-marker 11.6/1k, peak exact 0.006, price 0.79
- epoch 2: mean WP 0.6598 | staircase WP 0.6183, flat 89.4%, off-marker 10.8/1k, peak exact 0.009, price 0.71
- epoch 3: mean WP 0.6615 | staircase WP 0.6224, flat 89.3%, off-marker 10.5/1k, peak exact 0.011, price 0.67
- epoch 4: mean WP 0.6645 | staircase WP 0.6284, flat 89.4%, off-marker 10.3/1k, peak exact 0.013, price 0.68
- epoch 5: mean WP 0.6650 | staircase WP 0.6288, flat 89.2%, off-marker 10.8/1k, peak exact 0.015, price 0.91
- epoch 6: mean WP 0.6651 | staircase WP 0.6257, flat 89.3%, off-marker 10.3/1k, peak exact 0.016, price 0.73
- epoch 7: mean WP 0.6653 | staircase WP 0.6257, flat 89.2%, off-marker 10.4/1k, peak exact 0.017, price 0.90
D_LATCHdet_s42_20261106_072028:
- epoch 1: mean WP 0.6699 | staircase WP 0.6254, flat 89.8%, off-marker 10.0/1k, peak exact 0.008, price 0.95
- epoch 2: mean WP 0.6734 | staircase WP 0.6330, flat 89.9%, off-marker 10.1/1k, peak exact 0.012, price 0.95
- epoch 3: mean WP 0.6754 | staircase WP 0.6346, flat 89.8%, off-marker 10.0/1k, peak exact 0.013, price 1.00
- epoch 4: mean WP 0.6761 | staircase WP 0.6379, flat 89.7%, off-marker 10.7/1k, peak exact 0.016, price 0.93
- epoch 5: mean WP 0.6758 | staircase WP 0.6372, flat 89.7%, off-marker 10.9/1k, peak exact 0.016, price 1.00
- epoch 6: mean WP 0.6763 | staircase WP 0.6380, flat 89.8%, off-marker 10.5/1k, peak exact 0.018, price 0.93
- epoch 7: mean WP 0.6763 | staircase WP 0.6375, flat 89.8%, off-marker 10.4/1k, peak exact 0.017, price 0.93
ftLATCHdet_H_20261106_102417:
- epoch 1: mean WP 0.6772 | staircase WP 0.6509, flat 89.6%, off-marker 11.9/1k, peak exact 0.017, price 1.48
- epoch 2: mean WP 0.6789 | staircase WP 0.6525, flat 89.5%, off-marker 11.9/1k, peak exact 0.018, price 1.43
- epoch 3: mean WP 0.6794 | staircase WP 0.6513, flat 89.5%, off-marker 12.0/1k, peak exact 0.019, price 1.53
- epoch 4: mean WP 0.6791 | staircase WP 0.6510, flat 89.5%, off-marker 12.2/1k, peak exact 0.020, price 1.52
- epoch 5: mean WP 0.6796 | staircase WP 0.6511, flat 89.5%, off-marker 12.0/1k, peak exact 0.020, price 1.49
- epoch 6: mean WP 0.6796 | staircase WP 0.6506, flat 89.5%, off-marker 12.0/1k, peak exact 0.021, price 1.45

