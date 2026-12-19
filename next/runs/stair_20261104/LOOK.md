# How the outputs MOVE compared with the target (H, rows after warm-up, both targets, per tick class)

flat = share of rows equal to the previous row; jumps per 1000 rows; mean jump size in ticks; mean hold length in rows; hist gap = mean distance between the output's and the target's level quantiles, in ticks (0 = same distribution).

## u 0.125 (fine)

| output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |
|---|---|---|---|---|---|
| target | 86.0% | 140 | 2.36 | 7.2 | 0.00 |
| raw (LB-best) | 0.0% | 1000 | 1.00 | 1.0 | 2.34 |
| quantile map | 60.7% | 393 | 1.54 | 2.5 | 2.32 |
| weighted map (pink) | 45.5% | 545 | 1.73 | 1.8 | 0.98 |
| snap to ticks | 40.6% | 594 | 1.68 | 1.7 | 2.34 |
| full-range staircase | 37.4% | 626 | 1.90 | 1.6 | 1.89 |
| level decoder | 87.1% | 129 | 3.23 | 7.8 | 1.83 |
| quantile map + hold rule | 87.4% | 126 | 4.71 | 8.0 | 0.39 |

## u 0.241 (class 1)

| output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |
|---|---|---|---|---|---|
| target | 91.0% | 90 | 1.84 | 11.1 | 0.00 |
| raw (LB-best) | 0.0% | 1000 | 0.50 | 1.0 | 1.04 |
| quantile map | 73.8% | 262 | 1.26 | 3.8 | 1.35 |
| weighted map (pink) | 67.0% | 330 | 1.51 | 3.1 | 1.32 |
| snap to ticks | 60.2% | 398 | 1.25 | 2.5 | 1.03 |
| full-range staircase | 53.1% | 469 | 1.37 | 2.1 | 0.70 |
| level decoder | 90.8% | 92 | 1.71 | 10.9 | 0.78 |
| quantile map + hold rule | 91.4% | 86 | 3.06 | 11.6 | 0.38 |

## u 0.469 (class 2)

| output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |
|---|---|---|---|---|---|
| target | 96.1% | 39 | 1.46 | 25.4 | 0.00 |
| raw (LB-best) | 0.0% | 1000 | 0.20 | 1.0 | 0.72 |
| quantile map | 89.0% | 110 | 1.18 | 9.1 | 1.03 |
| weighted map (pink) | 83.3% | 167 | 1.47 | 6.0 | 0.92 |
| snap to ticks | 82.0% | 180 | 1.10 | 5.6 | 0.67 |
| full-range staircase | 77.8% | 222 | 1.16 | 4.5 | 0.53 |
| level decoder | 95.6% | 44 | 1.24 | 22.6 | 0.42 |
| quantile map + hold rule | 96.8% | 32 | 3.05 | 31.7 | 0.59 |

## u 0.657 (coarse)

| output | flat | jumps / 1000 | mean jump (ticks) | mean hold (rows) | hist gap (ticks) |
|---|---|---|---|---|---|
| target | 88.6% | 114 | 1.03 | 8.8 | 0.00 |
| raw (LB-best) | 0.0% | 1000 | 0.18 | 1.0 | 0.50 |
| quantile map | 87.1% | 129 | 1.09 | 8.0 | 0.37 |
| weighted map (pink) | 80.9% | 191 | 2.29 | 5.2 | 0.53 |
| snap to ticks | 83.9% | 161 | 1.01 | 6.2 | 0.47 |
| full-range staircase | 80.0% | 200 | 1.93 | 5.1 | 0.51 |
| level decoder | 87.8% | 122 | 1.08 | 8.2 | 0.34 |
| quantile map + hold rule | 90.9% | 91 | 2.05 | 11.0 | 0.10 |

(score, for reference only: raw (LB-best) 0.680, quantile map 0.615, weighted map (pink) 0.628, snap to ticks 0.674, full-range staircase 0.642, level decoder 0.636, quantile map + hold rule 0.633)
