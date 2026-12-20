# Look scorecard (held-out H, rows after warm-up, both targets)

peaks = |target|-weighted share of rows on the EXACT target level, big levels |y| >= 1 (within 1 tick in brackets); small = 0 < |y| < 1; false jumps = output jumps per 1000 rows while the target holds (+-5 rows); no-marker jumps = jumps on rows where the target cannot change.

## u 0.125 (fine)

| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |
|---|---|---|---|---|---|---|---|---|---|
| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 86.0% | 140 | 0.0 | 0.0 |
| raw output, rounded to ticks (LB-best) | 0.049 | 0.059 | 0.035 (0.100) | 0.048 | 0.081 (0.240) | 40.6% | 594 | 213.8 | 418.7 |
| decoder on the single prediction | 0.084 | 0.076 | 0.080 (0.202) | 0.041 | 0.072 (0.239) | 87.1% | 129 | 36.4 | 89.2 |
| LVpre (level head + filter) | 0.113 | 0.157 | 0.121 (0.162) | 0.070 | 0.191 (0.302) | 86.3% | 137 | 21.9 | 57.7 |
| LVpre + marker-gated decoder | 0.103 | 0.144 | 0.101 (0.139) | 0.064 | 0.184 (0.292) | 91.5% | 85 | 12.0 | 33.1 |

## u 0.241

| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |
|---|---|---|---|---|---|---|---|---|---|
| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 91.0% | 90 | 0.0 | 0.0 |
| raw output, rounded to ticks (LB-best) | 0.060 | 0.097 | 0.029 (0.102) | 0.101 | 0.144 (0.407) | 60.2% | 398 | 179.7 | 295.6 |
| decoder on the single prediction | 0.104 | 0.125 | 0.149 (0.268) | 0.088 | 0.108 (0.329) | 90.8% | 92 | 37.0 | 73.0 |
| LVpre (level head + filter) | 0.163 | 0.243 | 0.158 (0.227) | 0.108 | 0.302 (0.398) | 90.9% | 91 | 22.3 | 52.8 |
| LVpre + marker-gated decoder | 0.151 | 0.285 | 0.258 (0.319) | 0.098 | 0.304 (0.370) | 94.1% | 59 | 12.2 | 26.9 |

## u 0.469

| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |
|---|---|---|---|---|---|---|---|---|---|
| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 96.1% | 39 | 0.0 | 0.0 |
| raw output, rounded to ticks (LB-best) | 0.100 | 0.140 | 0.029 (0.265) | 0.261 | 0.322 (0.720) | 82.0% | 180 | 105.7 | 138.0 |
| decoder on the single prediction | 0.113 | 0.162 | 0.060 (0.207) | 0.147 | 0.330 (0.648) | 95.6% | 44 | 23.5 | 38.2 |
| LVpre (level head + filter) | 0.228 | 0.288 | 0.308 (0.360) | 0.237 | 0.255 (0.505) | 95.4% | 46 | 16.9 | 30.9 |
| LVpre + marker-gated decoder | 0.185 | 0.275 | 0.237 (0.272) | 0.226 | 0.338 (0.563) | 96.6% | 34 | 9.0 | 18.4 |

## u 0.657 (coarse)

| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |
|---|---|---|---|---|---|---|---|---|---|
| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 88.6% | 114 | 0.0 | 0.0 |
| raw output, rounded to ticks (LB-best) | 0.136 | 0.448 | 0.013 (0.341) | 0.011 | 0.735 (0.920) | 83.9% | 161 | 40.0 | 46.7 |
| decoder on the single prediction | 0.156 | 0.476 | 0.295 (0.323) | 0.204 | 0.595 (0.803) | 87.8% | 122 | 14.5 | 42.8 |
| LVpre (level head + filter) | 0.315 | 0.519 | 0.397 (0.481) | 0.144 | 0.600 (0.648) | 87.8% | 122 | 7.6 | 12.7 |
| LVpre + marker-gated decoder | 0.206 | 0.514 | 0.219 (0.247) | 0.221 | 0.708 (0.867) | 87.8% | 122 | 8.0 | 11.5 |

## all classes

| output | level-balanced recall | all levels exact | peaks exact (1 tick) | peak precision | small exact (1 tick) | rows flat | jumps / 1000 | false jumps / 1000 | no-marker jumps / 1000 |
|---|---|---|---|---|---|---|---|---|---|
| target | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 90.3% | 97 | 0.0 | 0.0 |
| raw output, rounded to ticks (LB-best) | 0.069 | 0.226 | 0.025 (0.229) | 0.047 | 0.408 (0.645) | 70.4% | 296 | 116.5 | 189.2 |
| decoder on the single prediction | 0.101 | 0.250 | 0.148 (0.250) | 0.119 | 0.343 (0.567) | 90.1% | 99 | 25.2 | 56.6 |
| LVpre (level head + filter) | 0.165 | 0.337 | 0.273 (0.336) | 0.152 | 0.394 (0.503) | 89.9% | 101 | 15.4 | 33.5 |
| LVpre + marker-gated decoder | 0.138 | 0.336 | 0.208 (0.246) | 0.152 | 0.453 (0.596) | 91.8% | 82 | 9.8 | 20.3 |

(decoded score, reference only: raw output, rounded to ticks (LB-best) 0.674, decoder on the single prediction 0.636, LVpre (level head + filter) 0.530, LVpre + marker-gated decoder 0.576)
