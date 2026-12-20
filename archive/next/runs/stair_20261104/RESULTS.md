# Staircase ceiling (LB-best raw predictions on H, 2-fold cross-fit)

Target itself: flat on 90.2% of rows; reach 1.000.

| output | H WP | vs raw (95% CI) | rows flat (= previous row) | reach in long big holds (as plotted) |
|---|---|---|---|---|
| raw (LB-best) | 0.6798 | +0.0000 [+0.0000, +0.0000] | 0.0% | 0.37 |
| quantile map | 0.6148 | -0.0650 [-0.0724, -0.0580] | 79.8% | 0.36 |
| weighted map (pink) | 0.6281 | -0.0517 [-0.0616, -0.0413] | 71.8% | 0.47 |
| snap to ticks, s=1 | 0.6740 | -0.0058 [-0.0075, -0.0041] | 70.4% | 0.37 |
| staircase tuned for the metric | 0.6710 | -0.0088 [-0.0114, -0.0061] | 70.3% | 0.38 |
| flat staircase (+hold rule) | 0.6709 | -0.0089 [-0.0115, -0.0062] | 72.5% | 0.37 |
| full-range flat staircase | 0.6420 | -0.0378 [-0.0475, -0.0272] | 65.9% | 0.48 |
