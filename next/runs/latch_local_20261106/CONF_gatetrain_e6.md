# Confidence-gated big commits on the latch (H, decoding only)

checkpoint runs\ftLATCHgate_H_20261106_122843\checkpoints\epoch006.pt (EMA, md5 93aa02183389)

| setting | gamma | rho (hold) | tau (enter) | keep | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | rows gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g2 | 2 | - | - | - | 0.6444 | 89.4% | 106 | 11.8 | 0.012 | 0.027 | 0.460 | 0.00% |
| g2_t0.2_k0.1 | 2 | - | 0.2 | 0.1 | 0.6414 | 89.5% | 105 | 11.5 | 0.038 | 0.069 | 0.458 | 0.25% |
| g2_t0.25_k0.15 | 2 | - | 0.25 | 0.15 | 0.6436 | 89.5% | 105 | 11.5 | 0.031 | 0.060 | 0.459 | 0.17% |
| g2_t0.3_k0.2 | 2 | - | 0.3 | 0.2 | 0.6444 | 89.5% | 105 | 11.7 | 0.023 | 0.048 | 0.460 | 0.10% |
| g2_t0.35_k0.25 | 2 | - | 0.35 | 0.25 | 0.6446 | 89.5% | 105 | 11.7 | 0.016 | 0.035 | 0.460 | 0.04% |
| g2_t0.4_k0.3 | 2 | - | 0.4 | 0.3 | 0.6444 | 89.5% | 105 | 11.8 | 0.013 | 0.029 | 0.460 | 0.01% |

References: level decoder 0.6362 / flat 90.1% / off-marker 56.6 / peaks 0.148 / precision 0.119; LVpre + settling window 0.4453 / 90.3% / 28.6 / 0.246 / 0.146; raw LB-best 0.6798 / peaks 0.025.
