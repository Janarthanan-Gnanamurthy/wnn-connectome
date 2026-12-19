# Confidence-gated big commits on the latch (H, decoding only)

checkpoint runs\ftLATCHgate_H_20261106_122843\checkpoints\epoch003.pt (EMA, md5 a17600fcd10f)

| setting | gamma | rho (hold) | tau (enter) | keep | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | rows gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g2 | 2 | - | - | - | 0.6452 | 89.4% | 106 | 11.8 | 0.012 | 0.029 | 0.467 | 0.00% |
| g2_t0.2_k0.1 | 2 | - | 0.2 | 0.1 | 0.6421 | 89.5% | 105 | 11.6 | 0.041 | 0.077 | 0.464 | 0.28% |
| g2_t0.25_k0.15 | 2 | - | 0.25 | 0.15 | 0.6449 | 89.5% | 105 | 11.7 | 0.033 | 0.067 | 0.465 | 0.23% |
| g2_t0.3_k0.2 | 2 | - | 0.3 | 0.2 | 0.6456 | 89.5% | 105 | 11.7 | 0.027 | 0.056 | 0.465 | 0.16% |
| g2_t0.35_k0.25 | 2 | - | 0.35 | 0.25 | 0.6455 | 89.5% | 105 | 11.8 | 0.019 | 0.043 | 0.466 | 0.08% |
| g2_t0.4_k0.3 | 2 | - | 0.4 | 0.3 | 0.6455 | 89.5% | 105 | 11.8 | 0.014 | 0.033 | 0.467 | 0.02% |

References: level decoder 0.6362 / flat 90.1% / off-marker 56.6 / peaks 0.148 / precision 0.119; LVpre + settling window 0.4453 / 90.3% / 28.6 / 0.246 / 0.146; raw LB-best 0.6798 / peaks 0.025.
