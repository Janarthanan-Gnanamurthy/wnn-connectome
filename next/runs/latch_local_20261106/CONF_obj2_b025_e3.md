# Confidence-gated big commits on the latch (H, decoding only)

checkpoint runs\ftLATCHobj2_b025_H_20261106_130509\checkpoints\epoch003.pt (EMA, md5 4d59214b93f9)

| setting | gamma | rho (hold) | tau (enter) | keep | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | rows gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g2 | 2 | - | - | - | 0.6510 | 89.1% | 109 | 14.9 | 0.018 | 0.038 | 0.460 | 0.00% |
| g2_t0.2_k0.1 | 2 | - | 0.2 | 0.1 | 0.6477 | 89.1% | 109 | 15.1 | 0.136 | 0.164 | 0.445 | 2.89% |
| g2_t0.3_k0.15 | 2 | - | 0.3 | 0.15 | 0.6484 | 89.0% | 110 | 15.4 | 0.109 | 0.148 | 0.449 | 2.33% |
| g2_learned | 2 | - | learned 0.16/0.21/0.41/0.43 | - | 0.6476 | 89.1% | 109 | 15.2 | 0.073 | 0.118 | 0.456 | 1.11% |

References: level decoder 0.6362 / flat 90.1% / off-marker 56.6 / peaks 0.148 / precision 0.119; LVpre + settling window 0.4453 / 90.3% / 28.6 / 0.246 / 0.146; raw LB-best 0.6798 / peaks 0.025.
