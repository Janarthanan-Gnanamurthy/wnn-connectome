# Confidence-gated big commits on the latch (H, decoding only)

checkpoint runs\ftLATCHobj3_b10_g1_H_20261106_133213\checkpoints\epoch003.pt (EMA, md5 d67bbeb9cc9d)

| setting | gamma | rho (hold) | tau (enter) | keep | WP | flat | jumps/1k | off-marker/1k | peak exact | peak precision | small exact | rows gated |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1 | 1 | - | - | - | 0.6435 | 89.7% | 103 | 10.8 | 0.024 | 0.067 | 0.472 | 0.00% |
| g2 | 2 | - | - | - | 0.6528 | 88.6% | 114 | 17.5 | 0.051 | 0.053 | 0.395 | 0.00% |
| g1_t0.2_k0.1 | 1 | - | 0.2 | 0.1 | 0.6286 | 89.4% | 106 | 12.8 | 0.194 | 0.221 | 0.447 | 4.06% |
| g1_t0.3_k0.15 | 1 | - | 0.3 | 0.15 | 0.6319 | 89.4% | 106 | 13.1 | 0.161 | 0.215 | 0.453 | 3.51% |
| g2_t0.2_k0.1 | 2 | - | 0.2 | 0.1 | 0.6457 | 88.6% | 114 | 18.2 | 0.198 | 0.142 | 0.379 | 3.30% |
| g2_t0.3_k0.15 | 2 | - | 0.3 | 0.15 | 0.6496 | 88.5% | 115 | 18.9 | 0.167 | 0.130 | 0.383 | 2.78% |
| g1_learned | 1 | - | learned 0.14/0.18/0.33/0.22 | - | 0.6295 | 89.4% | 106 | 13.4 | 0.178 | 0.227 | 0.452 | 3.97% |
| g2_learned | 2 | - | learned 0.14/0.18/0.33/0.22 | - | 0.6470 | 88.6% | 114 | 18.8 | 0.182 | 0.139 | 0.384 | 3.19% |

References: level decoder 0.6362 / flat 90.1% / off-marker 56.6 / peaks 0.148 / precision 0.119; LVpre + settling window 0.4453 / 90.3% / 28.6 / 0.246 / 0.146; raw LB-best 0.6798 / peaks 0.025.
