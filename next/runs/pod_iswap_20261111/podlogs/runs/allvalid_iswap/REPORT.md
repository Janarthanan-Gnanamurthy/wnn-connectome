# All-valid pretrain evaluation (1873 sequences, EMA weights, chunk 1000)

Reference: L3H320_big2. Paired bootstrap d = tag - ref (1000 resamples over sequences).

| tag | params | all | NON-FINE | fine | u241 | u469 | coarse | H all | H non-fine | R non-fine | d non-fine vs ref [CI] | d all vs ref | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| S416 | 4.39M | 0.6908 | **0.6050** | 0.8023 | 0.7766 | 0.7364 | 0.4440 | 0.6772 | 0.6020 | 0.6054 | +0.0007 [-0.0002,+0.0015] P>0 0.94 | +0.0006 [+0.0001,+0.0011] P>0 0.98 | iswap S416 |
| L3H320_big2 | 2.64M | 0.6903 | **0.6043** | 0.8018 | 0.7761 | 0.7354 | 0.4432 | 0.6766 | 0.6011 | 0.6048 | ref | ref | LB-best pretrain (ft -> 0.66505; pre-only 0.66195) |
| S320 | 2.64M | 0.6900 | **0.6036** | 0.8021 | 0.7760 | 0.7355 | 0.4414 | 0.6760 | 0.5993 | 0.6042 | -0.0007 [-0.0015,-0.0000] P>0 0.02 | -0.0003 [-0.0008,+0.0002] P>0 0.09 | iswap S320 |
