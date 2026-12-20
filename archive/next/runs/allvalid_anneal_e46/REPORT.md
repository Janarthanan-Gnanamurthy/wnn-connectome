# All-valid pretrain evaluation (1873 sequences, EMA weights, chunk 1000)

Reference: L3H320_big2. Paired bootstrap d = tag - ref (1000 resamples over sequences).

| tag | params | all | NON-FINE | fine | u241 | u469 | coarse | H all | H non-fine | R non-fine | d non-fine vs ref [CI] | d all vs ref | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| L3H320_big2 | 2.64M | 0.6903 | **0.6043** | 0.8018 | 0.7761 | 0.7354 | 0.4432 | 0.6766 | 0.6011 | 0.6048 | ref | ref | LB-best pretrain (ft -> 0.66505; pre-only 0.66195) |
| A1d_e4 | 2.64M | 0.6882 | **0.6015** | 0.8004 | 0.7743 | 0.7337 | 0.4386 | 0.6759 | 0.5989 | 0.6018 | -0.0028 [-0.0044,-0.0013] P>0 0.00 | -0.0021 [-0.0031,-0.0011] P>0 0.00 | anneal A1d:320:0.2:1.0 e4 |
| A1d_e6 | 2.64M | 0.6814 | **0.5909** | 0.7997 | 0.7722 | 0.7293 | 0.4206 | 0.6716 | 0.5930 | 0.5905 | -0.0134 [-0.0184,-0.0088] P>0 0.00 | -0.0089 [-0.0116,-0.0061] P>0 0.00 | anneal A1d:320:0.2:1.0 e6 |
