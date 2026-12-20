# All-valid pretrain evaluation (1873 sequences, EMA weights, chunk 1000)

Reference: L3H320_big2. Paired bootstrap d = tag - ref (1000 resamples over sequences).

| tag | params | all | NON-FINE | fine | u241 | u469 | coarse | H all | H non-fine | R non-fine | d non-fine vs ref [CI] | d all vs ref | note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| L3H320_big2 | 2.64M | 0.6903 | **0.6043** | 0.8018 | 0.7761 | 0.7354 | 0.4432 | 0.6766 | 0.6011 | 0.6048 | ref | ref | LB-best pretrain (ft -> 0.66505; pre-only 0.66195) |
| DPA | 2.64M | 0.6898 | **0.6033** | 0.8022 | 0.7752 | 0.7347 | 0.4415 | 0.6770 | 0.5990 | 0.6040 | -0.0010 [-0.0019,-0.0001] P>0 0.01 | -0.0004 [-0.0012,+0.0004] P>0 0.13 | LB-best recipe + prev-aux 0.3 |
