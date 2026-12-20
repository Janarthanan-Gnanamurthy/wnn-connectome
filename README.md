# wnn-connectome

My code for the Wunder Alfa Connectome challenge (Sep–Nov 2026).

- **[`final/`](final/)**: a stateful GRU trained from scratch with `final/train.py`, packaged with a compiled C engine (Nov 13–15, 2026). Its two leaderboard uploads scored 0.65082 and 0.65052. See [`final/README.md`](final/README.md).
- **[`archive/`](archive/)**: the older project, as it sat at the repository root until 2026-12-20. Its `next/` folder holds the distilled GRU pipeline trained on rented cloud GPUs, with the int8/int4 C engines; its `solc_*` uploads scored up to 0.66551 on the public leaderboard. See [`archive/next/README.md`](archive/next/README.md) and [`archive/next/ready_zips/MANIFEST.md`](archive/next/ready_zips/MANIFEST.md). It also holds the competition's starter pack (`README.md`, `METRIC.md`, `docs/`, `baseline/`, `utils.py`).

The competition data is not included.
