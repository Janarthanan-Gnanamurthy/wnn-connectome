# final: stateful GRU trained from scratch (Nov 13–15, 2026)

A stacked GRU reads the 112 features and keeps its hidden state across all 20,000 rows of a
sequence, just as it does at inference. A linear head predicts `[t0, t1]`.

- **Training data:** `train.parquet`. `valid.parquet` is used for two things only:
  - its `is_scored` labels, which train a third output that predicts the mask;
  - in the self-training runs, a teacher's predictions in place of its targets.
- **Scoring:** validation targets are used only to score a held-out fold (fold 0, 375 sequences).
- **Inference:** each submission ships a C engine (`engine.c`), which `solution.py` compiles at
  start-up and checks against its numpy fallback.

Everything is in one script, `train.py` (`python train.py --help` lists the options).

## Leaderboard uploads from this folder

| Uploaded | Run | Public score | Scoring time | md5 of `submission.zip` |
|---|---|---|---|---|
| 2026-11-14 20:55 | `runs/pair_seed6_seed1` | 0.65082 | 31m21s | `8cb7742da6f2062acf69f514d77aae57` |
| 2026-11-14 02:20 | `runs/fair_2x192_seed1` | 0.65052 | 28m02s | `386d7175346bcbda4794db4af515668d` |

Local scores of the pair: 0.6865 on held-out fold 0, and 0.6822 on all of `valid.parquet`.
Its targets were never trained on.

## Runs

Held-out WP is on fold 0. The "best" checkpoint was picked on that same fold, so it is
optimistic; "last" is the end of training.

| Run | What | Held-out WP | Packaged |
|---|---|---|---|
| `gru_2x192` | First 2×192 GRU, no mask output. Stopped at step 26,000 of 53,032. | best 0.6747 | no |
| `focus_2x192_fold0` | Starts from `gru_2x192` and adds the `is_scored` output. Its log does not say "is_scored labels only", so it most likely also fitted validation targets. | best 0.6808, last 0.6791 | yes |
| `fair_2x192_fold0` | Same start, `is_scored` labels only. | best 0.6786, last 0.6774 | yes |
| `fair_2x192_seed1` | 2×192 from scratch, 45,390 steps. | best 0.6845 | yes, **uploaded: 0.65052** |
| `fair_2x192_seed3` | Same, seed 3. | best 0.6776, last 0.6692 | yes |
| `fair_2x256_seed2` | 2×256. Stopped at step 40,000 of 74,400. | 0.6726 at step 40,000 | no |
| `reg_2x256_seed4` | 2×256 with stronger regularisation. | best 0.6807, last 0.6807 | yes |
| `reg_2x192_seed5` | 2×192 with stronger regularisation. | best 0.6830, last 0.6817 | yes |
| `reg_2x192_seed6` | Same, seed 6. | best 0.6832, last 0.6832 | yes |
| `focus05_2x192_seed6` | `--regime-focus 0.5`: draws training sequences by how much they look like validation. Peaks early, then overfits. | best 0.6790 (step 14,000), last 0.6282 | yes |
| `focus05_2x192_seed5` | Same, seed 5. Stopped at step 34,000. | 0.6763 at step 34,000 | no |
| `selftrain_2x192_seed7` | `--valid-teacher`: also fits a teacher's predictions on the validation sequences. | best 0.6837, last 0.6833 | yes |
| `selftrain_w05_2x192_seed8` | A variant of the same idea. Stopped at step 3,800. | – | no |

Packages built from the runs above (no training):

| Run | What |
|---|---|
| `baseline_calibrated` | The starter-pack baseline with an affine output calibration. |
| `pair_baseline_seed1` | Calibrated baseline + `fair_2x192_seed1`, averaged. |
| `engine_seed1`, `engine_pair`, `engine_trio`, `engine_quad` | The first packages of 1, 2, 3 and 4 models with the compiled C engine. Their logs do not record which models they hold. |
| `pair_seed6_seed1` | `reg_2x192_seed6` + `fair_2x192_seed1`, final checkpoints, averaged. **Uploaded: 0.65082.** |
| `trio_st7_s5_base` | `selftrain_2x192_seed7` + `reg_2x192_seed5` + calibrated baseline. 0.6849 on all of `valid.parquet`. Not uploaded. |

Each run folder holds `train.log` and, for training runs, `metrics.jsonl`. Packaged runs also
have `submission/`, the files that were zipped, and `submission.zip`, the archive as it was built.
`submission/rows.npy` holds a few real feature rows (no targets), which `solution.py` uses to
check the compiled engine against numpy.

## Not in this repository

- **`datasets/`:** the competition data. Put `train.parquet` and `valid.parquet` in
  `final/datasets/`, or pass `--train` and `--valid`.
- **Checkpoints (`best.pt`, `last.pt`; 27 files, 151 MB):** each packaged run's inference
  weights are in `submission/weights*.npz`.
- **`runs/teacher_valid_4models.npy`:** 143 MB, over GitHub's 100 MB file limit. It holds the
  teacher predictions for `--valid-teacher`, shape `[validation sequences, 2, 20000]`, averaged
  from four earlier models. The script that built it was not kept.
- **`runs/regime_*.npy`, `runs/steps_*.npy`:** caches that `train.py` rebuilds on first use.

## Running it

```
pip install numpy pyarrow onnxruntime torch
python train.py                                   # 2x192 GRU, fold 0 held out
python train.py --export runs/a/last.pt runs/b/last.pt --out runs/pair   # average two models into one submission
```

`baseline/baseline.onnx` is only used to compare inference speed against the starter-pack
baseline.
