# Vanilla GRU ONNX baseline

This is an inference-only stateful baseline. It scores **0.617052 WP** on the
complete validation set using Global WP.

From the starterpack root, run:

```bash
python baseline/solution.py --validation datasets/valid.parquet
```

Local scoring runs whole sequences through `baseline_seq.onnx` (same weights,
batched time axis) so it finishes in a few minutes. Add `--callback` to use
the competition-style row-by-row `predict()` loop instead.

The model updates its recurrent state on every row, including warm-up rows,
and resets state between sequences. The submitted `PredictionModel` still uses
ONNX Runtime on CPU with one intra-op and one inter-op thread.

`baseline_submission.zip` contains `solution.py` and `baseline.onnx` at the
archive root and is ready to upload. The baseline does not include training
code or a training checkpoint.
