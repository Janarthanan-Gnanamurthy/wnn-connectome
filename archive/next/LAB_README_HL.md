# Lab run: HL-Gauss output and loss on the LB-best 3×320 recipe

**Goal:** replace the level loss, a |y|-weighted squared error to the soft label, with the **HL-Gauss classification
loss**. The previous soft labels are kept. **Training only:** nothing is uploaded.

## What changes vs the LB-best recipe

- **The output head predicts a distribution** over 90 bins on [−2.25, 2.25] (width 0.05, finer than the smallest tick,
  0.125). The model's output is that distribution's mean, so it stays continuous, as before.
- **Target:** a Gaussian bump around the training value (std 0.75 bin widths), integrated over the bins.
- **Loss:** cross-entropy, with the same row weights as before, (|y| + 0.1)·s.
- **Unchanged:** the Pearson term (×0.15, on the output mean) and the jump/delta auxiliary terms.
- **Why:**
  - The loss per row is bounded, so unpredictable peaks can't dominate the gradient.
  - It suits discrete tick levels.
  - Published results (Imani & White 2018; Farebrother et al. 2024) report better robustness to noisy targets, and
    better scaling with model size, than squared error.
- **Everything else is the LB-best recipe:** 3×320, 7 epochs, batch 64, lr 6e-4, seed 42, cosine lr. Then the LB-best
  fine-tune: lr 1e-4, stopped after epoch 3; epoch 2 is the one that gets packaged. The fine-tune loads the HL head from
  the checkpoint automatically.

## Run

The setup is the same as before. It needs only `next/labels/trainBig2_causal_mean.npy` and
`next/labels/trainLA_LAe2e_la.npy`.

From `next/`:

- `python lab_hl.py --check`: must end with `CHECK_OK`.
- `python lab_hl.py --sat`, detached. It runs:
  - a smoke test;
  - lane H90 (cross-entropy weight 1.0, the published form);
  - the regular fine-tune;
  - the self-target fine-tune.
- `--lane2` adds lane H90w02 (cross-entropy weight 0.2, so the Pearson term keeps more of its usual relative weight).
  Use it only with a second GPU or spare memory.
- `python lab_hl.py --collect` rebuilds `runs/labhl_results.zip`. **Bring it back.**

**Progress:** `runs/labhl_chain.log`. The training log shows `loss … (level … corr …)`, where level is now the
cross-entropy (about 4.5 at the start, falling).

**Reference H WP (LB-best):** pretrain e1–e7 0.67299 / 0.67547 / 0.67603 / 0.67641 / 0.67640 / 0.67653 / 0.67662;
fine-tune e2 0.68034.

## Rules

- No flag changes.
- No uploads.
- Keep the machine awake.
- One extra lane per free GPU.
- If a step fails twice, report the log.
