# Lab run: GTA, gated truth annealing on the LB-best 3×320 recipe

**Goal:** bring the true, discrete, discontinuous targets into pretraining without memorising their noise, which is
where plain teacher annealing (A1d) failed. The previous soft labels are kept (`trainBig2` causal + `LAe2e` look-ahead,
w_la 0.5). **Training only:** nothing is uploaded.

## What changes vs the LB-best recipe

1. **Per-hold truth gate.** For each hold of each target, g = exp(−d²/2τ²), where d = |true level − mean of the soft
   label over that hold|.
   - Explainable holds get the exact discrete level: flat inside the hold, jumping exactly at the marker row.
   - Surprising holds keep the soft label.
   - At τ 0.4, about half of the |y|-weight in every tick class is admitted.
2. **Annealing on top of the gate:** target = (1 − λg)·soft + λg·truth. λ is 0 for the first 40% of training, then rises
   linearly to 0.7 at 85%.
3. **No learning-rate sedimentation:** warmup–stable–decay. The peak lr holds through the whole truth ramp, with a cosine
   decay only in the last 15% (`--sched wsd`).
4. **Change-consistency loss** at marker rows: the model's own step must match the target's step. It is gate-weighted,
   scaled by λ, and weighted 0.3.

Everything else is the LB-best recipe: 3×320, 7 epochs, batch 64, lr 6e-4, seed 42, then the LB-best fine-tune
(lr 1e-4, stopped after epoch 3; epoch 2 is the one that gets packaged).

## Run

The setup is the same as before (starter pack, venv). It needs only `next/labels/trainBig2_causal_mean.npy` and
`next/labels/trainLA_LAe2e_la.npy`, which are already on the lab PC.

From `next/`:

- `python lab_gta.py --check`: must end with `CHECK_OK`.
- `python lab_gta.py --sat`, detached. It runs:
  - a smoke test;
  - lane G40 (τ 0.4) pretrain;
  - the regular fine-tune;
  - the self-target fine-tune (β 0.8).
- `--lane2` adds lane G25 (τ 0.25, stricter gate) in parallel. Use it only with a second GPU or plenty of free memory.
- `python lab_gta.py --collect` rebuilds `runs/labgta_results.zip`. **Bring that file back.**

**Progress:** `runs/labgta_chain.log`. The training log lines show `GTA lam … gate … cc …` and `lr` every 20 batches.

**Reference H WP:**
- LB-best pretrain: e1–e7 0.67299 / 0.67547 / 0.67603 / 0.67641 / 0.67640 / 0.67653 / 0.67662; fine-tune e2 0.68034.
- Plain annealing A1d: e4 0.67586 (peak), e7 0.66497.

## Running together with S448 (lab_s448.py)

- **One 16 GB GPU:** run `lab_s448.py --sat` and `lab_gta.py --sat` at the same time (about 6 GB + 4.5 GB). Without
  `--lane2`.
- **Two GPUs:** S448 on GPU 0, and GTA with `--lane2` on GPU 1 (set `CUDA_VISIBLE_DEVICES=1` for the GTA command).

## Rules

- No flag changes.
- No uploads.
- Keep the machine awake.
- If a step fails twice, report the log.
